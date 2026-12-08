# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Main window: job tree and graph, job info, result viewers and logs, the job editor, and the SLURM monitor."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from html import escape as html_escape
from pathlib import Path

from qtpy.QtCore import QEvent, QObject, QRunnable, QSettings, Qt, QThread, QThreadPool, QTimer, Signal, Slot
from qtpy.QtGui import QFont, QKeySequence
from qtpy.QtWidgets import (
    QAction,
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QSizePolicy,
    QStackedWidget,
    QTabBar,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from cryo_savanna import COPYRIGHT, LICENSE_NOTICE, __version__
from cryo_savanna.env.relion_env import RelionEnv, relion_version, version_warning
from cryo_savanna.images.cache import ThumbCache
from cryo_savanna.jobdefs.model import JobDefs
from cryo_savanna.project import tomo_select
from cryo_savanna.project.gpu_queue import GpuQueue, Usage, usage
from cryo_savanna.project.arrangement import Arrangement
from cryo_savanna.project.main_inputs import MainInputs
from cryo_savanna.project.rebuild import find_job_dirs
from cryo_savanna.project.slurm import QueueState, SlurmClient, SlurmError, SlurmMonitor
from cryo_savanna.project.snapshot import ProjectLoader, ProjectSnapshot, job_type_names
from cryo_savanna.project.stars import Stars
from cryo_savanna.project.summary import JobSummary, SummaryReader
from cryo_savanna.project.workspaces import Workspaces
from cryo_savanna.ui import style
from cryo_savanna.ui.job_actions import JobActions, explain
from cryo_savanna.ui.graph_edit import EditBar
from cryo_savanna.ui.job_graph import JobGraphView
from cryo_savanna.ui.job_info import JobInfoPanel
from cryo_savanna.ui.job_tree import STATUS_FILTERS, JobTreeView
from cryo_savanna.ui.job_window import JobWindow
from cryo_savanna.ui.log_panel import LogPanel
from cryo_savanna.ui.rebuild_dialog import ask_generate, run_rebuild
from cryo_savanna.ui.pacing import pace_splitters
from cryo_savanna.ui.workspaces import WorkspaceControls
from cryo_savanna.ui.preferences import (
    PreferencesDialog,
    TextDialog,
    apply_environment,
    apply_relion_defaults,
    reset_changed_defaults,
    setting,
    shortcuts_html,
    thread_limit,
    thumbnails_on,
)
from cryo_savanna.ui.thumbnail_worker import ThumbnailWorker


USAGE_POLL_S = 10.0  # seconds between looks at the threads and GPUs in use on this machine (a ps, two nvidia-smi)


def _intervals(poll_s: float, queue_poll_s: float) -> tuple[float, float]:
    """The polling intervals as used, whatever the settings say: at least 0.5 s for the project,
    at least 5 s for squeue (0 = off), as on the command line."""
    return max(0.5, poll_s), (0.0 if queue_poll_s <= 0 else max(5.0, queue_poll_s))


class _CallSignals(QObject):
    done = Signal(object, object)  # tag, result


class _Call(QRunnable):
    """fn() in a thread pool; the result (or the exception) comes back with ``tag``."""

    def __init__(self, tag, fn):
        super().__init__()
        self.tag, self.fn = tag, fn
        self.signals = _CallSignals()

    def run(self) -> None:
        try:
            result = self.fn()
        except Exception as e:  # noqa: BLE001 - reported in the GUI
            result = e
        try:
            self.signals.done.emit(self.tag, result)
        except RuntimeError:  # the window was closed meanwhile: nobody to tell
            pass


class LoaderWorker(QObject):
    """Runs ProjectLoader.refresh off the GUI thread, so slow filesystems never freeze the window."""

    loaded = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, loader: ProjectLoader):
        super().__init__()
        self.loader = loader

    @Slot(bool)
    def refresh(self, force: bool) -> None:
        try:
            snap = self.loader.refresh(force)
            if snap is not None:
                self.loaded.emit(snap)
        except Exception as e:  # keep polling; show the error in the status bar
            self.failed.emit(f"{type(e).__name__}: {e}")
        finally:
            self.finished.emit()


class SummaryWorker(QObject):
    """Reads job summaries (counts, resolution, ...) off the GUI thread and sends them in batches."""

    ready = Signal(object, object)  # project directory, dict job name -> JobSummary

    def __init__(self, project_dir: Path):
        super().__init__()
        self.project_dir = project_dir
        self.reader = SummaryReader(project_dir)
        self.generation = 0  # set from the GUI thread; a pass stops when a newer snapshot is queued

    @Slot(object, int, bool)
    def update(self, snap: ProjectSnapshot, generation: int, force: bool) -> None:
        if force:
            self.reader.clear()
        batch: dict[str, JobSummary] = {}
        last = time.monotonic()
        # running jobs first, then newest first: what the user most likely looks at
        order = sorted(snap.jobs.values(), key=lambda i: (i.status != "Running", -(i.process.job_number or 0)))
        for info in order:
            if generation != self.generation:
                break
            if not self.reader.needs_update(info):
                continue
            batch[info.name] = self.reader.summarize(info, snap.pipeline)
            if time.monotonic() - last > 0.25:
                self.ready.emit(self.project_dir, batch)
                batch, last = {}, time.monotonic()
        if batch:
            self.ready.emit(self.project_dir, batch)


class StatusLine(QWidget):
    """The status bar's text on the right: warnings, the time the project was last read, then the rest. The time
    changes at every poll while a job runs, so it is a label of its own, of a fixed size that fits any time: only it
    is painted again (over X11, sent). A label that can change size asks the status bar to lay itself out again at
    every new text, and the status bar then paints all of itself."""

    SEP = "   ·   "

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.head, self.time, self.tail = QLabel(), QLabel(), QLabel()
        lay.addWidget(self.head)
        lay.addWidget(self.time, 0, Qt.AlignVCenter)  # its fixed height may be less than the bar's
        lay.addWidget(self.tail)
        self._fit_time()
        self.head.hide()
        self.tail.hide()

    def _fit_time(self) -> None:
        fm = self.time.fontMetrics()
        widest = max((f"updated {d}{d}:{d}{d}:{d}{d}" for d in "0123456789"), key=fm.horizontalAdvance)
        text = self.time.text()
        self.time.setMinimumSize(0, 0)
        self.time.setMaximumSize(16777215, 16777215)
        self.time.setText(widest)
        size = self.time.sizeHint()
        self.time.setText(text)
        self.time.setFixedSize(size)

    def changeEvent(self, e) -> None:
        super().changeEvent(e)
        if e.type() in (QEvent.FontChange, QEvent.StyleChange):
            self._fit_time()

    def set_parts(self, head: list[str], time_text: str, tail: list[str]) -> None:
        for label, text in ((self.head, self.SEP.join(head) + self.SEP if head else ""), (self.time, time_text),
                            (self.tail, self.SEP + self.SEP.join(tail) if tail else "")):
            if label.text() != text:
                label.setText(text)
            if label is not self.time:
                label.setVisible(bool(text))

    def text(self) -> str:
        return self.head.text() + self.time.text() + self.tail.text()

    def setToolTip(self, tip: str) -> None:
        super().setToolTip(tip)
        for label in (self.head, self.time, self.tail):
            label.setToolTip(tip)


class MainWindow(QMainWindow):
    request_refresh = Signal(bool)
    request_summaries = Signal(object, int, bool)
    request_thumbnails = Signal(object, int)

    def __init__(self, project_dir: Path, tomo: bool | None = None, readonly: bool = False,
                 poll_s: float | None = None, defs: JobDefs | None = None, env: RelionEnv | None = None,
                 settings: QSettings | None = None, flag_source=None, queue_poll_s: float | None = None,
                 slurm: SlurmClient | None = None):
        super().__init__()
        self.settings = settings if settings is not None else QSettings("cryo-savanna", "cryo-savanna")
        reset_changed_defaults(self.settings)
        apply_environment(self.settings)
        style.apply_theme(QApplication.instance(), setting(self.settings, "theme"))  # before the plots are made
        # None: from the preferences (the command line's --poll / --queue-poll win)
        poll_s = setting(self.settings, "poll_s") if poll_s is None else poll_s
        queue_poll_s = setting(self.settings, "queue_poll_s") if queue_poll_s is None else queue_poll_s
        poll_s, queue_poll_s = _intervals(poll_s, queue_poll_s)
        self.defs = defs or JobDefs.load()
        self.env = env or RelionEnv()
        apply_relion_defaults(self.settings, self.env)
        # tomo None: the tomography job menu if the project has tomography jobs (decided on loading)
        self.tomo, self.readonly, self.poll_s = bool(tomo), readonly, poll_s
        self.tomo_auto = tomo is None
        self._tomo_decided = False
        self.flag_source = flag_source
        self.queue_poll_s = queue_poll_s
        self.slurm_client = slurm or SlurmClient()
        self.slurm_monitor: SlurmMonitor | None = None
        self.queue_state = QueueState()
        self._queue_busy = False
        self._queue_pool = QThreadPool(self)
        self._queue_pool.setMaxThreadCount(1)
        self._queue_tasks: set[_Call] = set()
        # optimisation sets of Select jobs on tomography particles (project/tomo_select.py): (job, its last change)
        # looked at, and the look going
        self._optsets_seen: set[tuple[str, float | None]] = set()
        self._optsets_call: _Call | None = None
        # the threads and GPUs RELION jobs use on this machine (Preferences → Status bar), looked at in its own thread
        self._usage_pool = QThreadPool(self)
        self._usage_pool.setMaxThreadCount(1)
        self._usage_tasks: set[_Call] = set()
        self._usage_busy = False
        self.usage: Usage | None = None
        self.usage_error = ""
        self.usage_fn: Callable[[], Usage] | None = None  # None: gpu_queue.usage (tests put a fake here)
        self.type_names = job_type_names(self.defs)
        self.snapshot: ProjectSnapshot | None = None
        self.current: str | None = None
        # a job's overview, options, results and logs: in a window of its own, one per job (double-click), or on
        # the right of this window (Preferences → Job overview and results)
        self.job_view = "docked"
        self.job_windows: dict[str, JobWindow] = {}
        self._busy = False
        self._again: bool | None = None  # a refresh asked while one was reading (forced or not), done after it
        self._thread: QThread | None = None
        self._worker: LoaderWorker | None = None
        self._summary_thread: QThread | None = None
        self._summary_worker: SummaryWorker | None = None
        self._thumb_thread: QThread | None = None
        self._thumb_worker: ThumbnailWorker | None = None
        self._retired: list[tuple[QThread, QObject | None]] = []  # stopped threads still reading (_stop_worker)
        self._generation = 0
        self._force_summaries = False
        self.summaries: dict[str, JobSummary] = {}
        self._error = ""
        self._select_when_loaded: str | None = None
        self.relion_version: str | None = None  # of the loaded RELION, once relion_pipeliner --version answered
        self.version_warning: str | None = None
        self._version_call: _Call | None = None
        self._pipeliner_exe: str | None = self.env.which("relion_pipeliner")  # PATH is searched once, not per refresh

        self._build_ui()
        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self._poll)
        self.clock = QTimer(self)
        self.clock.timeout.connect(self.tree.refresh_times)
        self.clock.timeout.connect(self.graph.refresh_running)
        self.clock.timeout.connect(self.actions.end_hung_runs)
        self.clock.start(30_000)
        self.queue_timer = QTimer(self)
        self.queue_timer.timeout.connect(self._poll_queue)
        self.usage_timer = QTimer(self)
        self.usage_timer.timeout.connect(self._poll_usage)
        self._restore_settings()
        self._apply_usage_setting()
        self.open_project(project_dir)
        self._check_version()
        pace_splitters(self)  # drags of the window's splitters, paced (ui/pacing.py)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        self.tree = JobTreeView(self.type_names)
        self.graph = JobGraphView(self.type_names)
        self.info = JobInfoPanel(self.defs, self.env, self.type_names)
        self.info.summaries = self.summaries
        self.logs = LogPanel()

        # filter row above the job views
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter jobs (name, alias, type, queue)")
        self.search.setClearButtonEnabled(True)
        self.status_filter = QComboBox()
        self.status_filter.addItems(list(STATUS_FILTERS))
        # as wide as its shorter items (the list shows them in full): the filter row can be narrow
        self.status_filter.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.status_filter.setMinimumContentsLength(12)  # in wide characters: "Failed or aborted" fits
        self.search.setMinimumWidth(14 * self.search.fontMetrics().averageCharWidth())

        def toggle(text: str, tip: str) -> QToolButton:  # small: the filter row fits a narrow window
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setCheckable(True)
            b.setAutoRaise(True)
            return b
        self.starred_only = toggle(style.STAR, "Only starred jobs (and the jobs they come from); Job → Star marks one")
        self.hide_failed = toggle("⊘", "Hide failed and aborted jobs")
        self.search.textChanged.connect(self._apply_filter)
        self.status_filter.currentIndexChanged.connect(self._apply_filter)
        self.hide_failed.toggled.connect(self._apply_filter)
        self.starred_only.toggled.connect(self._apply_filter)
        self.workspaces = WorkspaceControls(self)
        self.workspaces.switched.connect(self._on_workspace)
        self.workspaces.changed.connect(self.refresh)  # a new stamp: a quick rebuild, no new read of the pipeline
        self.workspaces.message.connect(lambda m: self.statusBar().showMessage(m, 6000))
        # List / Tree: a small switch at the end of the filter row (not a row of tabs of its own)
        self.views = QStackedWidget()
        self.views.addWidget(self.tree)
        self.views.addWidget(self.graph)
        self.view_switch = QTabBar()
        self.view_switch.setObjectName("view_switch")
        self.view_switch.setDrawBase(False)
        self.view_switch.setExpanding(False)
        self.view_switch.setDocumentMode(True)
        for i, (name, keys) in enumerate((("List", "Ctrl+1"), ("Tree", "Ctrl+2"))):
            self.view_switch.addTab(name)
            self.view_switch.setTabToolTip(i, f"{name} ({QKeySequence(keys).toString(QKeySequence.NativeText)})")
        self.view_switch.currentChanged.connect(self.views.setCurrentIndex)
        self.views.currentChanged.connect(self.view_switch.setCurrentIndex)

        filt = QHBoxLayout()
        filt.setContentsMargins(0, 0, 0, 0)
        filt.addWidget(self.workspaces.combo)
        filt.addWidget(self.search, 1)
        filt.addWidget(self.status_filter)
        filt.addWidget(self.starred_only)
        filt.addWidget(self.hide_failed)
        editor = self.graph.editor  # Edit: the tree's cards arranged by hand (ui/graph_edit.py)
        editor.save_requested.connect(self._save_arrangement)
        editor.message.connect(lambda m: self.statusBar().showMessage(m, 15000))
        editor.editing_changed.connect(lambda on: on and self.views.setCurrentWidget(self.graph))
        self.edit_bar = EditBar(editor)  # its tools while Edit is on, above the tree
        self.edit_bar.hide()
        editor.editing_changed.connect(self._show_tree_controls)
        self.views.currentChanged.connect(self._show_tree_controls)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(4, 4, 0, 4)
        lv.addLayout(filt)
        lv.addWidget(self.edit_bar)
        lv.addWidget(self.views)

        self.right = QSplitter(Qt.Vertical)
        self.right.addWidget(self.info)
        self.right.addWidget(self.logs)
        self.right.setSizes([400, 300])
        self.split = QSplitter(Qt.Horizontal)
        self.split.addWidget(left)
        self.split.addWidget(self.right)
        self.split.setSizes([700, 600])
        self.setCentralWidget(self.split)

        self.actions = JobActions(self, self.defs, self.env, self.type_names, self.tomo, self.readonly,
                                  flag_source=self.flag_source)
        self.info.forms = self.actions.forms  # the editor's forms, also read-only
        self.actions.new_menu.settings = self.settings  # New job's Recent, the same in every project
        self.actions.changed.connect(self._force_refresh)
        self.actions.select.connect(self._select_soon)
        self.actions.runs.connect(self.tree.set_runs)
        self.actions.runs.connect(self.info.set_runs)
        self.actions.runs.connect(self.graph.set_runs)
        self.actions.runs.connect(lambda held: self._each_window("set_runs", held))
        self.actions.stale_jobs.connect(self.tree.set_stale)
        self.actions.stale_jobs.connect(self.graph.set_stale)
        self.actions.stale_jobs.connect(self.info.set_stale)
        self.actions.stale_jobs.connect(lambda stale: self._each_window("set_stale", stale))
        self.actions.message.connect(lambda m: self.statusBar().showMessage(m, 6000))
        self.actions.star.connect(self.set_star)
        self.actions.created.connect(self.workspaces.join)  # new jobs go in the workspace shown
        self.actions.workspace_menu = self.workspaces.job_menu
        self.actions.job_menu.insertMenu(self.actions.act_finished, self.workspaces.job_menu)

        tb = QToolBar("Main")
        tb.setObjectName("main_toolbar")
        tb.setMovable(False)
        self.addToolBar(tb)
        # the project
        self.act_open = self._action(tb, "Open project…", QKeySequence.Open, self._choose_project)
        self.act_refresh = self._action(tb, "Refresh", QKeySequence.Refresh, self._force_refresh)
        explain(self.act_open, "Open another RELION project")
        explain(self.act_refresh, "Read the project again now (it is also read every few seconds)")
        tb.addSeparator()
        # its jobs
        self.new_btn = QToolButton()
        self.new_btn.setDefaultAction(self.actions.act_new)  # its text, tooltip and enabled state
        self.new_btn.setMenu(self.actions.new_menu)
        self.new_btn.setPopupMode(QToolButton.InstantPopup)
        bold = QFont(self.new_btn.font())
        bold.setBold(True)
        self.actions.act_new.setFont(bold)  # the button may take the action's font when the action changes
        self.new_btn.setFont(bold)
        tb.addWidget(self.new_btn)
        for a in (self.actions.act_clone, self.actions.act_continue, self.actions.act_run, self.actions.act_stop_runs):
            tb.addAction(a)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        self.readonly_label = QLabel("Read-only")
        self.readonly_label.setToolTip("Opened with --readonly: nothing in the project is changed (stars, workspaces and main "
                                       "inputs are kept for this session only)")
        self.readonly_label.setStyleSheet("QLabel { color: white; background: #b26b00; border-radius: 4px; "
                                          "padding: 2px 8px; font-weight: bold; }")
        self.act_readonly = tb.addWidget(self.readonly_label)
        self.act_readonly.setVisible(self.readonly)
        # the job views: List/Tree, and the tree's own controls (with the tree only). What does not fit a narrow
        # window goes in the toolbar's » menu.
        tb.addWidget(self.view_switch)
        self._tree_controls = [tb.addSeparator()]
        for a in self.graph.controls.actions:
            b = QToolButton()
            b.setDefaultAction(a)
            self._tree_controls.append(tb.addWidget(b))  # its own toolbar entry, hidden with the list (not `a`)
        self._show_tree_controls()
        # List/Tree: the switch above the job views (Ctrl+1, Ctrl+2); the tree's own controls are next to the switch
        self.act_tree = self._action(None, "List", "Ctrl+1", lambda: self.views.setCurrentWidget(self.tree))
        self.act_graph = self._action(None, "Tree", "Ctrl+2", lambda: self.views.setCurrentWidget(self.graph))
        self.act_fit = self._action(None, "Fit tree", "Ctrl+0", self._fit_graph)
        self.all_links = self.graph.controls.all_links  # (an action, checkable)
        self._action(None, "Find", QKeySequence.Find, lambda: (self.search.setFocus(), self.search.selectAll()))
        act_quit = self._action(None, "Quit", QKeySequence.Quit, self.close)

        self.act_prefs = self._action(None, "Preferences…", "Ctrl+,", self.show_preferences)  # no standard key on Linux
        self.act_editor = self.actions.act_editor
        self.act_editor.setShortcut(QKeySequence("Ctrl+E"))
        self.addAction(self.act_editor)
        self.act_popout = self._action(None, "Open viewer in its own window", "Ctrl+Shift+P", self.info.pop_out)
        self.act_job_window = self._action(None, "Open job in its own window", "Ctrl+Return",
                                           lambda: self.current and self.open_job_window(self.current))
        explain(self.act_job_window, "The selected job's overview, options, results and logs in a window of its own "
                                     "(also: double-click the job)")
        self.act_shortcuts = self._action(None, "Keyboard shortcuts", QKeySequence.HelpContents, self.show_shortcuts)
        self.act_about = self._action(None, "About cryo-savanna", None, self.show_about)

        mb = self.menuBar()
        project = mb.addMenu("Project")
        for a in (self.act_open, self.act_refresh, None, self.actions.act_import, self.actions.act_undelete,
                  self.actions.act_disk, None,
                  self.act_prefs, None, act_quit):
            project.addSeparator() if a is None else project.addAction(a)
        mb.addMenu(self.actions.job_menu)
        mb.addMenu(self.workspaces.menu)
        mb.addMenu(self.actions.cli_menu)
        mb.addMenu(self.actions.external_menu)
        view = mb.addMenu("View")
        for a in (self.act_tree, self.act_graph, self.act_fit):
            view.addAction(a)
        arrange = view.addMenu("Tree layout")
        for a in (self.graph.editor.act_edit, None, *self.graph.editor.tools):
            arrange.addSeparator() if a is None else arrange.addAction(a)
        self.act_tomo = QAction("Tomography job menu", self)
        self.act_tomo.setCheckable(True)
        self.act_tomo.setChecked(self.tomo)
        self.act_tomo.setToolTip("New job offers RELION's tomography jobs (like relion --tomo); chosen "
                                 "automatically when the project has tomography jobs")
        self.act_tomo.toggled.connect(self._set_tomo)
        job_items = self.actions.job_menu.actions()  # right below "New job"
        self.actions.job_menu.insertAction(job_items[1] if len(job_items) > 1 else None, self.act_tomo)
        view.addAction(self.act_tomo)
        view.addAction(self.act_editor)
        view.addAction(self.act_job_window)
        view.addAction(self.act_popout)
        help_menu = mb.addMenu("Help")
        help_menu.addAction(self.act_shortcuts)
        help_menu.addAction(self.act_about)

        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(
            lambda pos: self.actions.context_menu(self.tree._name(self.tree.indexAt(pos)) if self.tree.indexAt(pos).isValid()
                                                  else None, self.tree.viewport().mapToGlobal(pos)))
        self.graph.context_requested.connect(self.actions.context_menu)
        for view in (self.tree, self.graph):  # the jobs the open job editor takes inputs from
            self.actions.editor_inputs.connect(view.set_inputs)
            view.drag_started.connect(self._on_job_drag)  # to an input field of the job editor

        self.status_project = QLabel()
        self.status_state = StatusLine()
        self.statusBar().addWidget(self.status_project, 1)
        self.statusBar().addPermanentWidget(self.status_state)

        self.tree.job_selected.connect(self._on_job)
        self.graph.job_selected.connect(self._on_graph_job)
        self.tree.job_activated.connect(self._on_job_activated)
        self.graph.job_activated.connect(self._on_job_activated)
        self.info.job_link.connect(self.select_job)
        self.info.tool_requested.connect(self.actions.request_tool)
        self.info.main_input_requested.connect(self.set_main_input)
        self.info.log_requested.connect(self.logs.show_log)

    def _action(self, tb: QToolBar | None, text: str, shortcut, slot) -> QAction:
        a = QAction(text, self)
        if shortcut is not None:
            a.setShortcut(QKeySequence(shortcut))
        a.triggered.connect(slot)
        self.addAction(a)
        if tb is not None:
            tb.addAction(a)
        return a

    # ------------------------------------------------------------------ preferences and help
    def show_preferences(self) -> None:
        dlg = PreferencesDialog(self.settings, self, self.env)
        if dlg.exec() != PreferencesDialog.Accepted:
            return
        s = self.settings
        self.poll_s, self.queue_poll_s = _intervals(setting(s, "poll_s"), setting(s, "queue_poll_s"))
        self.poll_timer.start(int(self.poll_s * 1000))
        if self.queue_poll_s > 0 and self.slurm_client.available:
            self.queue_timer.start(int(self.queue_poll_s * 1000))
        else:
            self.queue_timer.stop()
        if self.info.cache is not None:
            self.info.cache.max_disk = setting(s, "cache_mb") * 1024 * 1024
        apply_environment(s)
        apply_relion_defaults(s, self.env)
        if thumbnails_on(s):
            self._start_thumbnails()
        else:
            self._stop_thumbnails()
            self.graph.set_thumbnails_on(False)
        self._pipeliner_exe = self.env.which("relion_pipeliner")
        self.actions.set_own_scratch(setting(s, "scratch_own"))
        self.actions.set_local_queue(setting(s, "gpu_queue"),
                                     thread_limit(s) if setting(s, "thread_queue") else 0)
        self.actions.auto_continue = setting(s, "auto_continue")
        self.actions.editor.refresh_defaults()  # an open editor shows the new scratch directory
        self._apply_usage_setting()
        style.apply_theme(QApplication.instance(), setting(s, "theme"))
        self.actions.set_editor_place(setting(s, "editor"))
        self.set_job_view(setting(s, "job_view"))
        self._update_status()

    def show_shortcuts(self) -> None:
        TextDialog("Keyboard shortcuts", shortcuts_html(self), self).show()

    def show_about(self) -> None:
        import qtpy

        exe = self.env.which("relion_pipeliner")
        # never asked here: --version can take long on a busy node (the background check fills it in)
        version = self.relion_version or ("still asking" if self._version_call is not None else "?")
        rows = [("cryo-savanna", f"v{__version__}"), ("Job definitions", f"RELION {self.defs.version}"),
                ("relion_pipeliner", f"{exe} ({version})" if exe else "not on PATH"),
                ("Qt", f"{qtpy.API_NAME} {qtpy.QT_VERSION}")]
        loader = getattr(self, "loader", None)  # none when the folder given at the start was not opened
        rows.append(("Project", str(loader.project_dir) if loader is not None else "none open"))
        notice = html_escape(LICENSE_NOTICE).replace("\n", "<br>")
        html = "<h3>cryo-savanna</h3><p>A GUI for RELION 5.1 projects.</p><table cellpadding=3>" + "".join(
            f"<tr><td style='color:gray'>{k}</td><td>{html_escape(v)}</td></tr>" for k, v in rows) + "</table>" + (
            f"<p>{html_escape(COPYRIGHT)}<br>{notice}</p>")
        TextDialog("About cryo-savanna", html, self).show()

    def _set_tomo(self, tomo: bool) -> None:
        self.tomo = tomo
        self.actions.set_tomo(tomo)
        self._update_title()

    def _update_title(self) -> None:
        d = self.loader.project_dir if getattr(self, "loader", None) else ""
        self.setWindowTitle(f"cryo-savanna v{__version__} — {d}" + (" [tomo]" if self.tomo else "")
                            + (" [read-only]" if self.readonly else ""))

    def _show_tree_controls(self, *_) -> None:
        tree = self.views.currentWidget() is self.graph
        for a in self._tree_controls:
            a.setVisible(tree)
        self.edit_bar.setVisible(tree and self.graph.editor.editing)

    def _fit_graph(self) -> None:
        self.views.setCurrentWidget(self.graph)
        self.graph.fit()

    # ------------------------------------------------------------------ project loading
    def open_project(self, project_dir: Path) -> None:
        # main inputs chosen, stars given and workspaces made here are the project's (read-only: for this session only)
        root = Path(project_dir).resolve()
        loader = ProjectLoader(project_dir, self.defs, main_inputs=MainInputs(root, persist=not self.readonly),
                               stars=Stars(root, persist=not self.readonly),
                               workspaces=Workspaces(root, persist=not self.readonly),
                               arrangement=Arrangement(root, persist=not self.readonly))
        if not self.graph.editor.finish():  # the tree's arrangement being edited: saved, discarded or kept on
            return
        if not loader.is_project() and not self._generate_pipeline(loader.project_dir):
            if self.snapshot is None:
                self._update_status()
            return
        self._stop_worker()
        for w in list(self.job_windows.values()):  # of the project open before
            w.close()
        self.loader = loader
        self.snapshot = None
        self.current = None
        self.workspaces.set_store(loader.workspaces)  # every job shown
        self._thread = QThread(self)
        self._worker = LoaderWorker(loader)
        self._worker.moveToThread(self._thread)
        self.request_refresh.connect(self._worker.refresh)
        self._worker.loaded.connect(self._on_loaded)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_finished)
        self._thread.start()
        self.actions.set_project(loader.project_dir)
        self.info.main_inputs = loader.main_inputs
        self._tomo_decided = not self.tomo_auto
        self.summaries.clear()
        self._optsets_seen.clear()
        self.tree.clear_summaries()
        self.graph.clear_summaries()
        self._summary_thread = QThread(self)
        self._summary_worker = SummaryWorker(loader.project_dir)
        self._summary_worker.moveToThread(self._summary_thread)
        self.request_summaries.connect(self._summary_worker.update)
        self._summary_worker.ready.connect(self._on_summaries)
        self._summary_thread.start()
        self._update_title()
        self.info.cache = ThumbCache(loader.project_dir, max_disk_mb=setting(self.settings, "cache_mb"))
        self.graph.clear_thumbnails()
        self._start_thumbnails()
        self.slurm_monitor = SlurmMonitor(loader.project_dir, self.slurm_client, persist=not self.readonly)
        self._show_queue(QueueState())
        self.info.history.clear()
        self.actions.set_slurm(self.slurm_monitor)
        self.refresh(force=True)
        self.poll_timer.start(int(self.poll_s * 1000))
        if self.queue_poll_s > 0 and self.slurm_client.available:
            self.queue_timer.start(int(self.queue_poll_s * 1000))
        else:
            self.queue_timer.stop()

    def load_now(self) -> None:
        """Load synchronously (tests and first paint)."""
        snap = self.loader.refresh(force=True)
        if snap is not None:
            self._on_loaded(snap)

    def load_summaries_now(self) -> None:
        """Read all job summaries synchronously (tests and screenshots)."""
        reader = SummaryReader(self.loader.project_dir)
        assert self.snapshot is not None, "no project read yet"
        self._on_summaries(self.loader.project_dir,
                           {n: reader.summarize(i, self.snapshot.pipeline) for n, i in self.snapshot.jobs.items()})

    def _force_refresh(self) -> None:
        self._force_summaries = True
        self.refresh(force=True)

    def refresh(self, force: bool = False) -> None:
        if self._worker is None:
            return
        if self._busy:  # the read going may have looked before a change: read again after it, not never
            self._again = force or bool(self._again)
            return
        self._busy = True
        self.request_refresh.emit(force)

    def _poll(self) -> None:
        self.refresh()
        if not self.right.isHidden():  # hidden: the job's windows show it
            self.logs.refresh()
            self.info.refresh_viewers()
        for w in list(self.job_windows.values()):
            w.refresh()

    @Slot(object)
    def _on_loaded(self, snap: ProjectSnapshot) -> None:
        if snap.project_dir != self.loader.project_dir:
            return
        prev, self.snapshot = self.snapshot, snap
        self._error = ""
        if not self._tomo_decided:
            self._tomo_decided = True
            if any(j.process.is_tomo_type for j in snap.jobs.values()) != self.tomo:
                self.act_tomo.setChecked(not self.tomo)  # → _set_tomo
        self.tree.set_snapshot(snap)
        self.graph.set_snapshot(snap)
        self.actions.set_snapshot(snap)
        self.workspaces.set_snapshot(snap)  # before the filter: the workspace shown may be gone
        if self.tree.proxy.is_active():  # what the filter shows may have changed; without one, all is shown
            self._apply_filter()
        if self._summary_worker is not None:
            self._generation += 1
            self._summary_worker.generation = self._generation
            self.request_summaries.emit(snap, self._generation, self._force_summaries)
            self._force_summaries = False
        if self._thumb_worker is not None:
            self._thumb_worker.generation = self._generation
            self.request_thumbnails.emit(snap, self._generation)
        if self.current not in snap.jobs:
            self.current = None
        if self._select_when_loaded in snap.jobs:
            self.select_job(self._select_when_loaded)
            self._select_when_loaded = None
        elif self.current is None and snap.jobs:
            self.select_job(list(snap.jobs)[-1])  # newest job, like RELION's GUI
        else:
            # another job writing to its log makes a snapshot at every poll: the selected job's files are
            # only looked at again (job.star, its outputs, its viewers) when the job itself changed
            if prev is not None and prev.pipeline is snap.pipeline and self.current in snap.jobs \
                    and prev.jobs.get(self.current) == snap.jobs[self.current]:
                self.info.keep_job(snap)
            else:
                self.info.show_job(snap, self.current)
            self.logs.refresh()
        for job, w in list(self.job_windows.items()):
            w.show_snapshot(snap, changed=prev is None or prev.pipeline is not snap.pipeline
                            or prev.jobs.get(job) != snap.jobs.get(job))
        if self.queue_state.checked_at == 0 and self.queue_timer.isActive():
            self._poll_queue()  # first look at the queue as soon as the jobs are known
        self._complete_selections(snap)
        self._update_status()

    # ------------------------------------------------------------------ optimisation sets of Select jobs
    def _complete_selections(self, snap: ProjectSnapshot) -> None:
        """Write the optimisation sets of finished Select jobs on tomography particles, which RELION does not
        write, and add them to the pipeline (in a thread; project/tomo_select.py). Each job is looked at once per
        change of its files."""
        if self.readonly or self._optsets_call is not None:
            return
        nodes = snap.pipeline.nodes
        todo = [n for n in tomo_select.candidates(snap.pipeline)
                if n in snap.jobs and (n, snap.jobs[n].modified) not in self._optsets_seen
                and any(tomo_select.set_for(f) not in nodes for f in tomo_select.particle_outputs(snap.pipeline, n))]
        if not todo:
            return
        self._optsets_seen.update((n, snap.jobs[n].modified) for n in todo)
        project, pipeline = snap.project_dir, snap.pipeline

        def work() -> list[str]:
            return [s for job in todo for s in tomo_select.complete(project, job, pipeline)]
        call = self._optsets_call = _Call(("optsets", project), work)
        call.signals.done.connect(self._on_optsets)
        QThreadPool.globalInstance().start(call)

    @Slot(object, object)
    def _on_optsets(self, tag, result) -> None:
        self._optsets_call = None
        if tag[1] != self.loader.project_dir:  # another project by now
            return
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"Optimisation set of a Select job not written: {result}", 15000)
        elif result:
            self.statusBar().showMessage(f"Wrote {', '.join(result)}: the optimisation set of the selected particles, "
                                         "for the next jobs' \"Input optimisation set\"", 15000)
            self.refresh(force=True)

    # ------------------------------------------------------------------ RELION version
    def _check_version(self) -> None:
        """Ask the loaded RELION its version (off the GUI thread: --version can be slow on a busy node)."""
        exe = self.env.which("relion_pipeliner")
        if exe is None:
            return
        self._version_call = _Call(("version",), lambda: relion_version(exe))
        self._version_call.signals.done.connect(self._on_version)
        QThreadPool.globalInstance().start(self._version_call)

    @Slot(object, object)
    def _on_version(self, tag, result) -> None:
        self._version_call = None
        self.set_relion_version(None if isinstance(result, Exception) else result)

    def set_relion_version(self, version: str | None) -> None:
        """Warn once per RELION version that differs from the one cryo-savanna was made for; mark it in the status bar."""
        self.relion_version = version
        self.version_warning = version_warning(version, self.defs.version)
        self._update_status()
        if self.version_warning and self.settings.value("relion_version_warned") != version:
            self.settings.setValue("relion_version_warned", version)
            box = QMessageBox(QMessageBox.Warning, "Different RELION version", self.version_warning,
                              QMessageBox.Ok, self)
            box.setObjectName("version_warning")  # macOS shows no title on message boxes
            box.open()

    # ------------------------------------------------------------------ threads and GPUs in use here
    def _apply_usage_setting(self) -> None:
        """Preferences → Status bar: look at the threads and GPUs in use every USAGE_POLL_S, or not at all."""
        if setting(self.settings, "show_usage"):
            if not self.usage_timer.isActive():
                self.usage_timer.start(int(USAGE_POLL_S * 1000))
            self._poll_usage()  # now, also with a new limit
        else:
            self.usage_timer.stop()
            self.usage, self.usage_error = None, ""
            self._update_status()

    def _poll_usage(self) -> None:
        if self._usage_busy:
            return
        self._usage_busy = True
        limit = thread_limit(self.settings)
        fn = self.usage_fn or (lambda: usage(GpuQueue(), limit))
        call = _Call(("usage",), fn)
        call.signals.done.connect(self._on_usage)
        self._usage_tasks.add(call)
        self._usage_pool.start(call)

    @Slot(object, object)
    def _on_usage(self, tag, result) -> None:
        self._usage_tasks = {t for t in self._usage_tasks if t.tag is not tag}
        self._usage_busy = False
        if not setting(self.settings, "show_usage"):
            return  # switched off while it looked
        if isinstance(result, Exception):
            self.usage, self.usage_error = None, f"{type(result).__name__}: {result}"
        else:
            self.usage, self.usage_error = result, ""
        self._update_status()

    # ------------------------------------------------------------------ SLURM
    def _poll_queue(self) -> None:
        if self._queue_busy or self.slurm_monitor is None or self.snapshot is None:
            return
        self._queue_busy = True
        monitor, statuses = self.slurm_monitor, {n: j.status for n, j in self.snapshot.jobs.items()}
        self._start(_Call(("queue", monitor), lambda: monitor.poll(statuses)))

    def queue_now(self) -> QueueState:
        """Look at the queue synchronously (tests)."""
        assert self.slurm_monitor is not None and self.snapshot is not None, "no project read yet"
        state = self.slurm_monitor.poll({n: j.status for n, j in self.snapshot.jobs.items()})
        self._show_queue(state)
        return state

    def _request_history(self, job: str) -> None:
        """SLURM history (sacct) of a job that went to the queue, for the overview."""
        monitor = self.slurm_monitor
        if monitor is None or not self.slurm_client.available:
            return

        def history():  # the run logs and job.star are read here, not in the window's thread
            if not (monitor.mapper.history(job) or monitor.mapper.goes_to_queue(job)):
                return None  # never sent to the queue: nothing to show
            return monitor.history(job)

        self._start(_Call(("history", monitor, job), history))

    def history_now(self, job: str) -> None:
        assert self.slurm_monitor is not None, "no project read yet"
        self.info.set_history(job, self.slurm_monitor.history(job))

    def _start(self, call: _Call) -> None:
        call.signals.done.connect(self._on_call)
        self._queue_tasks.add(call)
        self._queue_pool.start(call)

    @Slot(object, object)
    def _on_call(self, tag, result) -> None:
        self._queue_tasks = {t for t in self._queue_tasks if t.tag is not tag}
        if tag[1] is not self.slurm_monitor:  # another project by now
            if tag[0] == "queue":
                self._queue_busy = False
            return
        if tag[0] == "queue":
            self._queue_busy = False
            if isinstance(result, Exception):
                result = QueueState(available=True, error=str(result), checked_at=time.time())
            shown = {j for j in (self.current, *self.job_windows) if j is not None}
            before = {job: style.queue_entry(self.queue_state, job) for job in shown}
            self._show_queue(result)
            for job in shown:
                if style.queue_entry(result, job) != before[job]:
                    self._request_history(job)  # it moved in the queue: show the new SLURM state
        elif tag[0] == "history":
            job = tag[2]
            if result is None:
                return
            if isinstance(result, SlurmError):
                result = f"sacct: {result}"
            elif isinstance(result, Exception):
                result = f"{type(result).__name__}: {result}"
            self.info.set_history(job, result)
            if job in self.job_windows:
                self.job_windows[job].info.set_history(job, result)

    def _show_queue(self, state: QueueState) -> None:
        self.queue_state = state
        self.tree.set_queue(state)
        self.graph.set_queue(state)
        self.info.set_queue(state)
        self._each_window("set_queue", state)
        self.actions.set_queue(state)
        self.actions.mark_lost(state.lost)  # ended in SLURM without telling RELION: failed (aborted) now
        self._update_status()

    @Slot(object, object)
    def _on_summaries(self, project_dir: Path, batch: dict[str, JobSummary]) -> None:
        if project_dir != self.loader.project_dir:  # queued by the reader of the project open before
            return
        # a running job is summarized again at every change of its files, mostly to the same summary
        batch = {n: s for n, s in batch.items() if self.summaries.get(n) != s}
        if not batch:
            return
        self.summaries.update(batch)
        self.tree.set_summaries(batch)
        self.graph.set_summaries(batch)
        if self.current in batch and self.snapshot is not None:
            self.info.show_job(self.snapshot, self.current)
        for job, w in self.job_windows.items():
            if job in batch and self.snapshot is not None and not w.gone:
                w.info.show_job(self.snapshot, job)

    @Slot(str)
    def _on_failed(self, msg: str) -> None:
        if self.sender() is not self._worker:  # the loader of the project open before
            return
        self._error = msg
        self._update_status()

    @Slot()
    def _on_finished(self) -> None:
        if self.sender() is not self._worker:  # the loader of the project open before
            return
        self._busy = False
        again, self._again = self._again, None
        if again is not None:
            self.refresh(again)

    def _stop_worker(self, wait_ms: int = 3000) -> None:
        """Stop the loader and summary threads of the project open now. A thread still reading after
        ``wait_ms`` (a big file over a slow file system) finishes on its own: it is kept, with its
        worker, until then, as destroying either while it runs aborts the program."""
        if self._summary_thread is not None:
            self._generation += 1
            if self._summary_worker is not None:
                self._summary_worker.generation = self._generation  # stop a running pass
            try:
                self.request_summaries.disconnect()
            except (RuntimeError, TypeError):
                pass
            self._retire(self._summary_thread, self._summary_worker, wait_ms)
            self._summary_thread = None
            self._summary_worker = None
        self._stop_thumbnails(wait_ms)
        if self._thread is not None:
            try:
                self.request_refresh.disconnect()
            except (RuntimeError, TypeError):
                pass
            self._retire(self._thread, self._worker, wait_ms)
            self._thread = None
            self._worker = None
            self._busy, self._again = False, None

    def _start_thumbnails(self) -> None:
        """The thread making the cards' thumbnails (ui/thumbnail_worker.py), when the preference shows them."""
        on = thumbnails_on(self.settings) and self.loader is not None
        self.graph.set_thumbnails_on(on)
        if not on or self._thumb_thread is not None:
            return
        self._thumb_thread = QThread(self)
        self._thumb_worker = ThumbnailWorker(self.loader.project_dir, self.info.cache)
        self._thumb_worker.moveToThread(self._thumb_thread)
        self.request_thumbnails.connect(self._thumb_worker.update)
        self._thumb_worker.ready.connect(self._on_thumbnails)
        self._thumb_thread.start()
        if self.snapshot is not None:
            self._thumb_worker.generation = self._generation
            self.request_thumbnails.emit(self.snapshot, self._generation)

    def _stop_thumbnails(self, wait_ms: int = 3000) -> None:
        if self._thumb_thread is None:
            return
        if self._thumb_worker is not None:
            self._thumb_worker.generation = -1  # stop a running pass
        try:
            self.request_thumbnails.disconnect()
        except (RuntimeError, TypeError):
            pass
        self._retire(self._thumb_thread, self._thumb_worker, wait_ms)
        self._thumb_thread = None
        self._thumb_worker = None

    @Slot(object, object)
    def _on_thumbnails(self, project_dir: Path, batch: dict) -> None:
        if project_dir != self.loader.project_dir or self._thumb_worker is None:  # the project open before
            return
        self.graph.set_thumbnails(batch)

    def load_thumbnails_now(self) -> None:
        """Make every card's thumbnail synchronously (tests and screenshots)."""
        assert self.snapshot is not None, "no project read yet"
        worker = ThumbnailWorker(self.loader.project_dir, self.info.cache)
        worker.ready.connect(self._on_thumbnails)
        if self._thumb_worker is None:  # thumbnails off: shown all the same
            self.graph.set_thumbnails_on(True)
            self._thumb_worker = worker
        worker.update(self.snapshot, worker.generation)

    def _retire(self, thread: QThread, worker: QObject | None, wait_ms: int) -> None:
        thread.quit()
        if thread.wait(wait_ms):
            return
        entry = (thread, worker)
        self._retired.append(entry)
        thread.finished.connect(lambda: self._retired.remove(entry) if entry in self._retired else None)

    def background_busy(self) -> bool:
        """Whether a background read is still going: a loader or summary thread, an squeue/sacct call,
        a --help run or a viewer's read. All of them only read."""
        from cryo_savanna.viewers import tasks
        threads = any(t.isRunning() for t in self.findChildren(QThread))
        pools = [self._queue_pool, self.actions.editor._flags_pool, self.actions._look_pool] + (
            [tasks._POOL] if tasks._POOL else [])
        return threads or any(p.activeThreadCount() for p in pools)

    def _update_status(self) -> None:
        snap = self.snapshot
        if snap is None:
            self.status_project.setText("No project")
            return
        counts: dict[str, int] = {}
        for j in snap.jobs.values():
            counts[j.status] = counts.get(j.status, 0) + 1
        parts = [f"{len(snap.jobs)} jobs"] + [f"{n} {s.lower()}" for s, n in counts.items() if s != "Succeeded"]
        self.status_project.setText(f"{snap.project_dir}   ·   " + ", ".join(parts))
        pipeliner = self._pipeliner_exe
        updated = f"updated {time.strftime('%H:%M:%S', time.localtime(snap.loaded_at))}"
        state = []
        if self.usage is not None:
            state += [t for t in (self.usage.text(), self.usage.ram_text()) if t]
        elif self.usage_error:
            state.append("RELION here: ⚠ cannot tell")
        state += [f"polling every {self.poll_s:g} s"] + (["read-only"] if self.readonly else [])
        if not pipeliner:
            state.append("relion_pipeliner not found")
        q = self.queue_state
        if q.available and q.checked_at:
            queued, running = q.counts()
            text = f"SLURM: {queued} queued, {running} running"
            if q.lost:
                text += f", {len(q.lost)} ended without telling RELION"
            if q.error:
                text = f"SLURM: ⚠ {q.error}"
            state.append(text)
        warnings = [f"⚠ {self._error}"] if self._error else []
        if self.version_warning:
            warnings.append(f"⚠ RELION {self.relion_version} (made for {self.defs.version})")
        self.status_state.set_parts(warnings, updated, state)
        tip = f"relion_pipeliner: {pipeliner or 'not on PATH'}"
        if self.usage is not None:
            tip += ("\n\nThreads and GPUs RELION jobs use on this machine (anyone's, any project; "
                    f"limit: Preferences → Local thread queue):\n{self.usage.detail or 'none'}"
                    + ("\n\nRAM: in use by every program on this machine (GB = 1024³ bytes)"
                       if self.usage.ram_text() else ""))
        elif self.usage_error:
            tip += f"\n\nThreads and GPUs in use: {self.usage_error}"
        self.status_state.setToolTip(tip + (f"\n\n{self.version_warning}" if self.version_warning else ""))

    def show_error(self, text: str, log: str = "") -> None:
        """An error nothing caught (ui/errors.py): what was being done did not finish; the rest goes on."""
        self.statusBar().showMessage(f"⚠ Unexpected error: {text}" + (f"   ·   details in {log}" if log else ""), 30000)

    def set_main_input(self, job: str, node: str) -> None:
        """Place ``job`` under the producer of ``node`` in the list and the tree ("": the default again)."""
        try:
            if self.loader.main_inputs is None:  # not kept for this project
                return
            self.loader.main_inputs.set(job, node or None)
        except OSError as e:
            QMessageBox.warning(self, "Main input", f"Cannot save the choice: {e}")
            return
        self.statusBar().showMessage(f"{job.rstrip('/')}: main input {node or 'back to the default'}", 6000)
        self._force_refresh()

    def set_star(self, job: str, on: bool) -> None:
        try:
            if self.loader.stars is None:
                return
            self.loader.stars.set(job, on)
        except OSError as e:
            QMessageBox.warning(self, "Star", f"Cannot save the star: {e}")
            self.actions.update_state()  # the action back as it was
            return
        self.statusBar().showMessage(f"{job.rstrip('/')}: {'starred' if on else 'star removed'}", 6000)
        self.refresh()  # a new stars stamp: a quick rebuild, no new read of the pipeline

    def _save_arrangement(self, positions) -> None:
        """Edit turned off with Save: the tree's cards as arranged (None: the automatic layout again)."""
        store = self.loader.arrangement if getattr(self, "loader", None) is not None else None
        if store is None:
            return
        try:
            store.save(positions, self.snapshot.jobs if self.snapshot is not None else ())
        except OSError as e:
            QMessageBox.warning(self, "Tree layout", f"Cannot save the arrangement: {e}")
            return
        if self.readonly:
            self.statusBar().showMessage("Arrangement kept for this session (read-only).", 6000)
        self.refresh()  # a new stamp: a quick rebuild, no new read of the pipeline

    # ------------------------------------------------------------------ selection
    def _select_soon(self, name: str) -> None:
        """Select a job now, or as soon as it shows up in the pipeline."""
        if self.snapshot is not None and name in self.snapshot.jobs:
            self.select_job(name)
        else:
            self._select_when_loaded = name

    def select_job(self, name: str) -> None:
        if not self.tree.select_job(name):  # hidden by the filter: show it anyway
            self._on_job(name)

    @Slot(str)
    def _on_job(self, name: str) -> None:
        if self.snapshot is None or name not in self.snapshot.jobs:
            return
        self.current = name
        self.actions.set_current(name)
        self.workspaces.set_current(name)
        self.graph.select_job(name)
        self.info.show_job(self.snapshot, name)
        self.logs.show_job(self.snapshot.project_dir / name)
        if name not in self.info.history:
            self._request_history(name)

    @Slot(str)
    def _on_graph_job(self, name: str) -> None:
        self.select_job(name)

    # ------------------------------------------------------------------ a job in a window of its own
    def set_job_view(self, place: str) -> None:
        """"window": a job's overview, options, results and logs in a window of its own (double-click it); "docked":
        on the right of this window, for the selected job."""
        place = "docked" if place == "docked" else "window"
        if place == self.job_view:
            return
        self.job_view = place
        docked = place == "docked"
        self.right.setVisible(docked)
        self.tree.setExpandsOnDoubleClick(docked)  # double-click opens the job (the arrow still expands)
        if docked:  # not kept up to date while hidden
            self.logs.refresh()
            self.info.refresh_viewers()
        else:
            self.info.setCurrentIndex(0)  # no viewer of the hidden panel is read for every job selected

    @Slot(str)
    def _on_job_activated(self, name: str) -> None:
        """A job double-clicked in the list or the tree."""
        if self.job_view == "window":
            self.open_job_window(name)

    def open_job_window(self, name: str) -> JobWindow | None:
        """The job's window, made if needed, brought to the front."""
        if self.snapshot is None or name not in self.snapshot.jobs:
            return None
        w = self.job_windows.get(name)
        if w is None:
            w = JobWindow(name, self.defs, self.env, self.type_names, self)
            p = w.info
            p.summaries, p.forms, p.cache = self.summaries, self.actions.forms, self.info.cache
            p.main_inputs = self.info.main_inputs
            p.queue, p.held, p.stale = self.queue_state, self.info.held, self.info.stale
            p.history = self.info.history  # the same SLURM histories
            p.job_link.connect(self._on_window_link)
            p.tool_requested.connect(self.actions.request_tool)
            p.main_input_requested.connect(self.set_main_input)
            w.closed.connect(self._on_job_window_closed)
            self.job_windows[name] = w
            w.show_snapshot(self.snapshot)
            self._place_window(w)
            if name not in self.info.history:
                self._request_history(name)
        w.show()
        w.raise_()
        w.activateWindow()
        return w

    def _place_window(self, w: QWidget) -> None:
        """Next to the main window's centre, each new one a little further down and right, on the same screen."""
        n = len(self.job_windows) - 1
        main = self.frameGeometry()
        screen = (getattr(self, "screen", lambda: None)() or QApplication.primaryScreen()).availableGeometry()
        w.resize(min(w.width(), screen.width() - 40), min(w.height(), screen.height() - 40))
        r = w.frameGeometry()
        r.moveCenter(main.center())
        r.translate(30 * (n % 8), 30 * (n % 8))
        r.moveLeft(max(screen.left(), min(r.left(), screen.right() - r.width())))
        r.moveTop(max(screen.top(), min(r.top(), screen.bottom() - r.height())))
        w.move(r.topLeft())

    def _on_job_drag(self, job: str | None) -> None:
        """A job dragged from the list or the tree (None: dropped or given up): the job editor's fields it fits."""
        shown = self.actions.editor_shown()
        self.actions.editor.show_drag(job if shown else None)
        if job is not None and not shown:
            self.statusBar().showMessage("Drop a job on an input field of the job editor (New job, Clone, Continue…) "
                                         "to fill it with that job's output", 6000)

    def _on_window_link(self, name: str) -> None:
        """A link to another job in a job's window: that job, selected here and in a window of its own."""
        self.select_job(name)
        self.open_job_window(name)

    def _on_job_window_closed(self, job: str) -> None:
        self.job_windows.pop(job, None)

    def _each_window(self, method: str, *args) -> None:
        """Call this method of every job window's JobInfoPanel."""
        for w in list(self.job_windows.values()):
            getattr(w.info, method)(*args)

    def _apply_filter(self) -> None:
        statuses = STATUS_FILTERS[self.status_filter.currentText()]
        members = self._workspace_jobs()
        self.tree.set_filter(self.search.text(), statuses, self.hide_failed.isChecked(), self.starred_only.isChecked(),
                             members)
        visible = None if not self.tree.proxy.is_active() else set(self.tree.visible_jobs())
        self.graph.set_dimmed(visible, visible - members if visible is not None and members is not None else set())
        if self.current is not None and self.tree.current_job() is None and visible and self.current in visible:
            self.tree.select_job(self.current, scroll=False)  # filtered out a moment ago (a new job, not yet in it)

    def _workspace_jobs(self) -> set[str] | None:
        """The jobs of the workspace shown (None: every job is)."""
        name = self.workspaces.active()
        if name is None:
            return None
        if self.snapshot is None or self.loader.workspaces is None:
            return set()
        # from the store, not the snapshot: one read before a change made here can arrive after it
        return self.loader.workspaces.jobs(name) & self.snapshot.jobs.keys()

    def _on_workspace(self, name: str | None) -> None:
        """Another workspace shown: its jobs (the newest selected, if the one selected is not one of them), with
        the tree centred on them."""
        self._apply_filter()
        if name is None or self.snapshot is None:
            return
        members = self._workspace_jobs() or set()
        if not members:
            self.statusBar().showMessage(f"Workspace “{name}” has no jobs yet: Job → Workspaces puts the selected "
                                         "job in it, and the jobs made now go in it.", 10000)
            return
        if self.current not in members:
            self.select_job([n for n in self.snapshot.jobs if n in members][-1])
        else:
            self.tree.select_job(self.current)  # scrolled to
        self.graph.center_on_jobs(members)

    def _generate_pipeline(self, folder: Path) -> bool:
        """A folder without default_pipeline.star: if it has job folders, offer to generate one from them.
        True when the folder has a pipeline now."""
        jobs = find_job_dirs(folder)
        if not jobs:
            QMessageBox.warning(self, "Not a RELION project", f"{folder} has no default_pipeline.star.")
            return False
        if ask_generate(folder, len(jobs), self.readonly, self, other_folder=False) != "generate":
            return False
        return run_rebuild(folder, self.defs, new=True, type_names=self.type_names, parent=self) is not None

    def _choose_project(self) -> None:
        start = str(self.loader.project_dir) if self.snapshot else str(Path.cwd())
        d = QFileDialog.getExistingDirectory(self, "Open RELION project", start)
        if d:
            self.open_project(Path(d))

    # ------------------------------------------------------------------ settings
    def _restore_settings(self) -> None:
        s = self.settings
        if s.value("geometry"):
            self.restoreGeometry(s.value("geometry"))
        else:
            self.resize(1400, 850)
        for key, splitter in (("split", self.split), ("right", self.right)):
            if s.value(key):
                splitter.restoreState(s.value(key))
        self.views.setCurrentIndex(int(s.value("view", 0)))
        if s.value("state"):
            self.restoreState(s.value("state"))  # where the job editor dock was
        if s.value("editor_geometry"):  # and its own window
            self.actions.editor_window.placed = self.actions.editor_window.restoreGeometry(s.value("editor_geometry"))
        self.actions.set_editor_place(setting(s, "editor"))
        self.set_job_view(setting(s, "job_view"))
        self.actions.set_own_scratch(setting(s, "scratch_own"))
        self.actions.set_local_queue(setting(s, "gpu_queue"),
                                     thread_limit(s) if setting(s, "thread_queue") else 0)
        self.actions.auto_continue = setting(s, "auto_continue")
        self.actions.hide_editor()

    def closeEvent(self, e) -> None:
        if not self.graph.editor.finish():  # the tree's arrangement being edited: cancelled, the window stays
            e.ignore()
            return
        s = self.settings
        s.setValue("geometry", self.saveGeometry())
        s.setValue("split", self.split.saveState())
        s.setValue("right", self.right.saveState())
        s.setValue("view", self.views.currentIndex())
        s.setValue("state", self.saveState())
        if self.actions.editor_window.placed:
            s.setValue("editor_geometry", self.actions.editor_window.saveGeometry())
        s.sync()  # now: the program may end without the usual clean-up (app.run_gui)
        self.poll_timer.stop()
        self.queue_timer.stop()
        self.usage_timer.stop()
        self.clock.stop()
        self.hide()  # the window goes at once; what follows can take a moment
        for w in list(self.job_windows.values()):  # and the jobs' windows with it
            w.close()
        if not self.actions.wait(5000):  # a change to the project: always let it finish writing
            print("cryo-savanna: waiting for the last change to the project to be written…", file=sys.stderr,
                  flush=True)
            self.actions.wait(-1)
        self._queue_pool.waitForDone(2000)
        self._usage_pool.waitForDone(2000)
        self._stop_worker(2000)  # reads still going after this are simply dropped (run_gui)
        super().closeEvent(e)
