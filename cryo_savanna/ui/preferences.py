# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Preferences (kept in QSettings) and the Help menu's keyboard shortcuts and About boxes."""

from __future__ import annotations

import os

from qtpy.QtCore import QSettings, Qt
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QStyle,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from cryo_savanna.env.relion_env import RelionEnv
from cryo_savanna.images.cache import cache_root, cache_size_mb, clear_cache
from cryo_savanna.project import scratch
from cryo_savanna.project.gpu_queue import cpu_threads
from cryo_savanna.ui import download
from cryo_savanna.ui.busy import run_busy, when_done
from cryo_savanna.ui.style import THEMES

# key, default, what it is
DEFAULTS = {
    "poll_s": 2.0,  # seconds between looks at the project
    "queue_poll_s": 20.0,  # seconds between looks at the SLURM queue (0 = off)
    "cache_mb": 2048,  # micrograph previews kept on disk
    "chimerax": "",  # ChimeraX to use instead of the one on PATH
    "theme": "light",  # colours of the window: light or dark (style.THEMES; a saved "system" is light)
    "editor": "docked",  # where the job editor opens (EDITOR_PLACES)
    "job_view": "window",  # where a job's overview, options, results and logs are shown (JOB_VIEW_PLACES)
    "scratch_dir": "",  # default "Copy particles to scratch directory" of new jobs (as $RELION_SCRATCH_DIR)
    "scratch_own": False,  # a savanna_NNN subdirectory when another job uses the scratch directory (off: as RELION's GUI)
    "gpu_queue": True,  # runs of jobs that use GPUs of this machine wait until those GPUs are free
    "thread_queue": True,  # runs of jobs that compute here wait until enough of this machine's threads are free
    "thread_limit": 0,  # the threads RELION jobs may take on this machine (0: all its logical CPUs)
    "show_usage": True,  # the status bar shows the threads and GPUs RELION jobs use on this machine
    "auto_continue": False,  # relion_refine jobs that hit the SLURM time limit are continued from their last iteration
    "thumbnails": "on",  # images on the job tree's cards (THUMBNAIL_CHOICES; auto: not over a remote X11 display)
    "download_template": "",  # Copy download command's template (ui/download.py); empty: download.DEFAULT_TEMPLATE
}

SCRATCH_VAR = scratch.ENV_VAR

EDITOR_PLACES = {"docked": "Docked in the main window", "window": "In its own window"}
JOB_VIEW_PLACES = {"window": "In a window of its own (double-click a job)",
                   "docked": "Docked in the main window (the selected job)"}
THUMBNAIL_CHOICES = {"on": "Always shown", "auto": "Automatic: shown, except over a remote X11 display (ssh -X)",
                     "off": "Never shown"}
CHOICES = {"theme": THEMES, "editor": EDITOR_PLACES, "job_view": JOB_VIEW_PLACES, "thumbnails": THUMBNAIL_CHOICES}  # preferences with fixed values
# the defaults of these changed (the job editor docked again, the job's overview in its own window): a value saved
# before is dropped once, as every OK in the preferences saved every value, chosen or not
RESET_ONCE = ("layout_v2", ("editor",))

# keys handled inside the viewers (not QActions, so not found by shortcuts_html's scan)
VIEWER_KEYS = [
    ("Micrographs, tilts, tables", "↑ / ↓", "Previous / next row"),
    ("Images", "Wheel / drag", "Zoom / pan; zoomed in, the region is read again at full detail"),
    ("3D surface", "Drag / wheel", "Rotate (as in ChimeraX) / zoom"),
    ("Galleries", "Ctrl+click, Shift+click", "Select several; double-click opens one image"),
    ("Select classes", "Click", "Select or unselect a class (as relion_display)"),
    ("Exclude tilt images", "Enter or Space", "Keep / exclude the tilt image, then go to the next"),
    ("Exclude tilt images", "[ / ]", "Previous / next tilt series"),
    ("Selection windows", "Ctrl+S", "Save the selection"),
]


def setting(settings: QSettings, key: str):
    """A preference with its type (QSettings gives strings back on some platforms)."""
    default = DEFAULTS[key]
    v = settings.value(key, default)
    if isinstance(default, bool):
        return str(v).lower() not in ("false", "0", "no")
    if isinstance(default, float):
        try:
            return float(v)
        except (TypeError, ValueError):
            return default
    if isinstance(default, int):
        try:
            return int(float(v))
        except (TypeError, ValueError, OverflowError):
            return default
    v = str(v or "")
    if key in CHOICES and v not in CHOICES[key]:
        return default
    return v


_set_here: str | None = None  # the CRYO_SAVANNA_CHIMERAX value these preferences put in the environment


def remote_display() -> bool:
    """Whether the window is drawn over the network: an X11 display on another host (ssh -X sets DISPLAY to
    localhost:10.0). A local one is ":0", or a socket path (XQuartz)."""
    from qtpy.QtGui import QGuiApplication
    if QGuiApplication.platformName() != "xcb":
        return False
    host = os.environ.get("DISPLAY", "").rpartition(":")[0]
    return bool(host) and host != "unix" and not host.startswith("/")


def thumbnails_on(settings: QSettings) -> bool:
    """Thumbnails on the job tree's cards: the preference, Automatic meaning not over a remote display."""
    choice = setting(settings, "thumbnails")
    return choice == "on" or (choice == "auto" and not remote_display())


def reset_changed_defaults(settings: QSettings) -> None:
    """Drop, once, the saved values of preferences whose default changed (RESET_ONCE)."""
    flag, keys = RESET_ONCE
    if settings.value(flag):
        return
    for key in keys:
        settings.remove(key)
    settings.setValue(flag, True)


def thread_limit(settings: QSettings) -> int:
    """The thread queue's limit on this machine: the preference, else (0) its logical CPUs."""
    return setting(settings, "thread_limit") or cpu_threads()


def apply_environment(settings: QSettings) -> None:
    """Preferences that work through the environment: a ChimeraX chosen here (a CRYO_SAVANNA_CHIMERAX
    set in the shell wins); and the download command's template, for every view's Copy download command."""
    global _set_here
    download.set_template(setting(settings, "download_template"))
    current = os.environ.get("CRYO_SAVANNA_CHIMERAX")
    if current is not None and current != _set_here:
        return  # the shell's
    chimerax = setting(settings, "chimerax")
    if chimerax:
        os.environ["CRYO_SAVANNA_CHIMERAX"] = _set_here = chimerax
    elif current is not None:
        del os.environ["CRYO_SAVANNA_CHIMERAX"]
        _set_here = None


def apply_relion_defaults(settings: QSettings, env: RelionEnv) -> None:
    """Preferences that act as RELION_* variables for the job editor's defaults: the scratch
    directory, as $RELION_SCRATCH_DIR (one set in the shell wins)."""
    env.set_default(SCRATCH_VAR, setting(settings, "scratch_dir"))


class PreferencesDialog(QDialog):
    def __init__(self, settings: QSettings, parent=None, env: RelionEnv | None = None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.settings = settings
        form = QFormLayout()
        self.theme = QComboBox()
        for key, text in THEMES.items():
            self.theme.addItem(text, key)
        self.theme.setCurrentIndex(self.theme.findData(setting(settings, "theme")))
        self.theme.setToolTip("Light or dark colours")
        form.addRow("Theme", self.theme)
        self.editor = QComboBox()
        for key, text in EDITOR_PLACES.items():
            self.editor.addItem(text, key)
        self.editor.setCurrentIndex(self.editor.findData(setting(settings, "editor")))
        self.editor.setToolTip("Where New job, Clone, Continue and the Job editor action (Ctrl+E) open the job editor")
        form.addRow("Job editor", self.editor)
        self.job_view = QComboBox()
        for key, text in JOB_VIEW_PLACES.items():
            self.job_view.addItem(text, key)
        self.job_view.setCurrentIndex(self.job_view.findData(setting(settings, "job_view")))
        self.job_view.setToolTip("Where a job's overview, options, results and logs are shown: a window for each job "
                                 "double-clicked in the list or the tree, or a panel on the right of the main "
                                 "window that follows the selected job")
        form.addRow("Job overview and results", self.job_view)
        self.thumbnails = QComboBox()
        for key, text in THUMBNAIL_CHOICES.items():
            self.thumbnails.addItem(text, key)
        self.thumbnails.setCurrentIndex(self.thumbnails.findData(setting(settings, "thumbnails")))
        self.thumbnails.setToolTip(
            "A small image or plot on each job's card in the tree: the classes, a map's slices, the newest "
            "micrograph or tomogram, the FSC, ... (read in the background, and kept in the image cache). Over a "
            "remote X11 display (ssh -X) every frame is sent as pixels, and images compress far less than text: "
            "panning and zooming the tree gets slower. Automatic shows them except there (now: "
            f"{'a remote display, not shown' if remote_display() else 'a local display, shown'}).")
        form.addRow("Job tree thumbnails", self.thumbnails)
        self.poll = QDoubleSpinBox()
        self.poll.setRange(0.5, 600)
        self.poll.setSuffix(" s")
        self.poll.setValue(setting(settings, "poll_s"))
        self.poll.setToolTip("How often cryo-savanna looks for changes made by RELION (--poll)")
        form.addRow("Look for changes every", self.poll)
        self.queue = QDoubleSpinBox()
        self.queue.setRange(0, 3600)
        self.queue.setSuffix(" s")
        self.queue.setSpecialValueText("never")
        self.queue.setValue(setting(settings, "queue_poll_s"))
        self.queue.setToolTip("How often squeue is asked (--queue-poll); never = no SLURM monitor")
        form.addRow("Look at the SLURM queue every", self.queue)
        self.cache = QSpinBox()
        self.cache.setRange(0, 1_000_000)
        self.cache.setSuffix(" MB")
        self.cache.setValue(setting(settings, "cache_mb"))
        self.cache.setToolTip("Micrograph previews kept on disk, for all projects together; the oldest go first")
        clear = QPushButton("Empty it now")
        clear.clicked.connect(self._clear_cache)
        self.cache_info = QLabel()
        self._cache_label()
        row = QHBoxLayout()
        row.addWidget(self.cache)
        row.addWidget(clear)
        holder = QWidget()
        holder.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        form.addRow("Image cache", holder)
        form.addRow("", self.cache_info)
        self.chimerax = QLineEdit(setting(settings, "chimerax"))
        self.chimerax.setPlaceholderText("chimerax on PATH")
        self.chimerax.setToolTip("ChimeraX to start for Open in ChimeraX ($CRYO_SAVANNA_CHIMERAX, if set, wins)")
        form.addRow("ChimeraX", self.chimerax)
        self.scratch = QLineEdit(setting(settings, "scratch_dir"))
        shell = env.get(SCRATCH_VAR) if env is not None and env.from_shell(SCRATCH_VAR) else None
        self.scratch.setPlaceholderText(f"${SCRATCH_VAR} = {shell} (wins)" if shell is not None else "none")
        self.scratch.setToolTip("Default of 'Copy particles to scratch directory' for new jobs ($RELION_SCRATCH_DIR, "
                                "if set in the shell, wins)")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_scratch)
        row = QHBoxLayout()
        row.addWidget(self.scratch)
        row.addWidget(browse)
        row.setContentsMargins(0, 0, 0, 0)
        holder = QWidget()
        holder.setLayout(row)
        form.addRow("Scratch directory", holder)
        self.scratch_own = QCheckBox("A subdirectory of its own when the directory is in use (savanna_NNN)")
        self.scratch_own.setChecked(setting(settings, "scratch_own"))
        self.scratch_own.setToolTip(
            "When a job runs on this machine (not in a Slurm queue) and its scratch directory is in use by another "
            "RELION job, it copies its particles to <directory>/savanna_NNN instead (a random 3-digit number), so "
            "the two never wipe each other's relion_volatile/. In use: a process of this machine (any user, any "
            "project, also RELION's own GUI) has it as its --scratch_dir, or a job of this project that runs here, "
            "or waits to, has it. Checked when the job starts, also a scheduled or continued one. Otherwise, and "
            "for jobs with --reuse_scratch or --keep_scratch in their additional arguments, the directory as "
            "typed. Jobs on other machines sharing the directory are not seen. RELION removes only "
            "relion_volatile/ of a job that finishes well: the copies of failed or aborted jobs stay until you "
            "delete them. Off: always the directory as typed, as in RELION's own GUI.")
        wipe = QPushButton("Wipe savanna folders…")
        wipe.setToolTip("Delete every savanna_NNN folder directly in the scratch directory, after showing them. "
                        "Jobs running with their scratch in one of them will crash.")
        wipe.clicked.connect(self._wipe_scratch)
        row = QHBoxLayout()
        row.addWidget(self.scratch_own)
        row.addStretch(1)
        row.addWidget(wipe)
        row.setContentsMargins(0, 0, 0, 0)
        holder = QWidget()
        holder.setLayout(row)
        form.addRow("", holder)
        self.gpu_queue = QCheckBox("Runs on this machine wait until their GPUs are free")
        self.gpu_queue.setChecked(setting(settings, "gpu_queue"))
        self.gpu_queue.setToolTip(
            "Jobs that use GPUs of this machine (not sent to a queue), started while their GPUs are in use by another "
            "run of cryo-savanna (of anyone on the machine) or by a RELION job nvidia-smi lists (native or External; "
            "other programs on the GPU are not waited for), wait for them instead of "
            "starting on the same GPUs and running out of their memory. A waiting run shows as \"waiting for a GPU\" "
            "and can be stopped with Job → Stop runs…. It keeps waiting when cryo-savanna is closed.")
        form.addRow("Local GPU queue", self.gpu_queue)
        self.thread_queue = QCheckBox("Runs on this machine wait until enough threads are free")
        self.thread_queue.setChecked(setting(settings, "thread_queue"))
        self.thread_queue.setToolTip(
            "Jobs that run on this machine (not sent to a queue) and have 'Number of MPI procs' or 'Number of "
            "threads' take MPI procs × threads of the limit; a run of several jobs takes what its biggest job takes. "
            "Started while too few are free, they wait. In use: what runs of cryo-savanna (of anyone on the machine) "
            "took, and the threads of RELION jobs started without it (RELION's own GUI, other projects), from their "
            "command lines (--j and MPI ranks). Jobs with neither option (Import, Subset selection…) never wait. A "
            "job asking for more than the limit waits until no RELION job runs here, then starts alone, "
            "oversubscribing the machine (you are warned). A waiting run shows as \"waiting for threads\" and can be "
            "stopped with Job → Stop runs…. It keeps waiting when cryo-savanna is closed.")
        self.thread_limit = QSpinBox()
        self.thread_limit.setRange(0, 100_000)
        self.thread_limit.setSpecialValueText(f"all logical CPUs ({cpu_threads()} here)")
        self.thread_limit.setSuffix(" threads")
        self.thread_limit.setValue(setting(settings, "thread_limit"))
        self.thread_limit.setToolTip("How many threads RELION jobs may take on this machine together. 0: all its "
                                     "logical CPUs (counted on each machine cryo-savanna runs on). Lower it to keep "
                                     "cores free for other work.")
        self.thread_limit.setEnabled(self.thread_queue.isChecked())
        self.thread_queue.toggled.connect(self.thread_limit.setEnabled)
        row = QHBoxLayout()
        row.addWidget(self.thread_queue)
        row.addStretch(1)
        row.addWidget(QLabel("Limit"))
        row.addWidget(self.thread_limit)
        row.setContentsMargins(0, 0, 0, 0)
        holder = QWidget()
        holder.setLayout(row)
        form.addRow("Local thread queue", holder)
        self.show_usage = QCheckBox("Show the threads and GPUs RELION jobs use, and the RAM in use, on this machine")
        self.show_usage.setChecked(setting(settings, "show_usage"))
        self.show_usage.setToolTip(
            "Next to \"updated HH:MM:SS\" at the bottom of the window: threads in use of the thread queue's limit "
            "and GPUs in use, by RELION jobs of anyone on this machine (with the local queue or without it), looked "
            "at every few seconds, and the machine's RAM in use (by every program) of its total. The tooltip says "
            "which runs hold them.")
        form.addRow("Status bar", self.show_usage)
        self.auto_continue = QCheckBox("Continue jobs that hit the SLURM time limit")
        self.auto_continue.setChecked(setting(settings, "auto_continue"))
        self.auto_continue.setToolTip(
            "Class2D, Class3D, InitialModel, Refine3D and MultiBody jobs that SLURM ended at their time limit are "
            "continued from the last iteration they finished, with the same settings, at most 3 times per run of the "
            "job. Only while cryo-savanna is open and looks at the queue. Off: the status bar says so, and "
            "Job → Continue… has the last iteration filled in.")
        form.addRow("SLURM", self.auto_continue)
        self.download = QLineEdit(setting(settings, "download_template"))
        self.download.setPlaceholderText(download.DEFAULT_TEMPLATE)
        self.download.setToolTip(
            "The command Copy download command puts on the clipboard (Files tab, and a job's right-click menu), to "
            "paste into a terminal on the machine you sit at: over X11 only the clipboard reaches it. {path}: the "
            "absolute path (with several files, the word holding it is repeated for each); {user}: the login name "
            f"here ({download.detected_user()}); {{host}}: this machine's name ({download.detected_host()}). "
            "Behind a jump host, or for a name from your ~/.ssh/config, write that name instead of {host}, e.g. "
            "rsync -avP cluster:{path} . or scp -r me@login.example.org:{path} . Empty: "
            f"{download.DEFAULT_TEMPLATE}")
        form.addRow("Download command", self.download)
        self._env = env
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(QLabel("<span style='color:gray'>Command-line options (--poll, --queue-poll) win over these "
                             "for that session.</span>"))
        lay.addWidget(buttons)

    def _cache_label(self) -> None:
        """Where the cache is and how big: one look at every cached image, so in a thread (a full cache
        on a network home is tens of thousands of files)."""
        root = cache_root()
        self.cache_info.setText(f"<span style='color:gray'>{root} — measuring…</span>")
        when_done(self, cache_size_mb, lambda mb: self.cache_info.setText(
            f"<span style='color:gray'>{root} — {mb:.0f} MB now</span>"))

    def _browse_scratch(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Scratch directory", self.scratch.text().strip())
        if d:
            self.scratch.setText(d)

    def scratch_base(self) -> str:
        """The scratch directory new jobs get: $RELION_SCRATCH_DIR from the shell, else the one typed here."""
        env = self._env
        if env is not None and env.from_shell(SCRATCH_VAR):
            return (env.get(SCRATCH_VAR) or "").strip()
        return self.scratch.text().strip()

    def _wipe_scratch(self) -> None:
        base = self.scratch_base()
        title = "Wipe savanna folders"
        if not base:
            QMessageBox.information(self, title, "No scratch directory is set: there is nothing to search.")
            return
        dirs = scratch.own_dirs(base)
        if not dirs:
            QMessageBox.information(self, title, f"No savanna_NNN folders in {base}.")
            return
        if WipeScratchDialog(base, dirs, self).exec() != QDialog.Accepted:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:  # particle copies of many jobs: minutes to delete, in a thread with the window alive
            errors = run_busy(lambda: scratch.wipe(dirs), f"Deleting {len(dirs)} savanna_NNN folders in {base}…", self)
        finally:
            QApplication.restoreOverrideCursor()
        if errors:
            QMessageBox.warning(self, title, f"Deleted {len(dirs) - len(errors)} of {len(dirs)} folders. "
                                "These could not be deleted:\n\n" + "\n".join(errors))
        else:
            QMessageBox.information(self, title, f"Deleted {len(dirs)} folder{'s' if len(dirs) != 1 else ''} "
                                    f"from {base}.")

    def _clear_cache(self) -> None:
        # only cryo-savanna's own files: the root may hold other things
        run_busy(clear_cache, "Emptying the image cache…", self)
        self._cache_label()

    def accept(self) -> None:
        s = self.settings
        s.setValue("poll_s", self.poll.value())
        s.setValue("queue_poll_s", self.queue.value())
        s.setValue("cache_mb", self.cache.value())
        s.setValue("chimerax", self.chimerax.text().strip())
        s.setValue("scratch_dir", self.scratch.text().strip())
        s.setValue("scratch_own", self.scratch_own.isChecked())
        s.setValue("gpu_queue", self.gpu_queue.isChecked())
        s.setValue("thread_queue", self.thread_queue.isChecked())
        s.setValue("thread_limit", self.thread_limit.value())
        s.setValue("show_usage", self.show_usage.isChecked())
        s.setValue("auto_continue", self.auto_continue.isChecked())
        s.setValue("download_template", self.download.text().strip())
        s.setValue("theme", self.theme.currentData())
        s.setValue("editor", self.editor.currentData())
        s.setValue("job_view", self.job_view.currentData())
        s.setValue("thumbnails", self.thumbnails.currentData())
        super().accept()


class WipeScratchDialog(QDialog):
    """Shows the savanna_NNN folders that would be deleted, and the risk; Cancel is the default."""

    def __init__(self, base: str, dirs, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Wipe savanna folders")
        n = len(dirs)
        icon = QLabel()
        icon.setPixmap(self.style().standardIcon(QStyle.SP_MessageBoxWarning).pixmap(40, 40))
        self.warning = text = QLabel(
            f"<b>Delete {n} savanna_NNN folder{'s' if n != 1 else ''} in {base}, and everything in them?</b>"
            "<p>Jobs that are running now with their scratch directory in one of these folders <b>will "
            "crash</b>: RELION reads their particles from there. Jobs queued to start later are not affected "
            "(RELION makes the folder again). Wipe them only when no job using scratch is running.</p>"
            "<p>This cannot be undone.</p>")
        text.setWordWrap(True)
        top = QHBoxLayout()
        top.addWidget(icon, 0, Qt.AlignTop)
        top.addWidget(text, 1)
        self.paths = QPlainTextEdit("\n".join(str(d) for d in dirs))
        self.paths.setReadOnly(True)
        self.paths.setLineWrapMode(QPlainTextEdit.NoWrap)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.delete = buttons.addButton(f"Delete {n} folder{'s' if n != 1 else ''}", QDialogButtonBox.DestructiveRole)
        self.delete.setAutoDefault(False)
        cancel = buttons.button(QDialogButtonBox.Cancel)
        cancel.setDefault(True)
        cancel.setFocus()
        self.delete.clicked.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(QLabel("Folders to delete:"))
        lay.addWidget(self.paths, 1)
        lay.addWidget(buttons)
        self.resize(620, 420)


def shortcuts_html(window) -> str:
    """Every keyboard shortcut of the window's actions, and the keys of the viewers."""
    rows = []
    seen = set()
    for a in window.findChildren(type(window.actions.act_clone)):
        keys = a.shortcut().toString(QKeySequence.NativeText)
        text = a.text().replace("&", "").rstrip("…")
        if keys and (text, keys) not in seen:
            seen.add((text, keys))
            rows.append((text, keys))
    rows.sort(key=lambda r: r[0].lower())
    out = ["<h3>Menus and toolbar</h3><table cellpadding=3>"]
    out += [f"<tr><td><b>{k}</b></td><td>{t}</td></tr>" for t, k in rows]
    out.append("</table><h3>Viewers</h3><table cellpadding=3>")
    out += [f"<tr><td><b>{k}</b></td><td>{w}: {t}</td></tr>" for w, k, t in VIEWER_KEYS]
    out.append("</table>")
    return "\n".join(out)


class TextDialog(QDialog):
    def __init__(self, title: str, html: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.text = QTextBrowser()
        self.text.setOpenExternalLinks(True)
        self.text.setHtml(html)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(self.text)
        lay.addWidget(buttons)
        self.resize(560, 620)
        self.setAttribute(Qt.WA_DeleteOnClose)
