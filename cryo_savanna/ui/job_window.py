# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""A job's overview, options, result viewers and logs in a window of its own (Preferences → Job overview and
results): one window per job, opened by double-clicking the job in the list or the tree. The main window keeps it
up to date (MainWindow.job_windows)."""

from __future__ import annotations

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import QAction, QSplitter, QVBoxLayout, QWidget

from cryo_savanna.jobdefs.model import JobDefs
from cryo_savanna.env.relion_env import RelionEnv
from cryo_savanna.project.snapshot import ProjectSnapshot
from cryo_savanna.ui import style
from cryo_savanna.ui.job_info import JobInfoPanel
from cryo_savanna.ui.log_panel import LogPanel


class JobWindow(QWidget):
    """One job: its JobInfoPanel above its LogPanel, as on the right of the main window."""

    closed = Signal(str)  # the job

    def __init__(self, job: str, defs: JobDefs, env: RelionEnv, type_names: dict[str, str], parent=None):
        super().__init__(parent, Qt.Window)  # its own window, closed with the main one
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setAttribute(Qt.WA_QuitOnClose, False)  # closing the last one never ends the program: the main window does
        self.job = job
        self.gone = False  # the job is no longer in the pipeline (deleted)
        self.info = JobInfoPanel(defs, env, type_names)
        self.logs = LogPanel()
        self.info.log_requested.connect(self.logs.show_log)
        self.split = QSplitter(Qt.Vertical)
        self.split.addWidget(self.info)
        self.split.addWidget(self.logs)
        self.split.setSizes([500, 250])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.split)
        self.act_popout = QAction("Open viewer in its own window", self)
        self.act_popout.setShortcut(QKeySequence("Ctrl+Shift+P"))
        self.act_popout.triggered.connect(self.info.pop_out)
        self.addAction(self.act_popout)
        close = QAction("Close", self)
        close.setShortcut(QKeySequence.Close)
        close.triggered.connect(self.close)
        self.addAction(close)
        self.resize(900, 800)

    def show_snapshot(self, snap: ProjectSnapshot, changed: bool = True) -> None:
        """The project as read now; ``changed``: the job itself (or the pipeline) changed, so its files are looked
        at again."""
        if self.job not in snap.jobs:
            if not self.gone:
                self.gone = True
                self.info.show_job(snap, None)
                self.logs.show_job(None)
                self._title(snap)
            return
        was_gone, self.gone = self.gone, False
        if changed or was_gone or self.info._job != self.job:
            self.info.show_job(snap, self.job)
        else:
            self.info.keep_job(snap)
        if was_gone or self.logs.job_dir is None:
            self.logs.show_job(snap.project_dir / self.job)
        self._title(snap)

    def _title(self, snap: ProjectSnapshot) -> None:
        info = snap.jobs.get(self.job)
        label = style.job_label(self.job, info.process.alias) if info is not None else self.job.rstrip("/")
        self.setWindowTitle(f"{label} — " + ("no longer in the project" if info is None else info.status))

    def refresh(self) -> None:
        """At every poll: the logs and the viewer shown read what changed."""
        self.logs.refresh()
        self.info.refresh_viewers()

    def closeEvent(self, e) -> None:
        self.closed.emit(self.job)
        super().closeEvent(e)
