# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Job lineage tree: each job sits under the job that produced its primary input."""

from __future__ import annotations

import contextlib
import time

from qtpy.QtCore import QEvent, QModelIndex, QSortFilterProxyModel, Qt, Signal
from qtpy.QtGui import QFont, QGuiApplication, QPalette, QStandardItem, QStandardItemModel
from qtpy.QtWidgets import QAbstractItemView, QHeaderView, QTreeView

from cryo_savanna.project.snapshot import JobInfo, ProjectSnapshot
from cryo_savanna.project.summary import JobSummary
from cryo_savanna.ui import style
from cryo_savanna.ui.job_drag import start_job_drag

NAME_ROLE = Qt.UserRole + 1  # job name ("Class2D/job005/") on column 0
SORT_ROLE = Qt.UserRole + 2
STARRED_ROLE = Qt.UserRole + 3  # on column 0
ICON_ROLE = Qt.UserRole + 4  # on column 0: (status, pending update) its icon was made for
BASE_TIP_ROLE = Qt.UserRole + 5  # on column 0: its tooltip without what the job editor takes from it
COLUMNS = ("Job", "Type", "Status", "Queue", "Summary", "Modified", "Also uses")
COL_JOB, COL_TYPE, COL_STATUS, COL_QUEUE, COL_SUMMARY, COL_MODIFIED, COL_ALSO = range(len(COLUMNS))

FITTED = (COL_JOB, COL_STATUS, COL_QUEUE, COL_SUMMARY)  # columns kept as wide as their contents
FEW_ROWS = 4  # changes of up to this many rows leave the fitted columns as they are (JobTreeView._many_changes)

STATUS_FILTERS = {
    "All statuses": None,
    "Active (running or scheduled)": {"Running", "Scheduled"},
    "Running": {"Running"},
    "Scheduled": {"Scheduled"},
    "Succeeded": {"Succeeded"},
    "Failed or aborted": {"Failed", "Aborted"},
}


class JobFilterProxy(QSortFilterProxyModel):
    """Text, status, star and workspace filter. Ancestors of matching jobs stay visible so the lineage is readable;
    with a workspace, those not in it are greyed."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setRecursiveFilteringEnabled(True)
        self.setSortRole(SORT_ROLE)
        self._text = ""
        self._statuses: set[str] | None = None
        self._hide_dead = False
        self._starred = False
        self._members: set[str] | None = None  # the jobs of the workspace shown (None: every job)

    def set_filter(self, text: str, statuses: set[str] | None, hide_failed: bool, starred: bool = False,
                   members: set[str] | None = None) -> None:
        def change() -> None:
            self._text = text.strip().lower()
            self._statuses = statuses
            self._hide_dead = hide_failed
            self._starred = starred
            self._members = members
        self.refilter(change)

    def outside(self, name: str) -> bool:
        """Whether ``name`` is shown only as an ancestor of jobs of the workspace, not in it."""
        return self._members is not None and name not in self._members

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):
        if role == Qt.ForegroundRole and self._members is not None and index.isValid():
            src = self.mapToSource(index)
            if self.outside(src.sibling(src.row(), COL_JOB).data(NAME_ROLE)):
                return QGuiApplication.palette().color(QPalette.PlaceholderText)
        return super().data(index, role)

    def refilter(self, change=None) -> None:
        """Re-run the filter, around ``change`` (Qt >= 6.9 wants begin/endFilterChange, Qt5 has neither)."""
        if hasattr(self, "beginFilterChange"):
            self.beginFilterChange()
            if change:
                change()
            self.endFilterChange()
        else:
            if change:
                change()
            self.invalidateFilter()

    def is_active(self) -> bool:
        return (bool(self._text) or self._statuses is not None or self._hide_dead or self._starred
                or self._members is not None)

    def filterAcceptsRow(self, row: int, parent: QModelIndex) -> bool:
        m = self.sourceModel()
        name_idx = m.index(row, COL_JOB, parent)
        status = m.index(row, COL_STATUS, parent).data(SORT_ROLE) or ""
        if self._hide_dead and status in ("Failed", "Aborted"):
            return False
        if self._statuses is not None and status not in self._statuses:
            return False
        if self._starred and not name_idx.data(STARRED_ROLE):
            return False
        if self._members is not None and name_idx.data(NAME_ROLE) not in self._members:
            return False
        if self._text:
            hay = " ".join(str(m.index(row, c, parent).data(Qt.DisplayRole) or "")
                           for c in (COL_JOB, COL_TYPE, COL_QUEUE))
            hay += " " + str(name_idx.data(NAME_ROLE) or "")
            if self._text not in hay.lower():
                return False
        return True


class JobTreeView(QTreeView):
    job_selected = Signal(str)
    job_activated = Signal(str)  # double-clicked
    drag_started = Signal(object)  # the job dragged (to an input field of the job editor); None: dropped or given up

    def __init__(self, type_names: dict[str, str], parent=None):
        super().__init__(parent)
        self.type_names = type_names
        self.source = QStandardItemModel(0, len(COLUMNS), self)
        self.source.setHorizontalHeaderLabels(COLUMNS)
        self.proxy = JobFilterProxy(self)
        self.proxy.setSourceModel(self.source)
        self.setModel(self.proxy)
        self.setUniformRowHeights(True)
        self.setAlternatingRowColors(True)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSortingEnabled(True)
        self.sortByColumn(COL_JOB, Qt.AscendingOrder)
        self.setAnimated(False)  # no animations: they cost bandwidth over X11
        h = self.header()
        h.setStretchLastSection(True)
        for c in FITTED:  # never cut an alias, a status or a summary
            h.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.setColumnHidden(COL_QUEUE, True)  # shown once SLURM is found
        self.queue = None  # slurm.QueueState
        self.held: dict = {}  # job -> pipeliner.Held: the jobs runs still going are to run
        self.stale: dict = {}  # job -> staleness.Stale: the finished jobs that are out of date
        self._items: dict[str, list[QStandardItem]] = {}
        self._structure: tuple | None = None
        self._collapsed: set[str] = set()
        self._snapshot: ProjectSnapshot | None = None
        self.summaries: dict[str, JobSummary] = {}
        self.inputs: dict[str, list[str]] = {}  # the open job editor's input jobs (set_inputs)
        self.expanded.connect(lambda i: self._collapsed.discard(self._name(i)))
        self.collapsed.connect(lambda i: self._collapsed.add(self._name(i)))
        self.selectionModel().currentChanged.connect(self._on_current)
        self.clicked.connect(self._on_clicked)
        self.doubleClicked.connect(lambda idx: idx.isValid() and self.job_activated.emit(self._name(idx)))
        self.setDragEnabled(True)  # a job onto an input field of the job editor (startDrag)
        self.setDragDropMode(QAbstractItemView.DragOnly)

    # ------------------------------------------------------------------ public
    @contextlib.contextmanager
    def _many_changes(self, rows: int | None = None):
        """Around a change of many rows: the fitted columns are measured once at the end, not after
        every cell (each time over every row: seconds for the summaries of a few hundred jobs).

        ``rows``: how many rows change, when known. Up to FEW_ROWS, the columns are left as they are: Qt
        measures a column (and paints the header again) only when a text in it changes, while measuring
        at the end always paints the header, which over X11 is sent at every poll while a job runs."""
        if rows is not None and rows <= FEW_ROWS:
            yield
            return
        h = self.header()
        fitted = [c for c in FITTED if h.sectionResizeMode(c) == QHeaderView.ResizeToContents]
        for c in fitted:
            h.setSectionResizeMode(c, QHeaderView.Fixed)
        try:
            yield
        finally:
            for c in fitted:
                h.setSectionResizeMode(c, QHeaderView.ResizeToContents)

    def set_snapshot(self, snap: ProjectSnapshot) -> None:
        prev = self._snapshot
        if prev is not None and snap.structure_key() == self._structure:
            # every poll while a job runs: only the rows of the jobs that changed are filled again (aliases
            # and parents are in the structure key, summaries and the queue come by their own calls)
            self._snapshot = snap
            changed = [name for name, info in snap.jobs.items() if prev.jobs.get(name) != info]
            with self._many_changes(len(changed)):
                for name in changed:
                    self._fill_row(self._items[name], snap.jobs[name], snap)
            if changed and self.proxy.is_active():  # no filter: every row is shown already
                self.proxy.refilter()
            return
        with self._many_changes():
            self._set_snapshot(snap)

    def _set_snapshot(self, snap: ProjectSnapshot) -> None:
        self._snapshot = snap
        key = snap.structure_key()
        selected = self.current_job()
        scroll = self.verticalScrollBar().value()
        first = self._structure is None
        self.source.removeRows(0, self.source.rowCount())
        self._items.clear()

        root = self.source.invisibleRootItem()
        stack = [(r, root) for r in reversed(snap.roots)]
        while stack:  # no recursion: a chain of jobs can be longer than Python's recursion limit
            name, parent = stack.pop()
            info = snap.jobs[name]
            row = [QStandardItem() for _ in COLUMNS]
            self._fill_row(row, info, snap)
            parent.appendRow(row)
            self._items[name] = row
            stack.extend((child, row[0]) for child in reversed(info.children))
        self._structure = key
        self.blockSignals(True)  # keep the user's collapsed set while re-expanding
        self.expandAll()
        for name in self._collapsed & self._items.keys():
            self.collapse(self.proxy.mapFromSource(self._items[name][0].index()))
        self.blockSignals(False)
        if first:
            for c in (COL_TYPE, COL_MODIFIED):
                self.resizeColumnToContents(c)
        if selected and selected in self._items:
            self.select_job(selected, scroll=False)
        self.verticalScrollBar().setValue(scroll)

    def set_stale(self, stale: dict) -> None:
        """The finished jobs that are out of date (project/staleness.py): shown with their status."""
        old, self.stale = self.stale, stale
        self._refill(old, stale)

    def _refill(self, old: dict, new: dict) -> None:
        """Fill the status and summary again of the jobs whose entry differs between ``old`` and ``new``."""
        snap = self._snapshot
        if snap is None:
            return
        changed = [name for name in old.keys() | new.keys()
                   if old.get(name) != new.get(name) and name in self._items and name in snap.jobs]
        with self._many_changes(len(changed)):
            for name in changed:
                self._fill_summary(self._items[name], snap.jobs[name], self.summaries.get(name))

    def set_runs(self, held: dict) -> None:
        """The jobs runs still going are to run (Pipeliner.held_jobs): shown with their status."""
        old, self.held = self.held, held
        self._refill(old, held)  # only those that changed (as set_stale)

    def set_queue(self, state) -> None:
        """Show each job's place in the SLURM queue (a slurm.QueueState)."""
        self.queue = state
        self.setColumnHidden(COL_QUEUE, not state.available)
        moved = [name for name, row in self._items.items()  # at every look at the queue: mostly none
                 if style.queue_entry(state, name)[:2] != (row[COL_QUEUE].text(), row[COL_QUEUE].toolTip())]
        jobs = self._snapshot.jobs if self._snapshot is not None else {}
        running = [name for name in self._items if name in jobs and jobs[name].status == "Running"]
        with self._many_changes(len(moved) + len(running)):
            for name in moved:
                self._fill_queue(self._items[name], name)
            for name in running:  # its run time: the SLURM job's
                self._fill_summary(self._items[name], jobs[name], self.summaries.get(name))
        if moved and self.proxy.is_active():  # the filter looks at the queue's text, not at the run time
            self.proxy.refilter()

    def _fill_queue(self, row: list[QStandardItem], name: str) -> None:
        text, details, kind = style.queue_entry(self.queue, name)
        item = row[COL_QUEUE]
        if item.text() != text:
            item.setText(text)
            item.setData(text, SORT_ROLE)
        if item.toolTip() != details:
            item.setToolTip(details)
        colour = style.QUEUE_COLORS[kind] if kind else None  # None: the palette's
        if item.data(Qt.ForegroundRole) != colour:  # only a change: the model tells the views of every set
            item.setData(colour, Qt.ForegroundRole)

    def refresh_times(self) -> None:
        if self._snapshot is None:
            return
        now = time.time()
        running = sum(info.status == "Running" for info in self._snapshot.jobs.values())
        with self._many_changes(running):  # "Modified" is not a fitted column
            for name, row in self._items.items():
                info = self._snapshot.jobs[name]
                row[COL_MODIFIED].setText(style.ago(info.modified, now))
                if info.status == "Running":
                    row[COL_STATUS].setText(self._status_text(info, now))

    def set_summaries(self, summaries: dict[str, JobSummary]) -> None:
        self.summaries.update(summaries)
        if self._snapshot is None:
            return
        with self._many_changes(len(summaries)):
            for name, s in summaries.items():
                row = self._items.get(name)
                if row is not None:
                    self._fill_summary(row, self._snapshot.jobs[name], s)

    def clear_summaries(self) -> None:
        self.summaries.clear()

    def set_inputs(self, inputs: dict[str, list[str]]) -> None:
        """Mark the jobs the open job editor takes inputs from ({job: [field labels]}; {} clears): a tinted
        row, the job in bold, and the fields in its tooltip."""
        old, self.inputs = self.inputs, dict(inputs)
        changed = [name for name in old.keys() | self.inputs.keys()
                   if name in self._items and old.get(name) != self.inputs.get(name)]
        with self._many_changes(len(changed)):
            for name in changed:
                self._fill_input(self._items[name], name)

    def _fill_input(self, row: list[QStandardItem], name: str) -> None:
        """Only what changes is set: every set makes the sorted, filtered list work the row out again."""
        labels = self.inputs.get(name)
        tint = style.input_tint(self.palette()) if labels else None
        for item in row:
            if item.data(Qt.BackgroundRole) != tint:
                item.setData(tint, Qt.BackgroundRole)
        job = row[COL_JOB]
        bold = None
        if labels:
            bold = QFont(self.font())
            bold.setBold(True)
        if job.data(Qt.FontRole) != bold:
            job.setData(bold, Qt.FontRole)
        tip = (job.data(BASE_TIP_ROLE) or "") + ("\n" + style.input_text(labels) if labels else "")
        if job.toolTip() != tip:
            job.setToolTip(tip)

    def changeEvent(self, e) -> None:
        super().changeEvent(e)
        if e.type() == QEvent.PaletteChange and self.inputs:  # Preferences → Theme: the tint follows
            for name in self.inputs:
                if name in self._items:
                    self._fill_input(self._items[name], name)

    def current_job(self) -> str | None:
        idx = self.currentIndex()
        return self._name(idx) if idx.isValid() else None

    def select_job(self, name: str, scroll: bool = True) -> bool:
        row = self._items.get(name)
        if row is None:
            return False
        idx = self.proxy.mapFromSource(row[0].index())
        if not idx.isValid():  # filtered out
            return False
        self.setCurrentIndex(idx)
        if scroll:
            self.scrollTo(idx)
        return True

    def set_filter(self, text: str, statuses: set[str] | None, hide_failed: bool, starred: bool = False,
                   members: set[str] | None = None) -> None:
        self.proxy.set_filter(text, statuses, hide_failed, starred, members)
        if self.proxy.is_active():
            self.expandAll()

    def visible_jobs(self) -> list[str]:
        out: list[str] = []
        stack = [QModelIndex()]
        while stack:  # depth first, in the list's order, without recursion (long chains of jobs)
            parent = stack.pop()
            kids = [self.proxy.index(r, 0, parent) for r in range(self.proxy.rowCount(parent))]
            if parent.isValid():
                out.append(self._name(parent))
            stack.extend(reversed(kids))
        return out

    def startDrag(self, supported_actions) -> None:
        """The job pressed, by name (ui/job_drag.py), not the row's cells."""
        idx = self.currentIndex()
        if not idx.isValid():
            return
        name = self._name(idx)
        info = self._snapshot.jobs.get(name) if self._snapshot is not None else None
        self.drag_started.emit(name)
        try:
            start_job_drag(self, name, style.job_label(name, info.process.alias) if info else name)
        finally:
            self.drag_started.emit(None)

    # ------------------------------------------------------------------ internals
    def _name(self, idx: QModelIndex) -> str:
        return idx.sibling(idx.row(), COL_JOB).data(NAME_ROLE)

    def _fill_row(self, row: list[QStandardItem], info: JobInfo, snap: ProjectSnapshot) -> None:
        pr = info.process
        job = row[COL_JOB]
        job.setText((style.STAR + " " if info.starred else "") + style.job_label(pr.name, pr.alias))
        job.setData(pr.name, NAME_ROLE)
        job.setData(info.starred, STARRED_ROLE)
        job.setData(pr.job_number or 0, SORT_ROLE)
        # Qt cannot tell that an icon is the one the item has: every setIcon makes the sorted, filtered
        # list and its fitted columns work the row out again, on every refresh while a job runs
        icon = (info.status, info.pending_update)
        if job.data(ICON_ROLE) != icon:
            job.setData(icon, ICON_ROLE)
            job.setIcon(style.status_icon(*icon))
        job.setData(pr.name + (f"\nalias: {pr.alias}" if pr.has_alias else "") + ("\nstarred" if info.starred else "")
                    + (f"\nworkspaces: {', '.join(info.workspaces)}" if info.workspaces else ""), BASE_TIP_ROLE)
        self._fill_input(row, pr.name)  # sets the tooltip
        t = row[COL_TYPE]
        t.setText(style.job_type(info, self.type_names))
        t.setData(t.text(), SORT_ROLE)
        t.setToolTip(pr.type_label)
        s = row[COL_STATUS]
        s.setData(info.status, SORT_ROLE)
        s.setForeground(style.status_color(info.status))
        s.setToolTip(style.status_text(info.status, info.pending_update))
        self._fill_summary(row, info, self.summaries.get(pr.name))
        self._fill_queue(row, pr.name)
        m = row[COL_MODIFIED]
        m.setText(style.ago(info.modified))
        m.setData(info.modified or 0.0, SORT_ROLE)
        m.setToolTip(style.timestamp(info.modified))
        a = row[COL_ALSO]
        labels = [style.job_label(p, snap.jobs[p].process.alias) if p in snap.jobs else p for p in info.other_parents]
        a.setText(", ".join(labels))
        a.setData(a.text(), SORT_ROLE)
        a.setToolTip("Other inputs come from:\n" + "\n".join(info.other_parents) if labels else "")

    def _status_text(self, info: JobInfo, now: float | None = None) -> str:
        text = info.status + ("*" if info.pending_update else "")
        held = self.held.get(info.name)
        if style.held_text(info.status, held):
            text += " · " + style.held_text(info.status, held)
        s = self.summaries.get(info.name)
        progress = s.progress(now, style.slurm_elapsed(self.queue, info.name)) if s is not None else ""
        if info.status == "Running" and progress:
            text += " · " + progress
        if info.status == "Succeeded" and info.name in self.stale:
            text += " · out of date"
        return text

    def _fill_summary(self, row: list[QStandardItem], info: JobInfo, s: JobSummary | None) -> None:
        row[COL_STATUS].setText(self._status_text(info))
        stale = self.stale.get(info.name) if info.status == "Succeeded" else None
        tip = style.status_text(info.status, info.pending_update)
        row[COL_STATUS].setToolTip(tip + (f"\nOut of date: {stale.text()}" if stale is not None else ""))
        item = row[COL_SUMMARY]
        item.setText(s.text() if s is not None else "")
        item.setData(item.text(), SORT_ROLE)
        item.setToolTip("\n".join(s.lines()) if s is not None else "")

    def _on_current(self, cur: QModelIndex, _prev: QModelIndex) -> None:
        if cur.isValid():
            self.job_selected.emit(self._name(cur))

    def _on_clicked(self, idx: QModelIndex) -> None:
        # Clicking "Also uses" jumps to the first of those jobs
        if idx.column() == COL_ALSO and self._snapshot is not None:
            info = self._snapshot.jobs.get(self._name(idx))
            if info and info.other_parents:
                self.select_job(info.other_parents[0])
