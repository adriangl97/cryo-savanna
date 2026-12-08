# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""The window's workspaces (project/workspaces.py): the drop-down in the filter row that picks the one shown,
the Workspace menu (new, rename, delete, switch) and Job → Workspaces, which puts the selected job (and, if
asked, the jobs downstream of it) in a workspace or takes it out.

Which workspace is shown is this window's alone, and each project opens on "All jobs".
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from qtpy.QtCore import QObject, Signal
from qtpy.QtWidgets import QAction, QComboBox, QInputDialog, QMenu, QMessageBox, QWidget

from cryo_savanna.project.snapshot import ProjectSnapshot
from cryo_savanna.project.workspaces import ALL_JOBS, Workspaces, WorkspaceError

# what the drop-down's items are (their data): every job, a workspace (its name), or an action
_ALL, _NEW, _RENAME, _DELETE = "\0all", "\0new", "\0rename", "\0delete"


def _add(menu: QMenu, text: str, slot: Callable[[bool], object]) -> QAction:
    """An action of ``menu`` calling ``slot(checked)`` (the bool passed on by name: a lambda's default argument
    would take it otherwise)."""
    a = menu.addAction(text)
    a.triggered.connect(lambda checked=False: slot(checked))
    return a


def _then(fn: Callable[..., object], *args: object) -> Callable[[bool], object]:
    """A menu slot calling ``fn(*args)`` (the action's checked state left out)."""
    return lambda _checked: fn(*args)


class WorkspaceControls(QObject):
    switched = Signal(object)  # the workspace now shown (None: every job), after a change of it
    changed = Signal()  # the workspaces were changed here: read the project again
    message = Signal(str)  # short status message

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.parent_widget = parent
        self.store: Workspaces | None = None
        self.snapshot: ProjectSnapshot | None = None
        self.current: str | None = None  # the selected job
        self._active: str | None = None
        self._names: tuple[str, ...] = ()

        self.combo = QComboBox()
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(10)
        self.combo.setToolTip("The workspace shown: its jobs, with the jobs they come from greyed "
                              "(Job → Workspaces puts a job in one)")
        self.combo.activated.connect(self._on_activated)

        self.menu = QMenu("Workspace", parent)  # the menu bar's
        self.menu.aboutToShow.connect(self._fill_menu)
        self.job_menu = QMenu("Workspaces", parent)  # Job → Workspaces, for the selected job
        self.job_menu.setToolTipsVisible(True)
        self.job_menu.aboutToShow.connect(self._fill_job_menu)
        self._fill_combo()

    # ------------------------------------------------------------------ state
    def active(self) -> str | None:
        """The workspace shown (None: every job)."""
        return self._active

    def set_store(self, store: Workspaces | None) -> None:
        """A project was opened: its workspaces, and every job shown."""
        self.store, self.snapshot, self._names = store, None, ()
        self._active = None
        self._sync()
        self.show_workspace(None)

    def set_snapshot(self, snap: ProjectSnapshot) -> None:
        self.snapshot = snap
        self._sync()

    def _sync(self) -> None:
        """The workspaces may have changed (here or in another window): one shown that is gone shows every job.
        Read from the store, not the snapshot: one read before a change made here can arrive after it."""
        names = tuple(self.store.names()) if self.store is not None else ()
        if names == self._names:
            return
        self._names = names
        self._fill_combo()
        if self._active is not None and self._active not in names:
            self.message.emit(f"Workspace “{self._active}” was deleted: showing every job.")
            self.show_workspace(None)

    def set_current(self, job: str | None) -> None:
        self.current = job
        self.job_menu.setEnabled(job is not None and self.store is not None)

    def show_workspace(self, name: str | None) -> None:
        """Show workspace ``name`` (None: every job)."""
        self._active = name
        self._select_in_combo()
        self.switched.emit(name)

    # ------------------------------------------------------------------ the drop-down
    def _fill_combo(self) -> None:
        c = self.combo
        c.blockSignals(True)
        c.clear()
        c.addItem(ALL_JOBS, _ALL)
        for n in self._names:
            c.addItem(n, n)
        c.insertSeparator(c.count())
        c.addItem("New workspace…", _NEW)
        if self._names:
            c.addItem("Rename workspace…", _RENAME)
            c.addItem("Delete workspace…", _DELETE)
        c.blockSignals(False)
        self._select_in_combo()

    def _select_in_combo(self) -> None:
        i = self.combo.findData(self._active if self._active is not None else _ALL)
        self.combo.blockSignals(True)
        self.combo.setCurrentIndex(max(i, 0))
        self.combo.blockSignals(False)

    def _on_activated(self, index: int) -> None:
        data = self.combo.itemData(index)
        if data in (_NEW, _RENAME, _DELETE):
            self._select_in_combo()  # an action, not a workspace: the one shown stays chosen
            actions: dict[str, Callable[[], object]] = {_NEW: self.new_workspace, _RENAME: self.rename_workspace,
                                                         _DELETE: self.delete_workspace}
            actions[data]()
            return
        name = None if data == _ALL else data
        if name != self._active:
            self.show_workspace(name)

    # ------------------------------------------------------------------ the Workspace menu
    def _fill_menu(self) -> None:
        m = self.menu
        m.clear()
        has = self.store is not None
        _add(m, "New workspace…", lambda _: self.new_workspace()).setEnabled(has)
        target = self._active or ""
        rename = _add(m, f"Rename “{target}”…" if target else "Rename workspace…", lambda _: self.rename_workspace())
        rename.setEnabled(has and bool(self._names))
        delete = _add(m, f"Delete “{target}”…" if target else "Delete workspace…", lambda _: self.delete_workspace())
        delete.setEnabled(has and bool(self._names))
        m.addSeparator()
        for name in (None, *self._names):
            a = _add(m, name or ALL_JOBS, _then(self.show_workspace, name))
            a.setCheckable(True)
            a.setChecked(name == self._active)

    def _ask_which(self, title: str, verb: str) -> str | None:
        """The workspace to rename or delete: the one shown, else asked for."""
        if self._active is not None:
            return self._active
        if not self._names:
            return None
        name, ok = QInputDialog.getItem(self.parent_widget, title, f"Workspace to {verb}:", list(self._names), 0, False)
        return name if ok else None

    def new_workspace(self, jobs: list[str] | None = None) -> str | None:
        """Ask for a name, make the workspace (with ``jobs``); returns its name."""
        if self.store is None:
            return None
        what = "" if not jobs else f" with {jobs[0].rstrip('/')}" + (f" and {len(jobs) - 1} downstream job(s)"
                                                                    if len(jobs) > 1 else "")
        name, ok = QInputDialog.getText(self.parent_widget, "New workspace", f"Name of the new workspace{what}:")
        if not ok:
            return None
        store = self.store
        made = self._do("New workspace", lambda: store.create(name, jobs or ()))
        if made is not None:
            self.message.emit(f"Workspace “{made}” made" + (f" with {len(jobs)} job(s)." if jobs else
                              ": Job → Workspaces puts jobs in it."))
            if not jobs:
                self.show_workspace(made)  # an empty one: the new jobs made now go in it
        return made

    def rename_workspace(self) -> None:
        store = self.store
        old = self._ask_which("Rename workspace", "rename") if store is not None else None
        if store is None or old is None:
            return
        new, ok = QInputDialog.getText(self.parent_widget, "Rename workspace", f"New name of “{old}”:", text=old)
        if not ok or new.strip() == old:
            return
        def rename() -> str:
            made = store.rename(old, new)
            if self._active == old:
                self._active = made  # still shown, by its new name (its jobs are the same)
            return made
        made = self._do("Rename workspace", rename)
        if made is not None:
            self.message.emit(f"Workspace “{old}” renamed “{made}”.")

    def delete_workspace(self) -> None:
        store = self.store
        name = self._ask_which("Delete workspace", "delete") if store is not None else None
        if store is None or name is None:
            return
        if QMessageBox.question(self.parent_widget, "Delete workspace",
                                f"Delete the workspace “{name}”?\n\nIts jobs stay in the project "
                                "(and in any other workspace they are in).") != QMessageBox.Yes:
            return
        shown = self._active == name
        if shown:
            self._active = None  # not "deleted in another window"
        if self._do("Delete workspace", lambda: store.delete(name)) is None:
            self._active = name if shown else self._active
            return
        self.message.emit(f"Workspace “{name}” deleted; its jobs stay in the project.")
        if shown:
            self.show_workspace(None)

    # ------------------------------------------------------------------ Job → Workspaces
    def _fill_job_menu(self) -> None:
        m = self.job_menu
        m.clear()
        job, snap = self.current, self.snapshot
        if job is None or snap is None or job not in snap.jobs or self.store is None:
            m.addAction("Select a job first").setEnabled(False)
            return
        label = job.rstrip("/")
        groups = self.store.all()  # not the snapshot's: a change just made is not in it yet
        mine = {n for n, jobs in groups.items() if job in jobs}
        for name in self._names:
            a = _add(m, name, partial(self.put, name, [job]))
            a.setCheckable(True)
            a.setChecked(name in mine)
            a.setToolTip(f"{'Take' if name in mine else 'Put'} {label} {'out of' if name in mine else 'in'} “{name}”")
        if self._names:
            m.addSeparator()
        down = snap.downstream(job)
        add = m.addMenu(f"Add with downstream jobs ({len(down)})")
        add.setToolTipsVisible(True)
        for name in self._names:
            _add(add, name, _then(self.put, name, down, True))
        if self._names:
            add.addSeparator()
        _add(add, "New workspace…", lambda _: self.new_workspace(down))
        having = [n for n in self._names if set(groups.get(n, ())) & set(down)]
        remove = m.addMenu("Remove with downstream jobs")
        remove.setEnabled(bool(having))
        for name in having:
            _add(remove, name, _then(self.put, name, down, False))
        m.addSeparator()
        _add(m, "New workspace with this job…", lambda _: self.new_workspace([job]))

    def put(self, name: str, jobs: list[str], on: bool) -> None:
        """Put ``jobs`` in workspace ``name``, or take them out of it."""
        store = self.store
        if store is None or not jobs:
            return
        if self._do("Workspace", lambda: (store.add if on else store.remove)(name, jobs)) is None:
            return
        what = jobs[0].rstrip("/") if len(jobs) == 1 else f"{len(jobs)} jobs"
        self.message.emit(f"{what} {'put in' if on else 'taken out of'} “{name}”.")

    def join(self, jobs: list[str]) -> None:
        """Jobs just made in this window: they go in the workspace shown, if one is."""
        if self._active is not None and jobs:
            self.put(self._active, jobs, True)

    # ------------------------------------------------------------------ helpers
    def _do(self, title: str, change: Callable[[], object]):
        """Make ``change``; a name that cannot be used, or a file that cannot be written, is said. Returns what
        ``change`` returned (True when that is None), or None when it failed."""
        try:
            out = change()
        except WorkspaceError as e:
            QMessageBox.warning(self.parent_widget, title, str(e))
            return None
        except OSError as e:
            QMessageBox.warning(self.parent_widget, title, f"Cannot save the workspaces: {e}")
            return None
        self._sync()
        self.changed.emit()
        return True if out is None else out
