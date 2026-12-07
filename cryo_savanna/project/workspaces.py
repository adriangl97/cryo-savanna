# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Workspaces: named groups of jobs, to work on one part of a project at a time.

A job can be in any number of workspaces (or none). RELION has no such notion, so they are cryo-savanna's
own, like the stars: ``.cryo-savanna/workspaces.json`` in the project, shared by everyone who opens it,
``{"workspaces": [{"name": "Ribosome", "jobs": ["Refine3D/job011/", ...]}, ...]}`` in the order they were
made. With ``persist=False`` (--readonly) the changes only last for the session: they are kept as a list of
changes, made again to the file as it is at each read, so changes from other windows still show up.

A deleted job keeps its place in its workspaces (RELION never gives its number to another job), so it is
back in them when it is undeleted.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterable
from pathlib import Path

from cryo_savanna.project.main_inputs import GUI_DIR
from cryo_savanna.project.shared_json import read_json, update_json
from cryo_savanna.stamps import stamp as file_stamp

FILE = "workspaces.json"
ALL_JOBS = "All jobs"  # the view of every job: not a name a workspace can take

Change = Callable[[dict[str, list[str]]], dict[str, list[str]]]


class WorkspaceError(ValueError):
    """A name that cannot be used, or a workspace that is not there."""


def _parse(data: dict) -> dict[str, list[str]]:
    """name -> its jobs (in order), from the file's contents; what is not understood is left out."""
    out: dict[str, list[str]] = {}
    items = data.get("workspaces")
    if not isinstance(items, list):
        return out
    for w in items:
        if not isinstance(w, dict) or not isinstance(w.get("name"), str) or not w["name"].strip():
            continue
        jobs = w.get("jobs")
        name = w["name"].strip()
        if name not in out:
            out[name] = list(dict.fromkeys(str(j) for j in jobs)) if isinstance(jobs, list) else []
    return out


def _dump(ws: dict[str, list[str]]) -> dict:
    return {"workspaces": [{"name": n, "jobs": sorted(jobs)} for n, jobs in ws.items()]}


def check_name(name: str, taken: Iterable[str], old: str | None = None) -> str:
    """``name`` as it is kept (stripped), or WorkspaceError saying why it cannot be used. ``old``: the
    workspace being renamed (its own name, in other letter case, is fine)."""
    name = name.strip()
    if not name:
        raise WorkspaceError("A workspace needs a name.")
    if name.casefold() == ALL_JOBS.casefold():
        raise WorkspaceError(f"“{ALL_JOBS}” is the view of every job: choose another name.")
    for t in taken:
        if t != old and t.casefold() == name.casefold():
            raise WorkspaceError(f"There is already a workspace called “{t}”.")
    return name


class Workspaces:
    def __init__(self, project_dir: str | os.PathLike, persist: bool = True):
        self.path = Path(project_dir) / GUI_DIR / FILE
        self.persist = persist
        self._lock = threading.Lock()  # the loader thread reads, the GUI thread changes
        self._stamp: tuple | None = None
        self._file: dict[str, list[str]] = {}
        self._session: list[Change] = []  # changes not written (read-only)

    def stamp(self) -> tuple:
        """Changes when the workspaces change (the file, or a change of this session)."""
        with self._lock:
            return file_stamp(self.path), len(self._session)

    def all(self) -> dict[str, list[str]]:
        """name -> its jobs, in the order the workspaces were made."""
        with self._lock:
            return self._read()

    def names(self) -> list[str]:
        return list(self.all())

    def jobs(self, name: str) -> set[str]:
        return set(self.all().get(name, ()))

    def of_job(self, job: str) -> list[str]:
        """The workspaces ``job`` is in."""
        return [n for n, jobs in self.all().items() if job in jobs]

    # ------------------------------------------------------------------ changes
    def create(self, name: str, jobs: Iterable[str] = ()) -> str:
        """Make a workspace (with ``jobs`` in it); returns its name as kept."""
        name = check_name(name, self.names())
        jobs = list(jobs)

        def change(ws: dict[str, list[str]]) -> dict[str, list[str]]:
            check_name(name, ws)  # made in another window meanwhile
            ws[name] = list(dict.fromkeys(jobs))
            return ws
        self._change(change)
        return name

    def rename(self, old: str, new: str) -> str:
        new = check_name(new, self.names(), old)

        def change(ws: dict[str, list[str]]) -> dict[str, list[str]]:
            if old not in ws:
                raise WorkspaceError(f"There is no workspace called “{old}” any more.")
            check_name(new, ws, old)
            return {(new if n == old else n): jobs for n, jobs in ws.items()}
        self._change(change)
        return new

    def delete(self, name: str) -> None:
        """Remove the workspace; its jobs stay in the project (and in the other workspaces)."""
        self._change(lambda ws: {n: jobs for n, jobs in ws.items() if n != name})

    def add(self, name: str, jobs: Iterable[str]) -> None:
        self._set(name, jobs, True)

    def remove(self, name: str, jobs: Iterable[str]) -> None:
        self._set(name, jobs, False)

    def _set(self, name: str, jobs: Iterable[str], on: bool) -> None:
        jobs = list(jobs)

        def change(ws: dict[str, list[str]]) -> dict[str, list[str]]:
            if name not in ws:
                raise WorkspaceError(f"There is no workspace called “{name}” any more.")
            have, gone = ws[name], set(jobs)
            ws[name] = list(dict.fromkeys(have + jobs)) if on else [j for j in have if j not in gone]
            return ws
        self._change(change)

    # ------------------------------------------------------------------ internals
    def _read(self) -> dict[str, list[str]]:
        st = file_stamp(self.path)
        if st != self._stamp:
            self._stamp = st
            self._file = _parse(read_json(self.path))
        ws = {n: list(jobs) for n, jobs in self._file.items()}
        for change in self._session:
            try:
                ws = change(ws)
            except WorkspaceError:  # undone meanwhile in another window (the workspace deleted there)
                pass
        return ws

    def _change(self, change: Change) -> None:
        """Make ``change`` to the workspaces as they are now; other sessions write the file too (shared_json)."""
        with self._lock:
            if not self.persist:
                change(self._read())  # raises now if it cannot be made
                self._session.append(change)
                return
            self._file = _parse(update_json(self.path, lambda data: _dump(change(_parse(data)))))
            self._stamp = file_stamp(self.path)
