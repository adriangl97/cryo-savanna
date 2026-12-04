# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""The tree's cards as arranged by hand (Edit in the tree), instead of the automatic layout (ui/graph_layout.py).

Once arranged, every card has its place, so nothing moves when jobs are added: a new job is put below the job
it comes from, in free space (graph_layout.place_new). No arrangement (an empty one) is the automatic layout.

Kept in the project like the stars: ``.cryo-savanna/layout.json``, ``{"positions": {"Class2D/job005/": [x, y],
...}}`` (the centre of each card), for everyone who opens it. With ``persist=False`` (--readonly) a saved
arrangement only lasts for the session. A deleted job keeps its place, for when it is undeleted.
"""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path

from cryo_savanna.project.main_inputs import GUI_DIR
from cryo_savanna.project.shared_json import read_json, update_json
from cryo_savanna.stamps import stamp as file_stamp

FILE = "layout.json"

Positions = dict[str, tuple[float, float]]


def _parse(data: dict) -> Positions:
    out: Positions = {}
    pos = data.get("positions")
    if not isinstance(pos, dict):
        return out
    for job, xy in pos.items():
        try:
            x, y = float(xy[0]), float(xy[1])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            out[str(job)] = (x, y)
    return out


class Arrangement:
    def __init__(self, project_dir: str | os.PathLike, persist: bool = True):
        self.path = Path(project_dir) / GUI_DIR / FILE
        self.persist = persist
        self._lock = threading.Lock()  # the loader thread reads, the GUI thread saves
        self._stamp: tuple | None = None
        self._file: Positions = {}
        self._session: Positions | None = None  # saved in this session, not written (read-only)
        self._saves = 0

    def stamp(self) -> tuple:
        """Changes when the arrangement changes (the file, or a save of this session)."""
        with self._lock:
            return file_stamp(self.path), self._saves

    def positions(self) -> Positions:
        """job -> centre of its card; empty: the automatic layout."""
        with self._lock:
            if self._session is not None:
                return dict(self._session)
            st = file_stamp(self.path)
            if st != self._stamp:
                self._stamp = st
                self._file = _parse(read_json(self.path))
            return dict(self._file)

    def save(self, positions: Mapping[str, tuple[float, float]] | None, jobs: Iterable[str] = ()) -> None:
        """Save the places of the cards (None or empty: back to the automatic layout). ``jobs``: the jobs of the
        pipeline; the places kept for other jobs (deleted ones) stay, unless the arrangement is dropped."""
        jobs = set(jobs)
        new = {j: (round(x, 1), round(y, 1)) for j, (x, y) in (positions or {}).items()}

        def merged(old: Positions) -> Positions:
            return {**{j: p for j, p in old.items() if j not in jobs}, **new} if new else {}

        with self._lock:
            if not self.persist:
                old = self._session if self._session is not None else _parse(read_json(self.path))
                self._session = merged(old)
                self._saves += 1
                return
            data = update_json(self.path, lambda d: {"positions": {j: list(p) for j, p in merged(_parse(d)).items()}})
            self._file, self._stamp = _parse(data), file_stamp(self.path)
            self._saves += 1
