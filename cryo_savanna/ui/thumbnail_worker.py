# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""The thumbnails of the job tree's cards (results/thumbnails.py), made in a thread of their own: reading images
can take a while on a cluster's file system, and must hold up neither the window nor the cards' summaries.

A job's thumbnail is made again when its status or its last activity (JobInfo.modified) changes; a running job's
at most every RUNNING_EVERY_S. Those of finished jobs are kept on disk, in the project's thumbnail cache folder
(images/cache.py, which counts them and drops the oldest with its images), so a project opened again shows them
without reading its files.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

from qtpy.QtCore import QObject, Signal, Slot

from cryo_savanna.images.cache import ThumbCache
from cryo_savanna.images.mrc import ImageError
from cryo_savanna.project.jobstar import JobStar
from cryo_savanna.project.snapshot import JobInfo, ProjectSnapshot
from cryo_savanna.project.star import StarError
from cryo_savanna.results import thumbnails as T
from cryo_savanna.results.registry import context_for
from cryo_savanna.stamps import stamp

RUNNING_EVERY_S = 20.0  # a running job's thumbnail is made again at most this often
RETRY_S = 60.0  # one whose files could not be read: tried again after this (or when the job changes)


def card_outputs(info: JobInfo, snap: ProjectSnapshot) -> list[tuple[str, str]]:
    nodes = snap.pipeline.nodes
    return [(n, nodes[n].type_label if n in nodes else "") for n in info.process.outputs]


def has_room(info: JobInfo, snap: ProjectSnapshot) -> bool:
    """Whether a job's card has room for a thumbnail: of a kind that has one, and running or finished well
    (scheduled, failed and aborted jobs seldom have anything to show: their cards stay as they were)."""
    return info.status in ("Running", "Succeeded") and \
        T.has_thumbnail(info.process.type_label, info.program, card_outputs(info, snap), info.status)


class ThumbnailWorker(QObject):
    ready = Signal(object, object)  # project directory, dict job name -> Thumbnail (None: nothing to show)

    def __init__(self, project_dir: Path, cache: ThumbCache | None):
        super().__init__()
        self.project_dir = Path(project_dir)
        self.maker = T.Maker(project_dir, cache)
        self.disk = cache.dir if cache is not None and cache.disk else None
        self.generation = 0  # set from the GUI thread; a pass stops when a newer snapshot is queued
        self._made: dict[str, tuple] = {}  # job -> the key its thumbnail was made for
        self._when: dict[str, float] = {}  # job -> time.monotonic() it was last made (or failed)
        self._failed: set[str] = set()
        self._options: dict[str, tuple[tuple | None, dict[str, str]]] = {}  # job -> (job.star stamp, options)

    @Slot(object, int)
    def update(self, snap: ProjectSnapshot, generation: int) -> None:
        batch: dict[str, T.Thumbnail | None] = {}
        last = time.monotonic()
        # running jobs first, then newest first: what the user most likely looks at
        order = sorted(snap.jobs.values(), key=lambda i: (i.status != "Running", -(i.process.job_number or 0)))
        for info in order:
            if generation != self.generation:
                break
            name = info.name
            if not has_room(info, snap):
                if self._made.pop(name, None) is not None:
                    batch[name] = None
                continue
            key = (info.status, info.modified)
            now = time.monotonic()
            running = info.status == "Running"
            if self._made.get(name) == key and name not in self._failed:
                continue
            if (running or name in self._failed) and now - self._when.get(name, -1e9) < \
                    (RUNNING_EVERY_S if running else RETRY_S) and name in self._made:
                continue
            batch[name] = self._thumbnail(info, snap, key)
            if time.monotonic() - last > 0.25:
                self.ready.emit(self.project_dir, batch)
                batch, last = {}, time.monotonic()
        if batch:
            self.ready.emit(self.project_dir, batch)

    def _thumbnail(self, info: JobInfo, snap: ProjectSnapshot, key: tuple) -> T.Thumbnail | None:
        name = info.name
        self._made[name] = key
        self._when[name] = time.monotonic()
        self._failed.discard(name)
        finished = info.status != "Running"
        path = self.disk / T.disk_name(name, key) if self.disk is not None and finished else None
        if path is not None and path.is_file():
            kept = T.from_npz(path)
            if kept is not None:
                return kept if kept.panels else None  # (none: saved as a thumbnail without panels)
        try:
            ctx = context_for(self.project_dir, info, snap.pipeline, self._job_options(name))
            thumb = self.maker.make(ctx, info.program)
        except (OSError, ValueError, KeyError, IndexError, StarError, ImageError):
            self._failed.add(name)  # half-written files: tried again (RETRY_S) or when the job changes
            return None
        except Exception:  # noqa: BLE001 - a bug here must not stop the thumbnails of every other job
            print(f"cryo-savanna: cannot make the thumbnail of {name}:", file=sys.stderr)
            traceback.print_exc()
            return None
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                T.to_npz(thumb or T.Thumbnail([]), path)
            except OSError:
                pass
        return thumb

    def _job_options(self, name: str) -> dict[str, str]:
        path = self.project_dir / name / "job.star"
        st = stamp(path)
        hit = self._options.get(name)
        if hit is not None and hit[0] == st:
            return hit[1]
        try:
            options = JobStar.read(path).options
        except (OSError, ValueError, KeyError):
            options = {}
        self._options[name] = (st, options)
        return options
