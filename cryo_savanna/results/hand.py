# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""What a defocus handedness job (hand_runner.py) measured, from its defocus_handedness.star (no Qt): the tilt
series with their estimates, and each one's patches (depth, defocus change, used or not). The job rewrites the
file while CTFFIND runs, so this reads a job still running too."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cryo_savanna import hand_runner as H
from cryo_savanna.project.star import read_star
from cryo_savanna.results.tables import Table


@dataclass
class Patches:
    """One tilt series' patches, as arrays (depth and defocus change in Å)."""
    tilt: np.ndarray  # tilt index, from 1
    nominal: np.ndarray  # nominal tilt angle (°)
    depth: np.ndarray
    change: np.ndarray  # defocus minus the tilt's fitted offset
    used: np.ndarray  # bool: in the fit

    @classmethod
    def from_table(cls, t: Table) -> "Patches":
        def col(label: str) -> np.ndarray:
            v = t.numbers(label) if t.has(label) else None
            return v if v is not None else np.zeros(len(t))
        return cls(col(H.COL_TILT), col("rlnTomoNominalStageTiltAngle"), col(H.COL_DEPTH), col(H.COL_CHANGE),
                   col(H.COL_USED) > 0.5)

    def tilt_slopes(self) -> tuple[np.ndarray, np.ndarray]:
        """(nominal tilt angle, slope of the defocus change with depth) of each tilt with at least 3 patches
        used and a spread of depths."""
        angles, slopes = [], []
        for k in np.unique(self.tilt[self.used]):
            sel = self.used & (self.tilt == k)
            if sel.sum() < 3:
                continue
            d, c = self.depth[sel], self.change[sel]
            var = float(((d - d.mean()) ** 2).sum())
            if var <= 0:
                continue
            angles.append(float(self.nominal[sel][0]))
            slopes.append(float(((d - d.mean()) * (c - c.mean())).sum()) / var)
        return np.array(angles), np.array(slopes)


@dataclass
class HandSummary:
    path: str
    general: dict[str, str]
    table: Table  # data_global: a row per tilt series measured
    patches: dict[str, Patches] = field(default_factory=dict)

    @property
    def final(self) -> bool:
        return self.general.get(H.COL_FINAL, "1") == "1"

    @property
    def common(self) -> int:
        try:
            return int(float(self.general.get(H.COL_COMMON, "0")))
        except ValueError:
            return 0

    @property
    def names(self) -> list[str]:
        return list(self.table.column(H.TOMO_NAME)) if self.table.has(H.TOMO_NAME) else []

    def value(self, i: int, label: str) -> str:
        return self.table.column(label)[i] if self.table.has(label) else ""

    def number(self, i: int, label: str) -> float:
        v = self.table.numbers(label) if self.table.has(label) else None
        return float(v[i]) if v is not None and np.isfinite(v[i]) else 0.0


def read_hand(project_dir: Path, rel: str) -> HandSummary:
    blocks = read_star(Path(project_dir) / rel)
    g, b = blocks.get("general"), blocks.get("global")
    if b is None or not b.has(H.TOMO_NAME):
        raise ValueError(f"{rel}: not a defocus handedness summary")
    general = {c: str(v) for c, v in zip(g.columns, g.rows[0])} if g is not None and g.rows else {}
    table = Table.from_block(b, rel)
    patches = {}
    for name in table.column(H.TOMO_NAME):
        pb = blocks.get(name)
        if pb is not None and pb.rows:
            patches[name] = Patches.from_table(Table.from_block(pb, rel))
    return HandSummary(rel, general, table, patches)
