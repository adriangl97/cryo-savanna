# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""A job dragged from the list or the tree onto an input field of the job editor (JobEditor takes the drop): the
drag carries the job's name only, under a type of its own, so no other field or program takes it as text."""

from __future__ import annotations

from qtpy.QtCore import QMimeData, QPoint, Qt
from qtpy.QtGui import QDrag, QPainter, QPixmap
from qtpy.QtWidgets import QWidget

JOB_MIME = "application/x-cryo-savanna-job"


def job_mime(job: str) -> QMimeData:
    mime = QMimeData()
    mime.setData(JOB_MIME, job.encode())
    return mime


def dragged_job(mime: QMimeData | None) -> str | None:
    """The job a drag carries, or None."""
    if mime is None or not mime.hasFormat(JOB_MIME):
        return None
    return bytes(mime.data(JOB_MIME)).decode() or None


def _pixmap(source: QWidget, label: str) -> QPixmap:
    """The job's label in a small rounded box, under the cursor while it is dragged."""
    fm = source.fontMetrics()
    w, h = fm.horizontalAdvance(label) + 16, fm.height() + 8
    ratio = source.devicePixelRatioF()
    pm = QPixmap(int(w * ratio), int(h * ratio))
    pm.setDevicePixelRatio(ratio)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    pal = source.palette()
    p.setPen(pal.highlight().color())
    p.setBrush(pal.base())
    p.drawRoundedRect(0, 0, w - 1, h - 1, 5, 5)
    p.setPen(pal.text().color())
    p.setFont(source.font())
    p.drawText(0, 0, w, h, Qt.AlignCenter, label)
    p.end()
    return pm


def start_job_drag(source: QWidget, job: str, label: str) -> None:
    """Drag ``job`` from ``source``; returns when it is dropped or given up."""
    drag = QDrag(source)
    drag.setMimeData(job_mime(job))
    drag.setPixmap(_pixmap(source, label))
    drag.setHotSpot(QPoint(-12, -4))  # next to the cursor, not under it: the field it is over stays readable
    drag.exec(Qt.CopyAction)
