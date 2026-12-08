# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Painting a job card's thumbnail (results/thumbnails.py) in the job tree: its panels side by side, as many as
fit the card's width, each scaled to the thumbnail's height. Images become QImages once, when the thumbnail comes;
plots are drawn from their points at every paint (a few dozen lines)."""

from __future__ import annotations

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPalette, QPen, QPolygonF

from cryo_savanna.results.thumbnails import Panel, Thumbnail

GAP = 3.0  # between panels
MIN_SHOWN = 3  # panels always shown whole (smaller if need be); more when the card is wide enough
MARK_COLOR = QColor(0, 200, 255)
LINE_COLOR = QColor(255, 210, 0)
PLOT_COLOR = QColor(40, 120, 220)


def to_images(thumb: Thumbnail | None) -> list[QImage | None]:
    """A QImage per image panel (None for a plot), owning its pixels."""
    if thumb is None:
        return []
    out: list[QImage | None] = []
    for p in thumb.panels:
        if p.image is None:
            out.append(None)
            continue
        a = np.ascontiguousarray(p.image)
        h, w = a.shape[:2]
        if a.ndim == 2:
            img = QImage(a.data, w, h, w, QImage.Format_Grayscale8)
        else:
            img = QImage(a.data, w, h, 3 * w, QImage.Format_RGB888)
        out.append(img.copy())  # its own pixels: the array may go
    return out


def layout(thumb: Thumbnail, rect: QRectF) -> list[tuple[int, QRectF]]:
    """(panel index, where it goes) of the panels that fit, left to right: smaller than the area's height when
    that is what it takes for the first MIN_SHOWN (a map's three slices) to fit its width."""
    x = rect.left()
    first = thumb.panels[:MIN_SHOWN]
    need = sum(p.aspect for p in first)
    h = min(rect.height(), (rect.width() - GAP * (len(first) - 1)) / need) if need else rect.height()
    top = rect.top() + (rect.height() - h) / 2
    out: list[tuple[int, QRectF]] = []
    for i, p in enumerate(thumb.panels):
        w = h * p.aspect
        if x + w > rect.right() + 0.5:
            if not out:  # a single wide panel: shrunk to the width
                out.append((i, QRectF(x, top, rect.width(), h)))
            break
        out.append((i, QRectF(x, top, w, h)))
        x += w + GAP
    return out


def paint(p: QPainter, rect: QRectF, thumb: Thumbnail, images: list[QImage | None], pal: QPalette,
          font: QFont) -> None:
    p.save()
    p.setRenderHint(QPainter.SmoothPixmapTransform, True)
    for i, r in layout(thumb, rect):
        panel = thumb.panels[i]
        img = images[i] if i < len(images) else None
        if img is not None:
            _image(p, r, panel, img, pal)
        else:
            _plot(p, r, panel, pal, font)
    p.restore()


def _image(p: QPainter, r: QRectF, panel: Panel, img: QImage, pal: QPalette) -> None:
    p.drawImage(r, img)
    sx, sy = r.width() / max(1, img.width()), r.height() / max(1, img.height())
    if panel.marks is not None and len(panel.marks):
        pen = QPen(MARK_COLOR, 1)
        pen.setCosmetic(True)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.save()
        p.setClipRect(r)
        for x, y, rad in panel.marks:
            p.drawEllipse(QPointF(r.left() + x * sx, r.top() + y * sy), max(1.0, rad * sx), max(1.0, rad * sy))
        p.restore()
    if panel.lines:
        pen = QPen(LINE_COLOR, 1)
        pen.setCosmetic(True)
        p.setPen(pen)
        p.save()
        p.setClipRect(r)
        for line in panel.lines:
            p.drawPolyline(QPolygonF([QPointF(r.left() + x * sx, r.top() + y * sy) for x, y in line]))
        p.restore()
    if panel.dim:
        c = QColor(pal.color(QPalette.Base))
        c.setAlpha(170)
        p.fillRect(r, c)


def _plot(p: QPainter, r: QRectF, panel: Panel, pal: QPalette, font: QFont) -> None:
    frame = QPen(pal.color(QPalette.Mid), 1)
    frame.setCosmetic(True)
    p.setPen(frame)
    p.setBrush(pal.color(QPalette.AlternateBase))
    p.drawRect(r)
    pts = [c for c in panel.curves if len(c)]
    if not pts:
        return
    allxy = np.concatenate(pts)
    x0, x1 = float(allxy[:, 0].min()), float(allxy[:, 0].max())
    y0, y1 = float(min(allxy[:, 1].min(), 0.0 if panel.style == "bars" else allxy[:, 1].min())), \
        float(allxy[:, 1].max())
    if panel.hline is not None:
        y0, y1 = min(y0, panel.hline), max(y1, panel.hline)
    inner = r.adjusted(2, 2, -2, -2)

    def at(x: float, y: float) -> QPointF:
        fx = (x - x0) / ((x1 - x0) or 1.0)
        fy = (y - y0) / ((y1 - y0) or 1.0)
        return QPointF(inner.left() + fx * inner.width(), inner.bottom() - fy * inner.height())

    if panel.hline is not None:
        dashed = QPen(pal.color(QPalette.PlaceholderText), 1, Qt.DashLine)
        dashed.setCosmetic(True)
        p.setPen(dashed)
        p.drawLine(at(x0, panel.hline), at(x1, panel.hline))
    pen = QPen(PLOT_COLOR, 1.2)
    pen.setCosmetic(True)
    p.setPen(pen)
    p.setBrush(PLOT_COLOR)
    for k, c in enumerate(pts):
        if panel.style == "bars":
            for j in range(len(c) - 1):
                p.drawRect(QRectF(at(c[j, 0], c[j, 1]), at(c[j + 1, 0], y0)).normalized())
        elif panel.style == "dots" and k == 0:
            for x, y in c:
                p.drawEllipse(at(x, y), 1.0, 1.0)
        else:
            if panel.style == "dots":  # the fit over the points
                fit = QPen(LINE_COLOR.darker(130), 1.5)
                fit.setCosmetic(True)
                p.setPen(fit)
            p.drawPolyline(QPolygonF([at(x, y) for x, y in c]))
    if panel.text:
        small = QFont(font)
        small.setPointSizeF(max(6.0, font.pointSizeF() * 0.85))
        p.setFont(small)
        p.setPen(pal.color(QPalette.Text))
        fm = QFontMetrics(small)
        p.drawText(r.adjusted(3, 1, -3, -1), Qt.AlignRight | Qt.AlignTop,
                   fm.elidedText(panel.text, Qt.ElideRight, int(r.width() - 6)))
