# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""The defocus handedness job's view (hand_runner.py): its tilt series in a table and, for the one selected,
the patch defocus against depth with the fitted slope and RELION's two hands, and the slope of each tilt; with
the slopes of all tilt series side by side. Read from defocus_handedness.star, which the job rewrites while
CTFFIND runs: the view follows it."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyqtgraph as pg

from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QColor, QFont, QFontMetricsF
from qtpy.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cryo_savanna import hand_runner as H
from cryo_savanna.results.hand import HandSummary, read_hand
from cryo_savanna.stamps import stamp as _stamp
from cryo_savanna.viewers.tasks import TaskError, Tasks

PLUS, MINUS, GREY = (0, 114, 178), (213, 94, 0), (150, 150, 150)  # hand +1, hand -1, unclear (Okabe-Ito)
FIT = (0, 0, 0)
# the patches' tilt angle: green for negative, yellow for positive (not the hands' blue and orange), paler
# towards zero tilt
TILT_NEG, TILT_ZERO, TILT_POS = (0, 158, 115), (215, 215, 215), (240, 228, 66)
TILT_COLORS = pg.ColorMap([0.0, 0.5, 1.0], [TILT_NEG, TILT_ZERO, TILT_POS])


def hand_color(estimate: int) -> tuple[int, int, int]:
    return PLUS if estimate > 0 else MINUS if estimate < 0 else GREY


def _num(v: float, digits: int) -> str:
    """v with ``digits`` decimals, without the sign of a value that rounds to zero ("-0.00")."""
    text = f"{v:.{digits}f}"
    return text.lstrip("-") if float(text) == 0 else text


def _item(text: str, number: float | None = None) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    if number is not None:
        it.setData(Qt.UserRole, number)
        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return it


class VerticalNamesAxis(pg.AxisItem):
    """A bottom axis with a name at each of some values, written vertically (reading upwards, ending at the
    axis), so that long names side by side do not overlap; when they are closer than a line of text, only
    every k-th one is written. A name longer than MAX_WIDTH pixels loses its middle ("grid3_…_ts_007")."""

    MAX_WIDTH = 160

    def __init__(self):
        super().__init__("bottom")
        self.names: list[tuple[float, str]] = []
        self.setStyle(showValues=False)  # the names are drawn here, not by pyqtgraph

    def set_names(self, names: list[tuple[float, str]]) -> None:
        metrics = QFontMetricsF(self._font())
        self.names = [(v, metrics.elidedText(t, Qt.ElideMiddle, self.MAX_WIDTH)) for v, t in names]
        self.setTicks([self.names])
        longest = max((metrics.horizontalAdvance(t) for _, t in self.names), default=0.0)
        label = self.label.boundingRect().height() * 0.8 if self.label.isVisible() else 0.0
        self.setHeight(int(math.ceil(self._offset() + longest + label + 4)))
        self.picture = None
        self.update()

    def _font(self) -> QFont:
        return self.style["tickFont"] or QFont()

    def _offset(self) -> float:
        return max(0, self.style["tickLength"]) + self.style["tickTextOffset"][1]

    def positions(self) -> list[tuple[float, str]]:
        """(x in this item, name) of the names to write: those in view, every k-th when they are crowded."""
        vb = self.linkedView()
        if vb is None or not self.names:
            return []
        def x_of(v: float) -> float:
            return self.mapFromScene(vb.mapViewToScene(QPointF(v, 0.0))).x()
        lo, hi = self.range
        shown = [(x_of(v), t) for v, t in self.names if lo <= v <= hi]
        if len(shown) < 2:
            return shown
        gap = abs(shown[1][0] - shown[0][0])
        step = max(1, int(math.ceil(QFontMetricsF(self._font()).height() / gap))) if gap > 0 else len(shown)
        return shown[::step]

    def drawPicture(self, p, axisSpec, tickSpecs, textSpecs):
        super().drawPicture(p, axisSpec, tickSpecs, [])
        font = self._font()
        p.setFont(font)
        p.setPen(self.textPen())
        height = QFontMetricsF(font).height()
        top = self.mapRectFromParent(self.geometry()).top() + self._offset()
        for x, text in self.positions():
            p.save()
            p.translate(x, top)
            p.rotate(-90)
            p.drawText(QRectF(-self.height(), -height / 2, self.height(), height),
                       int(Qt.AlignRight | Qt.AlignVCenter), text)
            p.restore()


class HandView(QWidget):
    COLUMNS = ["Tilt series", "Status", "Estimate", "Written", "Slope × expected", "t", "Patches used",
               "Fitted", "Tilts agreeing"]

    def __init__(self, project_dir: Path, job: str, parent=None):
        super().__init__(parent)
        self.project_dir, self.job = Path(project_dir), job
        self.rel = job + H.SUMMARY
        self.tasks = Tasks(self)
        self.summary: HandSummary | None = None
        self._stamp: object = None
        self.current: str | None = None

        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._on_row)

        self.plots = pg.GraphicsLayoutWidget()
        self.depth_plot = self.plots.addPlot(row=0, col=0, colspan=2)
        self.tilt_plot = self.plots.addPlot(row=1, col=0)
        self.names_axis = VerticalNamesAxis()
        self.all_plot = self.plots.addPlot(row=1, col=1, axisItems={"bottom": self.names_axis})
        self.plots.ci.layout.setRowStretchFactor(0, 3)
        self.plots.ci.layout.setRowStretchFactor(1, 2)
        for p in (self.depth_plot, self.tilt_plot, self.all_plot):
            p.showGrid(x=True, y=True, alpha=0.2)
            for axis in ("bottom", "left"):
                p.getAxis(axis).enableAutoSIPrefix(False)
        self.depth_plot.setLabel("bottom", "Depth (Å)")
        self.depth_plot.setLabel("left", "Defocus − the tilt's offset (Å)")
        self.tilt_plot.setLabel("bottom", "Nominal tilt (°)")
        self.tilt_plot.setLabel("left", "Slope × expected")
        self.all_plot.setLabel("bottom", "Tilt series")
        self.all_plot.setLabel("left", "Slope × expected")
        self.legend = self.depth_plot.addLegend(offset=(10, 10), brush=pg.mkBrush(255, 255, 255, 210),
                                                pen=pg.mkPen(GREY))
        self.all_points: pg.ScatterPlotItem | None = None

        self.info = QLabel("Reading…")
        self.info.setWordWrap(True)
        self.note = QLabel()
        self.note.setWordWrap(True)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.info)
        ll.addWidget(self.table, 1)
        ll.addWidget(self.note)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(self.plots)
        split.setSizes([480, 700])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split, 1)
        self.load()

    # -- reading
    def refresh(self) -> None:
        if _stamp(self.project_dir / self.rel) != self._stamp:
            self.load()

    def load(self) -> None:
        self._stamp = _stamp(self.project_dir / self.rel)
        if self._stamp is None:
            self.info.setText(f"Waiting for the job to write {H.SUMMARY} (its tilt series, as CTFFIND fits "
                              "their patches)…")
            return
        project, rel = self.project_dir, self.rel
        self.tasks.run(lambda: read_hand(project, rel), self._on_loaded, channel="load")

    def _on_loaded(self, s) -> None:
        if isinstance(s, TaskError):
            self.info.setText(f"⚠ {s}")
            return
        self.summary = s
        self._fill_table()
        names = s.names
        if self.current not in names and names:
            self.current = names[0]
        self._draw_all()
        if self.current in names:
            self.table.blockSignals(True)
            self.table.selectRow(names.index(self.current))
            self.table.blockSignals(False)
        self._draw_series()

    # -- the table
    def _fill_table(self) -> None:
        s = self.summary
        assert s is not None
        names = s.names
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(names))
        for i, n in enumerate(names):
            est = int(s.number(i, H.COL_ESTIMATE))
            fitted, total = int(s.number(i, H.COL_FITTED)), int(s.number(i, H.COL_TOTAL))
            cells = [
                _item(n),
                _item(s.value(i, H.COL_STATUS)),
                _item(f"{est:+d}" if est else "—", est),
                _item(s.value(i, H.COL_WRITTEN)),
                _item(_num(s.number(i, H.COL_RATIO), 2), s.number(i, H.COL_RATIO)),
                _item(_num(s.number(i, H.COL_T), 1), s.number(i, H.COL_T)),
                _item(str(int(s.number(i, H.COL_PATCHES))), s.number(i, H.COL_PATCHES)),
                _item(f"{fitted} of {total}" if total else "—", fitted),
                _item(f"{int(s.number(i, H.COL_AGREE))} of {int(s.number(i, H.COL_TILTS))}",
                      s.number(i, H.COL_AGREE)),
            ]
            cells[2].setForeground(QColor(*hand_color(est)))
            note = s.value(i, H.COL_NOTE)
            for c, it in enumerate(cells):
                if note and note != "-":
                    it.setToolTip(note)
                self.table.setItem(i, c, it)
        measured = [i for i in range(len(names)) if s.value(i, H.COL_STATUS) != H.WAITING]
        plus = sum(1 for i in range(len(names)) if s.number(i, H.COL_ESTIMATE) > 0)
        minus = sum(1 for i in range(len(names)) if s.number(i, H.COL_ESTIMATE) < 0)
        fitted = sum(int(s.number(i, H.COL_FITTED)) for i in range(len(names)))
        total = sum(int(s.number(i, H.COL_TOTAL)) for i in range(len(names)))
        state = "Done" if s.final else f"Running: {fitted} of {total} patches fitted, {len(measured)} of " \
                                       f"{len(names)} tilt series started"
        hands = f"{plus} tilt series +1, {minus} −1, {len(names) - plus - minus} without a clear estimate"
        common = s.common
        if common:
            chosen = f"rlnTomoHand {common:+d} for all{'' if s.final else ' so far'}"
        else:
            chosen = "no majority" + ("" if s.final else " so far") + ": rlnTomoHand left as in the input"
        self.info.setText(f"{state}. {hands}: {chosen}.")

    def _on_row(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows or self.summary is None:
            return
        self.current = self.summary.names[rows[0].row()]
        self._draw_series()
        self._draw_all()

    # -- the plots
    def _draw_series(self) -> None:
        s = self.summary
        p, tp = self.depth_plot, self.tilt_plot
        p.clear()
        tp.clear()
        self.legend.clear()
        if s is None or self.current not in s.names:
            return
        i = s.names.index(self.current)
        name = self.current
        est = int(s.number(i, H.COL_ESTIMATE))
        ratio, slope = s.number(i, H.COL_RATIO), s.number(i, H.SLOPE_COL) or 1.0
        note = s.value(i, H.COL_NOTE)
        self.note.setText(f"{name}: {note}" if note and note != "-" else "")
        pts = s.patches.get(name)
        p.setTitle(f"{name}: defocus with depth" + ("" if s.final else " (so far)"))
        tp.setTitle("Slope of each tilt")
        if pts is None or not pts.used.any():
            p.setTitle(f"{name}: no patch fitted well enough yet" if not s.final else f"{name}: no patch fitted")
            return
        used = pts.used
        if (~used).any():
            p.addItem(pg.ScatterPlotItem(x=pts.depth[~used], y=pts.change[~used], size=5, symbol="x",
                                         pen=pg.mkPen(*GREY), brush=None, name="Left out"))
        span = max(1.0, float(np.abs(pts.nominal).max()))
        brushes = [pg.mkBrush(TILT_COLORS.map(0.5 + 0.5 * a / span, mode="qcolor")) for a in pts.nominal[used]]
        patches = pg.ScatterPlotItem(x=pts.depth[used], y=pts.change[used], size=7,
                                     pen=pg.mkPen(110, 110, 110, 160), brush=pg.mkBrush(*TILT_ZERO),
                                     name="Patches (colour: tilt angle, green − / yellow +)")
        patches.setBrush(brushes)  # each patch's; the legend keeps the neutral one
        p.addItem(patches)
        d = pts.depth[used]
        x = np.array([d.min(), d.max()]) if len(d) else np.array([-1.0, 1.0])
        p.plot(x, x * slope, pen=pg.mkPen(PLUS, width=2, style=Qt.DashLine), name="rlnTomoHand +1")
        p.plot(x, -x * slope, pen=pg.mkPen(MINUS, width=2, style=Qt.DashLine), name="rlnTomoHand −1")
        p.plot(x, x * ratio * slope, pen=pg.mkPen(FIT, width=2),
               name=f"Fit: slope {_num(ratio, 2)} × expected, t {_num(s.number(i, H.COL_T), 1)}"
                    + (f" → {est:+d}" if est else " (unclear)"))
        angles, slopes = pts.tilt_slopes()
        for y, color in ((1.0, PLUS), (-1.0, MINUS)):
            tp.addItem(pg.InfiniteLine(y, angle=0, pen=pg.mkPen(color, style=Qt.DashLine)))
        tp.addItem(pg.InfiniteLine(0.0, angle=0, pen=pg.mkPen(GREY, style=Qt.DotLine)))
        if len(angles):
            r = slopes / slope
            brushes = [pg.mkBrush(*hand_color(1 if v > 0 else -1)) for v in r]
            tp.addItem(pg.ScatterPlotItem(x=angles, y=r, size=7, pen=None, brush=brushes))
            lim = max(2.5, float(np.nanpercentile(np.abs(r), 95)) * 1.1) if len(r) else 2.5
            tp.setYRange(-lim, lim, padding=0)

    def _draw_all(self) -> None:
        s = self.summary
        ap = self.all_plot
        ap.clear()
        if s is None:
            return
        names = s.names
        n = len(names)
        x = np.arange(1, n + 1, dtype=float)
        ratio = np.array([s.number(i, H.COL_RATIO) for i in range(n)])
        t = np.array([s.number(i, H.COL_T) for i in range(n)])
        est = [int(s.number(i, H.COL_ESTIMATE)) for i in range(n)]
        started = np.array([s.value(i, H.COL_STATUS) not in (H.WAITING, H.FITTING) for i in range(n)])
        ap.setTitle("All tilt series" + ("" if s.final else " (so far)"))
        for y, color in ((1.0, PLUS), (-1.0, MINUS)):
            ap.addItem(pg.InfiniteLine(y, angle=0, pen=pg.mkPen(color, style=Qt.DashLine)))
        ap.addItem(pg.InfiniteLine(0.0, angle=0, pen=pg.mkPen(GREY, style=Qt.DotLine)))
        self.names_axis.set_names([(i + 1.0, names[i]) for i in range(n)])
        ap.setXRange(0.5, n + 0.5, padding=0)
        if not started.any():
            return
        err = np.where(np.abs(t) > 0, np.abs(ratio / np.where(t == 0, 1, t)), 0.0)
        ap.addItem(pg.ErrorBarItem(x=x[started], y=ratio[started], height=2 * err[started], beam=0.2,
                                   pen=pg.mkPen(GREY)))
        sel = [i for i in range(n) if started[i]]
        brushes = [pg.mkBrush(*hand_color(est[i])) for i in sel]
        pens = [pg.mkPen(FIT, width=2) if names[i] == self.current else None for i in sel]
        self.all_points = pg.ScatterPlotItem(x=x[sel], y=ratio[sel], data=sel, size=9, brush=brushes, pen=pens,
                                             hoverable=True, tip=lambda x, y, data: names[data])
        self.all_points.sigClicked.connect(self._clicked)
        ap.addItem(self.all_points)
        lim = max(2.5, float(np.abs(ratio[started]).max()) * 1.15)
        ap.setYRange(-lim, lim, padding=0)
        ap.setXRange(0.5, n + 0.5, padding=0)

    def _clicked(self, item, points, *args) -> None:
        if len(points) and self.summary is not None:
            self.table.selectRow(int(points[0].data()))
