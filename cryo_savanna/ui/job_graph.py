# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Job graph view: every job and every input/output link (layout in graph_layout.py).

Main-data-path links are solid. Other links (references, masks, ...) are dashed and drawn for
the selected job only, unless all links are switched on. Painting is plain QPainter on a raster
viewport, and zoomed out the cards show only their type and job number, in larger text (plain
status-coloured blocks when even that is too small), so it stays usable over X11 forwarding. Dragging scrolls the cards on the X server and sends only the strip that comes
into view: the view has no scroll bars and nothing over the cards, which would otherwise be painted
again (and sent again) at every step of a drag. Its controls (GraphControls) are in the main window's
filter row. Zooming repaints, and sends, the whole view: the wheel's steps are gathered into frames
spaced by how long a frame takes.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable

from qtpy.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, Qt, QTimer, Signal
from qtpy.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPalette,
    QPen,
    QPolygonF,
    QRegion,
)
from qtpy.QtWidgets import (
    QAction,
    QApplication,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QStyleOptionGraphicsItem,
)

from cryo_savanna.project.snapshot import JobInfo, ProjectSnapshot
from cryo_savanna.project.summary import JobSummary, progress_lines, summary_lines
from cryo_savanna.ui import style
from cryo_savanna.ui.job_drag import start_job_drag
from cryo_savanna.ui.graph_edit import GraphEditor
from cryo_savanna.ui.graph_layout import ARROW, GraphLayout, layout_graph, place_new
from cryo_savanna.ui.pacing import FramePacer


# ---------------------------------------------------------------------------- items

PAD_L, PAD_R, PAD_V = 15.0, 10.0, 6.0  # text padding inside a card (left includes the status strip)
MIN_CARD_W = 230.0
STAR_W = 16.0  # kept free right of the header for the star, so a star does not change the layout
MARGIN = 4.0  # around a card, for its frame (the selection's, the job editor input's)
COMPACT_LOD = 0.35  # zoomed out below this, a card shows only its type and job number, scaled up to fill it
MIN_TEXT = 0.45  # ... that text at least this fraction of the full card's text on screen; else a block in the
# status colour (like a minimap)
COMPACT_PAD = 3.0  # above and below the compact card's text
WHEEL_STEP = 1.15  # zoom factor of one notch of the mouse wheel
ZOOM_FRAME_S = 0.04  # at least this long between two wheel-zoom frames (longer when a frame takes longer)
THUMB_H = 70.0  # the thumbnail's height under a card's text (ui/card_thumbnail.py)
THUMB_GAP = 4.0  # between the text and the thumbnail


class CardFonts:
    """Fonts and line height of the job cards, derived from the view's font."""

    def __init__(self, base: QFont):
        self.header = QFont(base)
        self.header.setBold(True)
        self.body = QFont(base)
        self.small = QFont(base)
        self.small.setPointSizeF(max(6.0, base.pointSizeF() * 0.9))
        self.fm_header, self.fm_body, self.fm_small = (QFontMetrics(f) for f in (self.header, self.body, self.small))
        self.line = max(self.fm_header.height(), self.fm_body.height()) + 1


def card_lines(info: JobInfo, type_names: dict[str, str]) -> tuple[str, str | None, int]:
    """(header, alias or None, number of summary lines) of a job's card."""
    pr = info.process
    header = style.job_type(info, type_names)
    alias = pr.alias.rstrip("/").split("/", 1)[-1] if pr.has_alias else None
    return header, alias, summary_lines(pr.type_label)


def _live(state, job: str):
    """The slurm.QueueJob of a job in squeue (None: not there)."""
    return state.live.get(job) if state is not None else None


def card_progress_lines(info: JobInfo) -> int:
    """Lines under the job number and status of a running job's card: its iteration (or items) and its times
    (run so far, left), each on a line of its own; 0 when it does not run."""
    return progress_lines(info.process.type_label, info.program) if info.status == "Running" else 0


def card_size(info: JobInfo, type_names: dict[str, str], fonts: CardFonts, thumb: bool = False) -> tuple[float, float]:
    """Width fits the header and the full alias; height fits every line the card can show, and with ``thumb``
    the thumbnail under them."""
    header, alias, n_summary = card_lines(info, type_names)
    w = max(MIN_CARD_W, fonts.fm_header.horizontalAdvance(header) + PAD_L + PAD_R + STAR_W,
            fonts.fm_body.horizontalAdvance(alias) + PAD_L + PAD_R if alias else 0)
    lines = 2 + (alias is not None) + card_progress_lines(info) + n_summary  # header, [alias], number + status,
    # [progress], summary
    return float(w), lines * fonts.line + 2 * PAD_V + (THUMB_H + THUMB_GAP if thumb else 0.0)


class JobNodeItem(QGraphicsItem):
    """A job card: type, alias, job number and status (with progress while running), summary."""

    def __init__(self, name: str, view: "JobGraphView", size: tuple[float, float]):
        super().__init__()
        self.name = name
        self.view = view
        self.w, self.h = size
        self.info: JobInfo | None = None
        self.summary: JobSummary | None = None
        self.queue_text = ""  # place in the SLURM queue
        self.stale = None  # staleness.Stale: a finished job that is out of date
        self.held = None  # pipeliner.Held: a run still going is to run this job
        self.queue_job = None  # slurm.QueueJob: its SLURM job in squeue
        self.input_labels: list[str] = []  # the open job editor's fields that take this job's outputs
        self.thumb_room = False  # sized for a thumbnail (card_size)
        self.thumbnail = None  # thumbnails.Thumbnail, with its images as QImages
        self._thumb_images: list = []
        self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.setAcceptHoverEvents(True)
        self.setZValue(1)
        self._hover = False

    def set_info(self, info: JobInfo) -> None:
        if info == self.info:  # every poll while a job runs: only the cards that changed are painted again
            return
        self.info = info
        self._update_tooltip()
        self.update()

    def set_thumbnail(self, thumb) -> None:
        """Its thumbnail (results/thumbnails.py; None: none), painted only when it changed."""
        if (thumb.digest if thumb is not None else None) == \
                (self.thumbnail.digest if self.thumbnail is not None else None):
            return
        from cryo_savanna.ui import card_thumbnail
        self.thumbnail = thumb
        self._thumb_images = card_thumbnail.to_images(thumb)
        if self.thumb_room:
            self.update()

    def set_summary(self, summary: JobSummary | None) -> None:
        if summary == self.summary and self.summary is not None:  # the same again: nothing to paint
            return
        self.summary = summary
        self._update_tooltip()
        self.update()

    def _update_tooltip(self) -> None:
        info = self.info
        if info is None:  # not given its job yet
            return
        pr = info.process
        tip = [pr.name, pr.type_label, style.status_text(info.status, info.pending_update)]
        if info.starred:
            tip.append("starred")
        if info.workspaces:
            tip.append("workspaces: " + ", ".join(info.workspaces))
        if self.summary is not None:
            tip += self.summary.lines()
            if self.summary.failure:
                tip.append("Likely cause: " + self.summary.failure[0].text)
        if self.queue_text:
            tip.append(getattr(self, "_queue_details", self.queue_text))
        if self.stale is not None and info.status == "Succeeded":
            tip.append("Out of date: " + self.stale.text())
        if self.held is not None and info.status == "Scheduled":
            tip.append(self.held.describe())
        if self.input_labels:
            tip.append(style.input_text(self.input_labels))
        self.setToolTip("\n".join(tip))

    def set_inputs(self, labels: list[str]) -> None:
        if labels != self.input_labels:
            self.prepareGeometryChange()  # the badge sticks out above the card
            self.input_labels = list(labels)
            self.setZValue(2 if labels else 1)  # above the links and the cards next to it
            self._update_tooltip()
            self.update()

    def _badge(self) -> tuple[QRectF, str]:
        """The badge on the card's top edge naming the editor's fields: its rectangle and its text."""
        fm = self.view.fonts.fm_small
        text = fm.elidedText("⇢ " + ", ".join(self.input_labels), Qt.ElideRight, int(self.w - 40))
        h = fm.height() + 2
        w = fm.horizontalAdvance(text) + 10
        return QRectF(self.w / 2 - 12 - w, -self.h / 2 - h / 2 - 2, w, h), text  # on the edge, clear of the text

    def job_line(self) -> str:
        info = self.info
        if info is None:
            return ""
        text = f"{self.job_number()} · {info.status}" + ("*" if info.pending_update else "")
        if style.held_text(info.status, self.held):  # a scheduled job a run still going holds
            text += " · " + style.held_text(info.status, self.held)
        q = self.queue_job
        if q is not None and q.elapsed_seconds() is not None and card_progress_lines(info):
            text += " · on " + q.nodes if q.nodes else ""  # the time it has run is on the line below
        elif self.queue_text:
            text += " · " + self.queue_text
        if self.stale is not None and info.status == "Succeeded":
            text += " · out of date"
        return text

    def progress_lines(self) -> list[str]:
        """The lines a running job's card was sized for (card_progress_lines): iteration or items, then the times;
        with one line, the times only."""
        info, s = self.info, self.summary
        n = card_progress_lines(info) if info is not None else 0
        if n == 0:
            return []
        elapsed = self.queue_job.elapsed_seconds() if self.queue_job is not None else None
        count, times = (s.progress_count(), s.progress_time(elapsed=elapsed)) if s is not None else ("", "")
        return [count, times] if n == 2 else [times]

    def set_held(self, held) -> None:
        def shown(h) -> tuple[str, str]:
            return (style.held_text("Scheduled", h), h.describe()) if h is not None else ("", "")
        changed = shown(held) != shown(self.held)
        self.held = held
        if changed:
            self._update_tooltip()
            self.update()

    def set_stale(self, stale) -> None:
        if stale != self.stale:
            self.stale = stale
            self._update_tooltip()
            self.update()

    def set_queue(self, text: str, details: str, job=None) -> None:
        """Its place in the SLURM queue: the text and details of style.queue_entry, and the slurm.QueueJob."""
        self.queue_job = job
        if text != self.queue_text:
            self.queue_text = text
            self._queue_details = details
            self._update_tooltip()
            self.update()

    def boundingRect(self) -> QRectF:
        r = QRectF(-self.w / 2 - MARGIN, -self.h / 2 - MARGIN, self.w + 2 * MARGIN, self.h + 2 * MARGIN)
        return r.united(self._badge()[0].adjusted(-1, -1, 1, 1)) if self.input_labels else r

    def paint(self, p: QPainter, option: QStyleOptionGraphicsItem, widget=None) -> None:
        pal = self.view.palette()
        lod = QStyleOptionGraphicsItem.levelOfDetailFromTransform(p.worldTransform())
        r = QRectF(-self.w / 2, -self.h / 2, self.w, self.h)
        color = style.status_color(self.info.status if self.info else "")
        selected = self.isSelected()
        if lod < COMPACT_LOD:
            self._paint_compact(p, r, lod, color, selected, pal)
            return
        if self.input_labels:  # a frame round the card, so that a selected input shows both
            p.setPen(QPen(style.INPUT_COLOR, 3))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r.adjusted(-2.5, -2.5, 2.5, 2.5), 8, 8)
        if selected:
            pen = QPen(pal.color(QPalette.Highlight), 3)
        elif self._hover:
            pen = QPen(pal.color(QPalette.Text), 1.5)
        else:
            pen = QPen(pal.color(QPalette.Mid), 1)
        p.setPen(pen)
        p.setBrush(pal.color(QPalette.Base))
        p.drawRoundedRect(r, 6, 6)
        strip = QRectF(r.left(), r.top(), 7, r.height())
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawRoundedRect(strip, 3, 3)
        if self.info and self.info.pending_update:
            p.setBrush(pal.color(QPalette.Base))
            p.drawRect(QRectF(strip.left() + 2, strip.top() + 4, 3, strip.height() - 8))
        if self.info is None:
            return

        fonts = self.view.fonts
        x, width = r.left() + PAD_L, r.width() - PAD_L - PAD_R
        y = r.top() + PAD_V
        header, alias, n_summary = card_lines(self.info, self.view.type_names)
        dim = pal.color(QPalette.PlaceholderText)

        def line(text: str, font: QFont, fm: QFontMetrics, pen, elide: bool = True, w: float = width) -> None:
            nonlocal y
            p.setFont(font)
            p.setPen(pen)
            shown = fm.elidedText(text, Qt.ElideRight, int(w)) if elide else text
            p.drawText(QRectF(x, y, w, fonts.line), Qt.AlignLeft | Qt.AlignVCenter, shown)
            y += fonts.line

        if self.info.starred:
            p.setFont(fonts.header)
            p.setPen(style.STAR_COLOR)
            p.drawText(QRectF(x, y, width, fonts.line), Qt.AlignRight | Qt.AlignVCenter, style.STAR)
        line(header, fonts.header, fonts.fm_header, pal.color(QPalette.Text), w=width - STAR_W)
        if alias is not None:
            line(alias, fonts.body, fonts.fm_body, pal.color(QPalette.Text), elide=False)  # card is sized to fit it
        line(self.job_line(), fonts.small, fonts.fm_small, color if self.info.status != "Succeeded" else dim)
        for text in self.progress_lines():
            line(text, fonts.small, fonts.fm_small, color)
        for text in (self.summary.lines() if self.summary is not None else [])[:n_summary]:
            line(text, fonts.small, fonts.fm_small, dim)
        if self.thumb_room and self.thumbnail is not None:
            from cryo_savanna.ui import card_thumbnail
            area = QRectF(x, r.bottom() - PAD_V - THUMB_H, width, THUMB_H)
            card_thumbnail.paint(p, area, self.thumbnail, self._thumb_images, pal, fonts.small)
        if self.input_labels:
            badge, text = self._badge()
            p.setPen(Qt.NoPen)
            p.setBrush(style.INPUT_COLOR)
            p.drawRoundedRect(badge, badge.height() / 2, badge.height() / 2)
            p.setFont(fonts.small)
            p.setPen(QColor("#ffffff"))
            p.drawText(badge, Qt.AlignCenter, text)

    def _compact_text(self, r: QRectF, strip_w: float) -> tuple[float, float, bool]:
        """The compact card's text: its scale filling the card (narrower for a long type), the scale its height
        allows, and whether type and job number go on one line (a short card) rather than two; (0, 0, False)
        before the card has its job."""
        info = self.info
        if info is None:
            return 0.0, 0.0, False
        fonts = self.view.fonts
        header, number = card_lines(info, self.view.type_names)[0], self.job_number()
        width = r.width() - strip_w - 8 - PAD_R - 2  # 2: slack for rounding, so a text that fits is not elided
        height = r.height() - 2 * COMPACT_PAD
        hw, nw = fonts.fm_header.horizontalAdvance(header), fonts.fm_body.horizontalAdvance(number)
        two = min(height / (2 * fonts.line), width / max(1, hw, nw))
        one = min(height / fonts.line, width / max(1, hw + fonts.fm_body.horizontalAdvance("  ") + nw))
        return (one, height / fonts.line, True) if one > two else (two, height / (2 * fonts.line), False)

    def job_number(self) -> str:
        return self.info.process.name.rstrip("/").split("/")[-1] if self.info is not None else ""

    def _paint_compact(self, p: QPainter, r: QRectF, lod: float, color: QColor, selected: bool, pal: QPalette) -> None:
        """Zoomed out: the card's frame and status strip, and its type and job number only, scaled up to fill the card
        but never larger on screen than the full card's text. A block in the status colour when that text would be
        too small to read."""
        def pen(c, px: float) -> QPen:  # in screen pixels, at any zoom
            q = QPen(c, px)
            q.setCosmetic(True)
            return q

        strip_w = min(max(7.0, 3 / lod), r.width() / 5)  # at least 3 pixels on screen
        fonts = self.view.fonts
        info = self.info
        k, k_height, one_line = self._compact_text(r, strip_w)
        readable = MIN_TEXT / lod  # the smallest scale that can still be read
        if k < readable <= k_height:  # only its width is short: elided rather than unreadable
            k = readable
        block = k < readable
        k = min(k, 1 / lod)
        if self.input_labels:  # a frame of its own, outside the selection's
            p.setPen(pen(style.INPUT_COLOR, 3))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r.adjusted(-3 / lod, -3 / lod, 3 / lod, 3 / lod), 8, 8)
        if selected:
            p.setPen(pen(pal.color(QPalette.Highlight), 3))
        elif self._hover:
            p.setPen(pen(pal.color(QPalette.Text), 1.5))
        else:
            p.setPen(pen(pal.color(QPalette.Mid), 1) if not block else Qt.NoPen)
        p.setBrush(color if block else pal.color(QPalette.Base))
        p.drawRoundedRect(r, 6, 6)
        if block or info is None:  # (no job yet: k is 0, a block)
            return
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawRoundedRect(QRectF(r.left(), r.top(), strip_w, r.height()), 3, 3)

        header, number = card_lines(info, self.view.type_names)[0], self.job_number()
        x = r.left() + strip_w + 8
        w = (r.right() - PAD_R - x) / k
        number_color = color if info.status != "Succeeded" else pal.color(QPalette.PlaceholderText)
        p.save()  # the view does not save the painter's state (DontSavePainterState)
        p.translate(x, r.center().y() - k * fonts.line * (0.5 if one_line else 1))
        p.scale(k, k)
        p.setFont(fonts.header)
        p.setPen(pal.color(QPalette.Text))
        shown = fonts.fm_header.elidedText(header, Qt.ElideRight, math.ceil(w))  # up: _compact_text left slack
        p.drawText(QRectF(0, 0, w, fonts.line), Qt.AlignLeft | Qt.AlignVCenter, shown)
        nx, ny = (fonts.fm_header.horizontalAdvance(shown) + fonts.fm_body.horizontalAdvance("  "), 0.0) if one_line \
            else (0.0, fonts.line)
        p.setFont(fonts.body)
        p.setPen(number_color)
        p.drawText(QRectF(nx, ny, max(0.0, w - nx), fonts.line), Qt.AlignLeft | Qt.AlignVCenter,
                   fonts.fm_body.elidedText(number, Qt.ElideRight, math.ceil(max(0.0, w - nx))))
        p.restore()

    def hoverEnterEvent(self, e):
        self._hover = True
        self.update()

    def hoverLeaveEvent(self, e):
        self._hover = False
        self.update()

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemSelectedHasChanged:
            for edge in self.view.edges_of(self.name):
                edge.set_highlight(bool(value))
        return super().itemChange(change, value)


class EdgeItem(QGraphicsPathItem):
    def __init__(self, parent: str, child: str, pts: list[tuple[float, float]], heights: tuple[float, float],
                 primary: bool, view: "JobGraphView"):
        """``pts``: centre of the parent, bend points, centre of the child. ``heights``: of both cards."""
        super().__init__()
        self.parent_job, self.child_job, self.primary, self.view = parent, child, primary, view
        self.setZValue(0)
        self.highlighted = False
        self._points: tuple | None = None
        # (path, arrow) while Edit is on: drawn by the view, under the cards, so that a change of it (a drag, a
        # highlight) draws again the strips along it, not its box (most of the view for a link between far cards)
        self.lifted: tuple[QPainterPath, QPolygonF] | None = None
        self.shown = True  # drawn (a secondary link: with its job selected, or All links)
        self._tip = ""  # its tooltip, put aside while lifted (where it was, not where it is drawn)
        self.set_points(pts, heights)
        self.set_highlight(False)

    def set_points(self, pts: list[tuple[float, float]], heights: tuple[float, float]) -> None:
        """Draw it again between cards that moved (Edit); not if it stays as it is (each one drawn again is sent
        over X11, and one between far cards covers much of the view)."""
        key = (tuple(pts), tuple(heights))
        if key == self._points:
            return
        self._points = key
        self.prepareGeometryChange()
        path, self.arrow = self._path(pts, heights)
        self.setPath(path)
        stroker = QPainterPathStroker()
        stroker.setWidth(8)
        self._shape = stroker.createStroke(path)

    @staticmethod
    def _path(pts: list[tuple[float, float]], heights: tuple[float, float]) -> tuple[QPainterPath, QPolygonF]:
        # From the bottom of the parent to the top of the child, through the layout's bend points (if any),
        # as one smooth curve
        (x0, y0), (x1, y1) = pts[0], pts[-1]
        start, end = QPointF(x0, y0 + heights[0] / 2), QPointF(x1, y1 - heights[1] / 2 - ARROW)
        chain = [start] + [QPointF(x, y) for x, y in pts[1:-1]] + [end]
        path = QPainterPath(start)
        for a, b in zip(chain, chain[1:]):
            dy = (b.y() - a.y()) / 2
            path.cubicTo(QPointF(a.x(), a.y() + dy), QPointF(b.x(), b.y() - dy), b)
        path.lineTo(end.x(), end.y() + 1)
        tip = QPointF(end.x(), end.y() + ARROW)
        arrow = QPolygonF([QPointF(end.x() - 4, end.y()), tip, QPointF(end.x() + 4, end.y())])
        return path, arrow

    def boundingRect(self) -> QRectF:
        return super().boundingRect().united(self.arrow.boundingRect()).adjusted(-2, -2, 2, 2)

    def shape(self) -> QPainterPath:
        return self._shape

    def set_highlight(self, on: bool) -> None:
        self.highlighted = on
        self.shown = self.primary or on or self.view.show_all_links
        pal = self.view.palette()
        c = QColor(pal.color(QPalette.Highlight) if on else pal.color(QPalette.Text))
        if not on:
            c.setAlphaF(0.55 if self.primary else 0.35)
        pen = QPen(c, 2.2 if on else 1.3)
        if not self.primary:
            pen.setStyle(Qt.DashLine)
        self._pen = pen  # not the item's own pen: setting that draws its whole box again
        self._color = c
        if self.lifted is not None:
            self.view.update_strips(*self.lifted)  # its strips only; the item takes it all on when dropped
            return
        self.setVisible(self.shown)
        self.setZValue(0.5 if on else 0)
        self.update()

    def lift(self) -> None:
        """Drawn by the view from now on (Edit): nothing changes on screen."""
        if self.lifted is None:
            self.lifted = (self.path(), self.arrow)
            self._tip = self.toolTip()
            self.setToolTip("")

    def drop(self, pts: list[tuple[float, float]], heights: tuple[float, float]) -> None:
        """An item again, between its cards where they are: its box is drawn again if it moved or changed."""
        if self.lifted is None:
            return
        self.lifted = None
        self.setToolTip(self._tip)
        self.set_points(pts, heights)  # its box drawn again only if it moved: the view drew it as it is
        self.setVisible(self.shown)
        self.setZValue(0.5 if self.highlighted else 0)

    def pen(self) -> QPen:
        return QPen(self._pen)

    def paint(self, p: QPainter, option, widget=None) -> None:
        if self.lifted is None:
            self.draw(p, self.path(), self.arrow)

    def draw(self, p: QPainter, path: QPainterPath, arrow: QPolygonF) -> None:
        p.setPen(self._pen)
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        p.setPen(Qt.NoPen)
        p.setBrush(self._color)
        p.drawPolygon(arrow)


# ---------------------------------------------------------------------------- view

class GraphControls(QObject):
    """Fit, zoom out / in, All links and Edit: actions the main window puts in its toolbar, shown with the tree
    (not over the cards: whatever is over them is painted again at every step of a drag)."""

    def __init__(self, view: JobGraphView):
        super().__init__(view)

        def act(text: str, tip: str, slot, checkable: bool = False) -> QAction:
            a = QAction(text, self)
            a.setToolTip(tip)
            a.setCheckable(checkable)
            if checkable:
                a.toggled.connect(slot)
            else:
                a.triggered.connect(lambda: slot())
            return a

        keys = QKeySequence("Ctrl+0").toString(QKeySequence.NativeText)
        self.fit = act("Fit", f"Show the whole tree ({keys})", view.fit)
        self.zoom_out = act("−", "Zoom out (or the mouse wheel)", lambda: view.zoom_centered(1 / 1.25))
        self.zoom_in = act("+", "Zoom in (or the mouse wheel)", lambda: view.zoom_centered(1.25))
        self.all_links = act("All links", "Also draw links to references, masks and other secondary inputs of "
                             "every job\n(otherwise only for the selected job)", view.set_show_all_links, True)
        self.actions = (self.fit, self.zoom_out, self.zoom_in, self.all_links, view.editor.act_edit)


class JobGraphView(QGraphicsView):
    job_selected = Signal(str)
    job_activated = Signal(str)  # a card double-clicked
    drag_started = Signal(object)  # the job dragged (to an input field of the job editor); None: dropped or given up
    context_requested = Signal(object, QPoint)  # job name (or None), global position

    def __init__(self, type_names: dict[str, str], parent=None):
        super().__init__(parent)
        self.type_names = type_names
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setRenderHint(QPainter.TextAntialiasing, True)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        # No scroll bars: both are painted in full at every step of a drag, ten times the pixels of the cards'
        # newly shown strip over X11. Drag, the wheel, Fit and selecting a job move the view.
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.SmartViewportUpdate)
        self.setOptimizationFlag(QGraphicsView.DontSavePainterState, True)
        self.nodes: dict[str, JobNodeItem] = {}
        self.edges: list[EdgeItem] = []
        self._edges_by_job: dict[str, list[EdgeItem]] = {}
        self._structure: tuple | None = None
        self._syncing = False
        self.show_all_links = False
        self.queue = None  # slurm.QueueState
        self.graph_layout: GraphLayout | None = None
        self.fonts = CardFonts(self.font())
        self.summaries: dict[str, JobSummary] = {}
        self.thumbnails_on = False  # cards with thumbnails (Preferences → Job tree thumbnails)
        self.thumbnails: dict = {}  # job -> results.thumbnails.Thumbnail
        self.stale: dict = {}  # job -> staleness.Stale
        self.held: dict = {}  # job -> pipeliner.Held
        self.inputs: dict[str, list[str]] = {}  # the open job editor's input jobs (set_inputs)
        self.scene().selectionChanged.connect(self._on_selection)
        self.snapshot: ProjectSnapshot | None = None
        self._lifted: list[EdgeItem] = []  # links drawn by the view during a drag of their cards (lift_links)
        self.sizes: dict[str, tuple[float, float]] = {}
        self._press: tuple[str, QPoint] | None = None  # a card pressed, and where: dragged from there (mouseMoveEvent)
        self.editor = GraphEditor(self)  # Edit: the cards arranged by hand (ui/graph_edit.py)
        # drags (a card, a box, the view) at most once per frame the connection has taken (ui/pacing.py); the wheel
        # has its own pacing (wheelEvent)
        FramePacer(self.viewport(), wheel=False)
        self.controls = GraphControls(self)
        self._wheel_factor = 1.0  # the wheel's zoom not drawn yet
        self._next_zoom = 0.0  # time.monotonic() from which the next wheel-zoom frame may be drawn
        self._zoom_timer = QTimer(self)
        self._zoom_timer.setSingleShot(True)
        self._zoom_timer.timeout.connect(self._wheel_frame)

    def set_snapshot(self, snap: ProjectSnapshot) -> None:
        # the running jobs too: their cards are taller (card_progress_lines), so the tree is laid out again when
        # a job starts or stops running
        # and the arrangement saved (not while editing one: it is the one shown)
        # and the cards with room for a thumbnail (taller)
        room = self._thumb_room(snap)
        key = (snap.structure_key(), tuple(n for n, j in snap.jobs.items() if j.status == "Running"),
               None if self.editor.editing else snap.arrangement_stamp, tuple(sorted(room)))
        self.snapshot = snap
        if key == self._structure:
            for name, info in snap.jobs.items():
                self.nodes[name].set_info(info)
            return
        selected = self.selected_job()
        kept = [c.name for c in self.selected_cards()]
        first = self._structure is None
        self._syncing = True
        scene = self.scene()
        self._lifted = []  # (a drag goes on, with links redrawn whole: the tree changed under it)
        scene.clear()
        self.nodes.clear()
        self.edges.clear()
        self._edges_by_job.clear()
        sizes = self.sizes = {name: card_size(info, self.type_names, self.fonts, name in room)
                              for name, info in snap.jobs.items()}
        lay = self.graph_layout = layout_graph(snap, sizes)
        arranged = self.editor.state if self.editor.editing else (snap.arrangement or None)
        pos = self.placed(arranged) if arranged else lay.pos
        self.editor.adopt(pos if arranged else None)  # new jobs placed: part of the arrangement being edited
        for (a, b), mids in lay.routes.items():
            e = EdgeItem(a, b, [pos[a], *([] if arranged else mids), pos[b]], (sizes[a][1], sizes[b][1]),
                         (a, b) in lay.primary, self)
            files = [n for n in snap.jobs[b].process.inputs
                     if n in snap.pipeline.nodes and snap.pipeline.nodes[n].producer == a]
            tips = [f"{n}  ({snap.pipeline.nodes[n].type_label})" for n in files]
            tips += [f"{m}  (one of the reference maps of {b.rstrip('/')})"
                     for m, job in snap.jobs[b].reference_maps.items() if job == a]
            e.setToolTip("\n".join(tips))
            scene.addItem(e)
            self.edges.append(e)
            self._edges_by_job.setdefault(a, []).append(e)
            self._edges_by_job.setdefault(b, []).append(e)
        for name, info in snap.jobs.items():
            item = JobNodeItem(name, self, sizes[name])
            item.set_info(info)
            item.set_summary(self.summaries.get(name))
            item.thumb_room = name in room
            item.set_thumbnail(self.thumbnails.get(name))
            item.set_queue(*style.queue_entry(self.queue, name)[:2], _live(self.queue, name))
            item.set_stale(self.stale.get(name))
            item.set_held(self.held.get(name))
            item.set_inputs(self.inputs.get(name, []))
            item.setPos(*pos[name])
            if self.editor.editing:
                item.setCursor(Qt.SizeAllCursor)
            scene.addItem(item)
            self.nodes[name] = item
        self.fit_scene(exact=True)
        if self.editor.editing:
            self.lift_links()
        self._structure = key
        self._syncing = False
        if self.editor.editing:  # every card selected before stays so
            for n in kept:
                if n in self.nodes:
                    self.nodes[n].setSelected(True)
        if selected in self.nodes:
            self.select_job(selected)
        if first:
            self.initial_view()

    def set_summaries(self, summaries: dict[str, JobSummary]) -> None:
        self.summaries.update(summaries)
        for name, s in summaries.items():
            if name in self.nodes:
                self.nodes[name].set_summary(s)

    def _thumb_room(self, snap: ProjectSnapshot) -> set[str]:
        if not self.thumbnails_on:
            return set()
        from cryo_savanna.ui.thumbnail_worker import has_room
        return {n for n, info in snap.jobs.items() if has_room(info, snap)}

    def set_thumbnails(self, thumbs: dict) -> None:
        """New thumbnails of some jobs (None: it has none)."""
        for name, t in thumbs.items():
            if t is None:
                self.thumbnails.pop(name, None)
            else:
                self.thumbnails[name] = t
            if name in self.nodes:
                self.nodes[name].set_thumbnail(t)

    def clear_thumbnails(self) -> None:
        self.thumbnails.clear()

    def set_thumbnails_on(self, on: bool) -> None:
        """Cards with or without thumbnails: laid out again (their heights change)."""
        if on == self.thumbnails_on:
            return
        self.thumbnails_on = on
        if not on:
            self.thumbnails.clear()
        if self.snapshot is not None:
            self._structure = None
            self.set_snapshot(self.snapshot)

    def set_runs(self, held: dict) -> None:
        """The jobs runs still going are to run (Pipeliner.held_jobs): a scheduled job's card says whether its run
        waits for its inputs or its GPUs, or will run it."""
        self.held = held
        for name, item in self.nodes.items():
            item.set_held(held.get(name))

    def set_stale(self, stale: dict) -> None:
        """Mark the finished jobs that are out of date (project/staleness.py) on their cards."""
        self.stale = stale
        for name, item in self.nodes.items():
            item.set_stale(stale.get(name))

    def set_queue(self, state) -> None:
        """Add each job's place in the SLURM queue to its card (a slurm.QueueState)."""
        self.queue = state
        for name, item in self.nodes.items():
            item.set_queue(*style.queue_entry(state, name)[:2], _live(state, name))

    def refresh_running(self) -> None:
        """Repaint running jobs, whose cards show elapsed time."""
        for item in self.nodes.values():
            if item.info is not None and item.info.status == "Running":
                item.update()

    def clear_summaries(self) -> None:
        self.summaries.clear()

    def set_inputs(self, inputs: dict[str, list[str]]) -> None:
        """Frame the cards of the jobs the open job editor takes inputs from ({job: [field labels]}; {} clears),
        with a badge naming the fields."""
        old, self.inputs = self.inputs, dict(inputs)
        for name in old.keys() | self.inputs.keys():
            if name in self.nodes:
                self.nodes[name].set_inputs(self.inputs.get(name, []))

    def set_show_all_links(self, on: bool) -> None:
        self.show_all_links = on
        for e in self.edges:
            e.setVisible(e.primary or on or e.highlighted)

    def changeEvent(self, e) -> None:
        super().changeEvent(e)
        if e.type() == QEvent.PaletteChange:  # Preferences → Theme: the cards are painted from the palette,
            for edge in self.edges:  # the links keep a colour
                edge.set_highlight(edge.highlighted)

    def set_dimmed(self, visible: set[str] | None, outside: set[str] | frozenset[str] = frozenset()) -> None:
        """Fade jobs not in ``visible`` (the tree filter); None shows everything normally. ``outside``: visible jobs
        shown only as the ancestors of the jobs of a workspace, half faded."""
        def opacity(name: str) -> float:
            return 1.0 if visible is None else 0.2 if name not in visible else 0.45 if name in outside else 1.0
        for name, item in self.nodes.items():
            item.setOpacity(opacity(name))
        for e in self.edges:
            if visible is not None and not (e.parent_job in visible and e.child_job in visible):
                e.setOpacity(0.15)
            else:
                e.setOpacity(min(opacity(e.parent_job), opacity(e.child_job)))

    def center_on_jobs(self, names: Iterable[str]) -> None:
        """Centre the view on these jobs, zoomed out as far as needed (to the size fit() would take, at most) for
        them all to be seen, never zoomed in."""
        rects = [self.nodes[n].sceneBoundingRect() for n in names if n in self.nodes]
        if not rects:
            return
        r = rects[0]
        for x in rects[1:]:
            r = r.united(x)
        r = r.adjusted(-20, -20, 20, 20)
        view = self.viewport().rect()
        s = self.transform().m11()
        need = min(view.width() / r.width(), view.height() / r.height()) if r.width() and r.height() else s
        if need < s:
            self.zoom(need / s)
        self.centerOn(r.center())

    def edges_of(self, name: str) -> list[EdgeItem]:
        return self._edges_by_job.get(name, [])

    def selected_job(self) -> str | None:
        sel = self.selected_cards()
        if self.editor.editing and self.editor.current in {c.name for c in sel}:
            return self.editor.current  # several selected: the one clicked last
        return sel[0].name if sel else None

    def selected_cards(self) -> list[JobNodeItem]:
        return [i for i in self.scene().selectedItems() if isinstance(i, JobNodeItem)]

    def select_job(self, name: str) -> None:
        item = self.nodes.get(name)
        if item is None or (item.isSelected() and (self.editor.editing or len(self.scene().selectedItems()) == 1)):
            return
        if self.editor.editing:
            self.editor.current = name
        self._syncing = True
        self.scene().clearSelection()
        item.setSelected(True)
        self._syncing = False
        if not self.mapToScene(self.viewport().rect()).boundingRect().contains(item.sceneBoundingRect()):
            self.centerOn(item)

    def fit(self) -> None:
        r = self.scene().itemsBoundingRect()
        if r.isEmpty():
            return
        self.fitInView(r.adjusted(-20, -20, 20, 20), Qt.KeepAspectRatio)
        if self.transform().m11() > 1.0:  # never blow small graphs up
            self.resetTransform()
            self.centerOn(r.center())

    def initial_view(self) -> None:
        """Whole graph if it stays readable, else readable size around the selected (or first) job."""
        self.fit()
        if self.transform().m11() < 0.6:
            self.resetTransform()
            self.scale(0.75, 0.75)
            item = self.nodes.get(self.selected_job() or "") or next(iter(self.nodes.values()), None)
            if item is not None:
                self.centerOn(item)

    def zoom(self, factor: float) -> None:
        """Scale by ``factor``, kept within 0.05 to 4 times."""
        s = self.transform().m11()
        factor = min(max(s * factor, 0.05), 4.0) / s
        if abs(factor - 1.0) > 1e-6:
            self.scale(factor, factor)

    def zoom_centered(self, factor: float) -> None:
        """Zoom about the middle of the view (the buttons: not about the mouse, which is on them)."""
        anchor = self.transformationAnchor()
        self.setTransformationAnchor(QGraphicsView.AnchorViewCenter)
        self.zoom(factor)
        self.setTransformationAnchor(anchor)

    def wheelEvent(self, e):
        """Gather the wheel's steps (a fine-grained wheel or a touchpad sends many small ones); _wheel_frame draws
        them, once the events waiting are handled and the last frame's spacing is over."""
        steps = e.angleDelta().y() / 120.0
        if steps:
            self._wheel_factor *= WHEEL_STEP ** steps
            if not self._zoom_timer.isActive():
                self._zoom_timer.start(max(0, round((self._next_zoom - time.monotonic()) * 1000)))
        e.accept()

    def _wheel_frame(self) -> None:
        """Zoom by the steps gathered and draw at once, to time it: over X11 the time includes handing the frame
        to the connection, so frames are spaced by at least as long as one takes and do not pile up."""
        factor, self._wheel_factor = self._wheel_factor, 1.0
        start = time.monotonic()
        self.zoom(factor)
        self.viewport().repaint()
        took = time.monotonic() - start
        self._next_zoom = start + max(ZOOM_FRAME_S, 2 * took)

    def contextMenuEvent(self, e) -> None:
        item = self.card_at(e.pos())
        self.context_requested.emit(item.name if item is not None else None, e.globalPos())

    def _on_selection(self) -> None:
        if self._syncing or self.editor.editing:  # while editing, the editor says which job is shown
            return
        name = self.selected_job()
        if name:
            self.job_selected.emit(name)

    # ------------------------------------------------------------------ Edit (ui/graph_edit.py)
    def auto_positions(self) -> dict[str, tuple[float, float]]:
        return dict(self.graph_layout.pos) if self.graph_layout is not None else {}

    def placed(self, arranged: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        """Every card's place in this arrangement (new jobs put below the jobs they come from)."""
        return place_new(self.snapshot, self.sizes, arranged) if self.snapshot is not None else dict(arranged)

    def card_positions(self) -> dict[str, tuple[float, float]]:
        return {n: (i.pos().x(), i.pos().y()) for n, i in self.nodes.items()}

    def card_at(self, pos: QPoint) -> JobNodeItem | None:
        item = self.itemAt(pos)
        while item is not None and not isinstance(item, JobNodeItem):
            item = item.parentItem()
        return item

    def move_cards(self, positions: dict[str, tuple[float, float]]) -> None:
        """Move these cards (a drag), and draw their links between them as they are now."""
        for n, (x, y) in positions.items():
            self.nodes[n].setPos(x, y)
        self._relink({e for n in positions for e in self.edges_of(n)})

    def _ends(self, e: EdgeItem, mids: list | None = None) -> tuple[list[tuple[float, float]], tuple[float, float]]:
        a, b = self.nodes[e.parent_job], self.nodes[e.child_job]
        return [(a.pos().x(), a.pos().y()), *(mids or []), (b.pos().x(), b.pos().y())], (a.h, b.h)

    def _relink(self, edges, routes: dict | None = None) -> None:
        """Draw these links between their cards as they are now: a lifted one by its strips, the others as items."""
        strips = QRegion()
        for e in edges:
            pts, heights = self._ends(e, (routes or {}).get((e.parent_job, e.child_job)))
            if e.lifted is None:
                e.set_points(pts, heights)
                continue
            old, e.lifted = e.lifted, EdgeItem._path(pts, heights)
            if e.shown and old[0] != e.lifted[0]:
                strips = strips.united(self._strips(*old)).united(self._strips(*e.lifted))
        if not strips.isEmpty():
            self.viewport().update(strips)

    def lift_links(self) -> None:
        """Edit on: every link is drawn by the view (EdgeItem.lifted) until drop_links. Nothing is drawn again."""
        self._lifted = list(self.edges)
        for e in self._lifted:
            e.lift()

    def drop_links(self) -> None:
        """Edit off: the links are items again, where their cards are now (the boxes of those that moved drawn)."""
        lifted, self._lifted = self._lifted, []
        for e in lifted:
            e.drop(*self._ends(e))

    def update_strips(self, path: QPainterPath, arrow: QPolygonF) -> None:
        self.viewport().update(self._strips(path, arrow))

    def _strips(self, path: QPainterPath, arrow: QPolygonF) -> QRegion:
        """The pixels of the view a link drawn along ``path`` can cover: small boxes along it, and the arrow's."""
        s = self.transform().m11()
        n = max(2, min(64, int(path.length() * s / 24) + 1))  # pieces of about 24 pixels on screen
        pts = [self.mapFromScene(path.pointAtPercent(i / n)) for i in range(n + 1)]
        reg = QRegion(self.mapFromScene(arrow).boundingRect().adjusted(-3, -3, 3, 3))
        for a, b in zip(pts, pts[1:]):
            reg = reg.united(QRect(a, b).normalized().adjusted(-3, -3, 3, 3))
        return reg

    def show_arrangement(self, arranged: dict[str, tuple[float, float]] | None) -> None:
        """Put every card where ``arranged`` has it (None: the automatic layout), with its links."""
        lay = self.graph_layout
        if lay is None:
            return
        pos = self.placed(arranged) if arranged else lay.pos
        for n, item in self.nodes.items():
            if n in pos:
                item.setPos(*pos[n])
        self._relink(self.edges, None if arranged else lay.routes)
        self.fit_scene()

    def fit_scene(self, exact: bool = False, ahead: bool = False) -> None:
        """The scene as large as the cards (and a margin): the view can be moved over all of them, no further.

        A new scene rect draws the whole view again, so after a change of the cards it only grows, and then by as
        much again as the view shows (a drag past it is rare); ``exact`` (a new tree, drawn whole anyway) fits it.
        ``ahead`` (Edit on): grown already by as much as the view shows, so that a card dropped past the cards
        (most often the first one moved out) does not draw the whole view again then, in the middle of the work."""
        scene = self.scene()
        need = scene.itemsBoundingRect().adjusted(-40, -40, 40, 40)
        if exact:
            if need != scene.sceneRect():
                scene.setSceneRect(need)
            return
        seen = self.mapToScene(self.viewport().rect()).boundingRect()
        if ahead:
            need = need.adjusted(-seen.width(), -seen.height(), seen.width(), seen.height())
        have = scene.sceneRect()
        if have.contains(need):
            return
        if not ahead:
            need = need.adjusted(-seen.width(), -seen.height(), seen.width(), seen.height())
        scene.setSceneRect(have.united(need))

    def set_edit_mode(self, on: bool) -> None:
        self.setDragMode(self.editor.drag_mode())
        for item in self.nodes.values():
            item.setCursor(Qt.SizeAllCursor) if on else item.unsetCursor()
        if on:
            self.lift_links()
            self.fit_scene(ahead=True)
            return
        keep = self.editor.current  # back to one selected job (its links' strips drawn, still lifted)
        self._syncing = True
        for c in self.selected_cards():
            if c.name != keep:
                c.setSelected(False)
        self._syncing = False
        self.drop_links()

    def mousePressEvent(self, e) -> None:
        self._press = None
        if self.editor.editing and self.editor.press(e):
            e.accept()
            return
        if not self.editor.editing and e.button() == Qt.LeftButton:
            card = self.card_at(e.pos())
            if card is not None:
                self._press = (card.name, e.pos())
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:
        if self.editor.editing and self.editor.move(e):
            e.accept()
            return
        if self._press is not None and e.buttons() & Qt.LeftButton and \
                (e.pos() - self._press[1]).manhattanLength() >= QApplication.startDragDistance():
            self._drag(self._press[0])
            e.accept()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        self._press = None
        if self.editor.editing and self.editor.release(e):
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, e) -> None:
        card = None if self.editor.editing or e.button() != Qt.LeftButton else self.card_at(e.pos())
        if card is not None:
            e.accept()
            self.job_activated.emit(card.name)
            return
        super().mouseDoubleClickEvent(e)

    def _drag(self, name: str) -> None:
        """A card dragged: the job, to an input field of the job editor (ui/job_drag.py)."""
        self._press = None
        grabber = self.scene().mouseGrabberItem()  # the release goes to the drag, not to the card
        if grabber is not None:
            grabber.ungrabMouse()
        card = self.nodes.get(name)
        info = card.info if card is not None else None
        self.drag_started.emit(name)
        try:
            start_job_drag(self, name, style.job_label(name, info.process.alias) if info else name)
        finally:
            self.drag_started.emit(None)

    def keyPressEvent(self, e) -> None:
        if self.editor.editing and e.key() == Qt.Key_Space:
            if not e.isAutoRepeat():
                self.editor.space = True
                self.viewport().setCursor(Qt.OpenHandCursor)
            e.accept()
            return
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e) -> None:
        if e.key() == Qt.Key_Space and not e.isAutoRepeat() and self.editor.space:
            self.editor.space = False
            self.viewport().unsetCursor()
            e.accept()
            return
        super().keyReleaseEvent(e)

    def drawBackground(self, p: QPainter, rect: QRectF) -> None:
        super().drawBackground(p, rect)
        if not self._lifted:
            return
        for e in sorted(self._lifted, key=lambda e: e.highlighted):  # under the cards, highlighted ones on top
            lifted = e.lifted
            if e.shown and lifted is not None and lifted[0].controlPointRect().adjusted(-8, -8, 8, 8).intersects(rect):
                p.setOpacity(e.opacity())
                e.draw(p, *lifted)
        p.setOpacity(1.0)

    def drawForeground(self, p: QPainter, rect: QRectF) -> None:
        super().drawForeground(p, rect)
        self.editor.paint_overlay(p)
