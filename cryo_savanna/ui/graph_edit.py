# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Edit in the tree (ui/job_graph.py): arrange the cards by hand.

While Edit is on, a card is dragged with the mouse (the selected ones together), snapping to the edges and
middles of the cards near it, with guide lines (Alt: no snapping). A drag on empty space selects the cards in
its box (Ctrl or Shift + click adds or takes one); the middle button, or Space + drag, moves the view. Undo and
Redo step through the changes; Reset selected puts the selected cards as the automatic layout would, below the
card of the job they come from; Reset all goes back to the automatic layout. Done saves the arrangement for the
project (project/arrangement.py), Cancel discards the changes; turning Edit off asks which. While Edit is on, a
bar above the tree (EditBar) has these tools and what the mouse does.

The arrangement, while editing, is ``state``: every card's centre, or None for the automatic layout. The first
move fixes every card where it is (so nothing moves when jobs are added later).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy.QtCore import QObject, QLineF, QPointF, QRect, QRectF, Qt, Signal
from qtpy.QtGui import QKeySequence, QPainter, QPalette, QPen, QRegion
from qtpy.QtWidgets import QAction, QFrame, QGraphicsView, QHBoxLayout, QLabel, QMessageBox, QSizePolicy, QToolButton

from cryo_savanna.ui.graph_layout import tidy_under_parent

if TYPE_CHECKING:
    from cryo_savanna.ui.job_graph import JobGraphView, JobNodeItem

Positions = dict[str, tuple[float, float]]
SNAP_PX = 8.0  # on screen: a card this close to an edge or middle of another card snaps to it
MAX_UNDO = 200

EDIT_HINT = ("Drag cards to move them (Alt: no snapping) · drag on empty space or Ctrl/Shift+click to "
             "select several · middle button or Space+drag to pan")


class GraphEditor(QObject):
    editing_changed = Signal(bool)
    save_requested = Signal(object)  # the arrangement to save (None: the automatic layout)
    message = Signal(str)

    def __init__(self, view: JobGraphView):
        super().__init__(view)
        self.view = view
        self.editing = False
        self.state: Positions | None = None  # the arrangement shown while editing
        self.entry: Positions | None = None  # ... when Edit was turned on (to discard back to)
        self._undo: list[Positions | None] = []
        self._redo: list[Positions | None] = []
        self.current: str | None = None  # the card clicked last: the job shown in the window
        self.guides: list[QLineF] = []
        self.space = False  # Space held: a drag pans
        self._pan: QPointF | None = None  # where a pan's last step was (view coordinates)
        self._drag: tuple[str, QPointF, Positions] | None = None  # grabbed card, start (scene), selected cards' starts
        self._moved = False
        self._click: tuple[str, bool] | None = None  # (card, whether it was selected before) of a press
        self._box: tuple[QPointF, set[str]] | None = None  # a box being drawn: its corner (scene), cards selected before
        self.box: QRectF | None = None  # ... as drawn (scene)
        self._show: str | None = None  # the job to show in the window when the button is released

        def act(text: str, tip: str, slot, keys=None, checkable: bool = False) -> QAction:
            a = QAction(text, view)
            a.setToolTip(tip)
            a.setStatusTip(tip)
            if keys is not None:
                a.setShortcut(QKeySequence(keys))
                a.setShortcutContext(Qt.WidgetWithChildrenShortcut)  # while the tree has the keyboard (others undo too)
                view.addAction(a)
                a.setToolTip(f"{tip} ({a.shortcut().toString(QKeySequence.NativeText)})")
            a.setCheckable(checkable)
            a.triggered.connect(slot)
            return a
        self.act_edit = act("Edit", "Arrange the cards by hand: drag them, with snapping (Done saves the arrangement)",
                            self._toggled, checkable=True)
        self.act_undo = act("Undo", "Undo the last change of the arrangement", self.undo, QKeySequence.Undo)
        self.act_redo = act("Redo", "Redo the change undone", self.redo, QKeySequence.Redo)
        self.act_reset_selected = act("Reset selected", "Put the selected cards as the automatic layout would, "
                                      "below the card of the job they come from", self.reset_selected)
        self.act_reset_all = act("Reset all…", "Go back to the automatic layout for every card", self.reset_all)
        self.tools = (self.act_undo, self.act_redo, self.act_reset_selected, self.act_reset_all)
        self.act_done = act("Done", "Save the arrangement for the project and turn Edit off", self.done)
        self.act_cancel = act("Cancel", "Discard the changes and turn Edit off", self.cancel)
        self._update_actions()

    # ------------------------------------------------------------------ on and off
    def _toggled(self, on: bool) -> None:
        if on:
            self.start()
        elif not self.finish():
            self.act_edit.setChecked(True)  # cancelled: still editing

    def start(self) -> None:
        if self.editing:
            return
        snap = self.view.snapshot
        self.entry = dict(snap.arrangement) if snap is not None and snap.arrangement else None
        self.state = self.view.placed(self.entry) if self.entry else None  # with the new jobs' places
        self._undo.clear()
        self._redo.clear()
        self.editing = True
        self.current = self.view.selected_job()
        self.view.set_edit_mode(True)
        self.act_edit.setChecked(True)
        self._update_actions()
        self.editing_changed.emit(True)

    def dirty(self) -> bool:
        """Whether the arrangement was changed since Edit was turned on (new jobs placed meanwhile aside)."""
        if (self.state is None) != (self.entry is None):
            return True
        # (the places kept for deleted jobs are not cards: not compared)
        return self.entry is not None and any(self.state.get(k) != p for k, p in self.entry.items() if k in self.state)

    def done(self) -> None:
        """Save the changes (no question) and turn Edit off."""
        self.finish(answer=QMessageBox.Save)

    def cancel(self) -> None:
        """Discard the changes (asked, if there are any) and turn Edit off."""
        if self.editing and self.dirty() and QMessageBox.question(
                self.view, "Tree layout", "Discard the changes to the arrangement of the cards?",
                QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Discard:
            return
        self.finish(answer=QMessageBox.Discard)

    def finish(self, can_cancel: bool = True, answer=None) -> bool:
        """Turn Edit off: save the changes, or discard them (asked, unless ``answer``: QMessageBox.Save or
        Discard). False: cancelled, still editing."""
        if not self.editing:
            return True
        save = False
        if self.dirty():
            if answer is None:
                buttons = QMessageBox.Save | QMessageBox.Discard
                if can_cancel:
                    buttons |= QMessageBox.Cancel
                answer = QMessageBox.question(self.view, "Tree layout", "Save the arrangement of the cards for the "
                                              "project (for everyone who opens it)?", buttons, QMessageBox.Save)
            if answer == QMessageBox.Cancel:
                return False
            save = answer == QMessageBox.Save
        self.editing = False
        self._drag = self._pan = self._box = None
        self._set_overlay([], None)
        kept = self.state if save else self.entry
        self.view.show_arrangement(kept)  # (links still drawn by the view: only the strips of those that move)
        self.view.set_edit_mode(False)
        self.act_edit.setChecked(False)
        self._update_actions()
        self.editing_changed.emit(False)
        if save:
            self.save_requested.emit(kept)
        self.message.emit("Arrangement saved." if save else "Edit off.")
        return True

    # ------------------------------------------------------------------ changes
    def change(self, new: Positions | None) -> None:
        self._undo.append(self.state)
        del self._undo[:-MAX_UNDO]
        self._redo.clear()
        self.state = new
        self.view.show_arrangement(new)
        self._update_actions()

    def undo(self) -> None:
        if self.editing and self._undo:
            self._redo.append(self.state)
            self.state = self._undo.pop()
            self.view.show_arrangement(self.state)
            self._update_actions()

    def redo(self) -> None:
        if self.editing and self._redo:
            self._undo.append(self.state)
            self.state = self._redo.pop()
            self.view.show_arrangement(self.state)
            self._update_actions()

    def reset_selected(self) -> None:
        view, snap = self.view, self.view.snapshot
        selected = {i.name for i in view.selected_cards()}
        if not self.editing or snap is None or not selected:
            self.message.emit("Select the cards to put back first.")
            return
        now = view.card_positions()
        moved = tidy_under_parent(snap, view.auto_positions(), now, selected)
        self.change({**now, **moved})

    def reset_all(self) -> None:
        if not self.editing or self.state is None:
            return
        if QMessageBox.question(self.view, "Reset all", "Put every card back where the automatic layout has it?\n\n"
                                "(Undo can bring the arrangement back until Edit is turned off.)") != QMessageBox.Yes:
            return
        self.change(None)

    def adopt(self, positions: Positions | None) -> None:
        """The cards of a new snapshot (new jobs placed): kept, not a change to undo."""
        if self.editing and self.state is not None and positions is not None:
            self.state = positions

    def _update_actions(self) -> None:
        for a in self.tools:
            a.setVisible(self.editing)
        self.act_undo.setEnabled(self.editing and bool(self._undo))
        self.act_redo.setEnabled(self.editing and bool(self._redo))
        self.act_reset_selected.setEnabled(self.editing)
        self.act_reset_all.setEnabled(self.editing and self.state is not None)

    # ------------------------------------------------------------------ the mouse (JobGraphView passes it on)
    def press(self, e) -> bool:
        """True when the press is handled here (always, while editing: the view's own handling is not used)."""
        view = self.view
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and self.space):
            self._pan = QPointF(e.pos())
            view.viewport().setCursor(Qt.ClosedHandCursor)
            return True
        if e.button() != Qt.LeftButton:
            return False
        adding = bool(e.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier | Qt.MetaModifier))
        card = view.card_at(e.pos())
        if card is None:  # a box: the cards in it are selected (added to those selected, with Ctrl or Shift)
            if not adding:
                view.scene().clearSelection()
            self._box = (view.mapToScene(e.pos()), {c.name for c in view.selected_cards()})
            return True
        if adding:
            card.setSelected(not card.isSelected())
            self._show = card.name if card.isSelected() else None
            return True
        self._click = (card.name, card.isSelected())
        self.current = self._show = card.name  # shown in the window once released: the drag starts at once
        if not card.isSelected():
            view.scene().clearSelection()
            card.setSelected(True)
        starts = {c.name: (c.pos().x(), c.pos().y()) for c in view.selected_cards()}
        self._drag = (card.name, view.mapToScene(e.pos()), starts)
        self._moved = False
        return True

    def move(self, e) -> bool:
        """A move with a button pressed comes paced (ui/pacing.py: JobGraphView): at most one per frame drawn."""
        view = self.view
        if self._pan is not None:
            d = QPointF(e.pos()) - self._pan
            self._pan = QPointF(e.pos())
            h, v = view.horizontalScrollBar(), view.verticalScrollBar()
            h.setValue(h.value() - round(d.x()))
            v.setValue(v.value() - round(d.y()))
            return True
        if self._box is not None:
            origin, base = self._box
            box = QRectF(origin, view.mapToScene(e.pos())).normalized()
            inside = {n for n in (getattr(i, "name", None) for i in view.scene().items(box)) if n in view.nodes}
            want = base | inside
            for n, item in view.nodes.items():
                if item.isSelected() != (n in want):
                    item.setSelected(n in want)
            self._set_overlay([], box)
            return True
        if self._drag is None:
            return False
        name, start, starts = self._drag
        d = view.mapToScene(e.pos()) - start
        if not self._moved and max(abs(d.x()), abs(d.y())) * view.transform().m11() < 3:
            return True  # a click, not yet a drag
        if not self._moved:
            for n in starts:  # over the other cards (drawn again anyway: they move); they stay so once dropped,
                view.nodes[n].setZValue(2)  # as putting them back under would draw them again
        self._moved = True
        dx, dy = d.x(), d.y()
        gx, gy = starts[name]
        guides: list[QLineF] = []
        if not e.modifiers() & Qt.AltModifier:
            sx, sy, guides = self._snap(name, gx + dx, gy + dy, set(starts))
            dx, dy = sx - gx, sy - gy
        view.move_cards({n: (x + dx, y + dy) for n, (x, y) in starts.items()})
        self._set_overlay(guides, None)
        return True

    def release(self, e) -> bool:
        view = self.view
        if self._pan is not None and e.button() in (Qt.MiddleButton, Qt.LeftButton):
            self._pan = None
            view.viewport().unsetCursor()
            return True
        if e.button() != Qt.LeftButton:
            return False
        if self._box is not None:
            self._box = None
            self._set_overlay([], None)
            sel = {c.name for c in view.selected_cards()}
            if sel and self.current not in sel:
                self.current = next(n for n in view.nodes if n in sel)  # the first of the project's order
            self._show = self.current if sel else None
        elif self._drag is not None:
            name, _start, starts = self._drag
            self._drag = None
            self._set_overlay([], None)
            if self._moved:
                # the first move fixes every card (undone: the automatic layout again)
                self._undo.append(dict(self.state) if self.state is not None else None)
                del self._undo[:-MAX_UNDO]
                self._redo.clear()
                self.state = view.card_positions()
                view.fit_scene()
                self._update_actions()
            elif self._click is not None and self._click[1]:  # a click on one of several selected: it alone
                for c in view.selected_cards():
                    if c.name != name:
                        c.setSelected(False)
            self._click = None
        if self._show is not None:  # the job shown in the window: after the gesture, not at its start
            name, self._show = self._show, None
            self.current = name
            view.job_selected.emit(name)
        return True

    # ------------------------------------------------------------------ guides and the box: only their pixels drawn
    def _overlay_region(self) -> QRegion:
        view = self.view
        reg = QRegion()
        for g in self.guides:
            a, b = view.mapFromScene(g.p1()), view.mapFromScene(g.p2())
            reg = reg.united(QRect(a, b).normalized().adjusted(-2, -2, 2, 2))
        if self.box is not None:  # its outline, not what is inside
            r = view.mapFromScene(self.box).boundingRect()
            for strip in (QRect(r.left(), r.top(), r.width(), 1), QRect(r.left(), r.bottom(), r.width(), 1),
                          QRect(r.left(), r.top(), 1, r.height()), QRect(r.right(), r.top(), 1, r.height())):
                reg = reg.united(strip.adjusted(-2, -2, 2, 2))
        return reg

    def _set_overlay(self, guides: list[QLineF], box: QRectF | None) -> None:
        if guides == self.guides and box == self.box:
            return
        old = self._overlay_region()
        self.guides, self.box = guides, box
        changed = old.united(self._overlay_region())
        if not changed.isEmpty():
            self.view.viewport().update(changed)

    def _snap(self, name: str, x: float, y: float, moving: set[str]) -> tuple[float, float, list[QLineF]]:
        """Where the card ``name`` goes when dropped at (x, y): its left, middle or right on that of a card near
        it, and its top, middle or bottom likewise, each within SNAP_PX on screen; and the guides to draw."""
        view = self.view
        card = view.nodes[name]
        w, h = card.w, card.h
        limit = SNAP_PX / max(view.transform().m11(), 1e-6)
        best_x: tuple[float, JobNodeItem] | None = None
        best_y: tuple[float, JobNodeItem] | None = None
        seen = view.mapToScene(view.viewport().rect()).boundingRect()  # the cards in view: the ones near by
        for other in view.nodes.values():
            if other.name in moving or not other.isVisible() or not seen.intersects(other.sceneBoundingRect()):
                continue
            ox, oy = other.pos().x(), other.pos().y()
            for mine in (x - w / 2, x, x + w / 2):
                for line in (ox - other.w / 2, ox, ox + other.w / 2):
                    dd = line - mine
                    if abs(dd) <= limit and (best_x is None or abs(dd) < abs(best_x[0])):
                        best_x = (dd, other)
            for mine in (y - h / 2, y, y + h / 2):
                for line in (oy - other.h / 2, oy, oy + other.h / 2):
                    dd = line - mine
                    if abs(dd) <= limit and (best_y is None or abs(dd) < abs(best_y[0])):
                        best_y = (dd, other)
        guides: list[QLineF] = []
        if best_x is not None:
            x += best_x[0]
        if best_y is not None:
            y += best_y[0]
        if best_x is not None:
            other = best_x[1]
            ox = other.pos().x()
            for line in (ox - other.w / 2, ox, ox + other.w / 2):
                if any(abs(line - m) < 0.01 for m in (x - w / 2, x, x + w / 2)):
                    top = min(y - h / 2, other.pos().y() - other.h / 2) - 8
                    bottom = max(y + h / 2, other.pos().y() + other.h / 2) + 8
                    guides.append(QLineF(line, top, line, bottom))
        if best_y is not None:
            other = best_y[1]
            oy = other.pos().y()
            for line in (oy - other.h / 2, oy, oy + other.h / 2):
                if any(abs(line - m) < 0.01 for m in (y - h / 2, y, y + h / 2)):
                    left = min(x - w / 2, other.pos().x() - other.w / 2) - 8
                    right = max(x + w / 2, other.pos().x() + other.w / 2) + 8
                    guides.append(QLineF(left, line, right, line))
        return x, y, guides

    def paint_overlay(self, p: QPainter) -> None:
        """The guides and the box: lines only (the style's box is filled, so all of it would be drawn again at
        every move)."""
        if not self.guides and self.box is None:
            return
        pen = QPen(self.view.palette().highlight().color(), 1, Qt.DashLine)
        pen.setCosmetic(True)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        for g in self.guides:
            p.drawLine(g)
        if self.box is not None:
            p.drawRect(self.box)

    def drag_mode(self) -> QGraphicsView.DragMode:
        return QGraphicsView.NoDrag if self.editing else QGraphicsView.ScrollHandDrag  # editing: drags done here


class _ElidedLabel(QLabel):
    """One line of text, cut short with … when narrow (it never keeps the bar from shrinking)."""

    def __init__(self, text: str):
        super().__init__()
        self.full = text
        self.setToolTip(text)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setMinimumWidth(0)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.setText(self.fontMetrics().elidedText(self.full, Qt.ElideRight, self.width()))


class EditBar(QFrame):
    """Above the tree while Edit is on: what the mouse does, Undo, Redo, Reset selected, Reset all, Cancel, Done.
    (Not over the cards: whatever is over them is painted again at every step of a drag.)"""

    def __init__(self, editor: GraphEditor):
        super().__init__()
        self.setObjectName("edit_bar")
        self.setFrameShape(QFrame.StyledPanel)
        self.setAutoFillBackground(True)
        self.setBackgroundRole(QPalette.AlternateBase)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 1, 2, 1)
        lay.setSpacing(0)
        self.hint = _ElidedLabel(EDIT_HINT)
        lay.addWidget(self.hint, 1)
        self.buttons: dict[str, QToolButton] = {}
        for a in (*editor.tools, None, editor.act_cancel, editor.act_done):
            if a is None:
                lay.addSpacing(8)
                continue
            b = QToolButton(self)
            b.setDefaultAction(a)
            b.setAutoRaise(a is not editor.act_done)  # Done: a button that stands out
            lay.addWidget(b)
            self.buttons[a.text()] = b
