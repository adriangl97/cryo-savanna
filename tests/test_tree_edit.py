# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Edit in the tree: the cards arranged by hand (project/arrangement.py, ui/graph_edit.py)."""

import json

import pytest
from qtpy.QtCore import QPoint, QSettings, Qt
from qtpy.QtWidgets import QGraphicsView, QMessageBox

from cryo_savanna.project.arrangement import Arrangement
from cryo_savanna.project.snapshot import ProjectLoader
from cryo_savanna.ui.graph_layout import LAYER_GAP, layout_graph, place_new, tidy_under_parent


def test_the_arrangement_is_kept_in_the_project(tmp_path):
    a = Arrangement(tmp_path)
    assert a.positions() == {}
    a.save({"Import/job001/": (10.04, 20.0), "Gone/job099/": (0, 0)})
    a.save({"Import/job001/": (5, 6)}, jobs=["Import/job001/"])  # a deleted job keeps its place
    assert Arrangement(tmp_path).positions() == {"Import/job001/": (5.0, 6.0), "Gone/job099/": (0.0, 0.0)}
    a.save(None)  # the automatic layout again
    assert json.loads((tmp_path / ".cryo-savanna" / "layout.json").read_text()) == {"positions": {}}
    (tmp_path / ".cryo-savanna" / "layout.json").write_text('{"positions": {"A/job1/": [1, "x"], "B/job2/": [1, 2]}}')
    assert Arrangement(tmp_path).positions() == {"B/job2/": (1.0, 2.0)}


def test_read_only_keeps_the_arrangement_for_the_session(tmp_path):
    ro = Arrangement(tmp_path, persist=False)
    before = ro.stamp()
    ro.save({"Import/job001/": (1, 2)})
    assert ro.positions() == {"Import/job001/": (1.0, 2.0)} and ro.stamp() != before
    assert not (tmp_path / ".cryo-savanna" / "layout.json").exists()


def test_the_loader_picks_up_a_new_arrangement(spa_copy):
    store = Arrangement(spa_copy)
    loader = ProjectLoader(spa_copy, arrangement=store)
    first = loader.refresh()
    assert first.arrangement == {}
    store.save({"Import/job001/": (1, 2)})
    snap = loader.refresh()
    assert snap is not None and snap.pipeline is first.pipeline and snap.arrangement == {"Import/job001/": (1.0, 2.0)}


def test_a_new_job_goes_below_its_parent_in_free_space(spa_copy):
    snap = ProjectLoader(spa_copy).refresh()
    sizes = {n: (200.0, 40.0) for n in snap.jobs}
    auto = layout_graph(snap, sizes).pos
    job = "PostProcess/job013/"
    parent = snap.jobs[job].primary_parent
    saved = {n: p for n, p in auto.items() if n != job}
    saved[parent] = (5000.0, 5000.0)  # moved far away: the new job follows it
    pos = place_new(snap, sizes, saved)
    assert pos[parent] == (5000.0, 5000.0)
    assert pos[job][1] == 5000.0 + 40.0 + LAYER_GAP and pos[job][0] >= 5000.0
    for n, (x, y) in pos.items():  # on no other card
        if n != job:
            assert abs(x - pos[job][0]) >= 200.0 or abs(y - pos[job][1]) >= 40.0


def test_tidy_under_parent(spa_copy):
    snap = ProjectLoader(spa_copy).refresh()
    auto = layout_graph(snap).pos
    down = snap.downstream("Refine3D/job011/")[1:]  # its downstream jobs, scattered
    parent = "Refine3D/job011/"
    current = dict(auto)
    current[parent] = (auto[parent][0] + 1000, auto[parent][1] + 500)
    for i, n in enumerate(down):
        current[n] = (i * 37.0, -i * 91.0)
    out = tidy_under_parent(snap, auto, current, set(down))
    assert set(out) == set(down)
    for n in down:  # where the automatic layout has them, relative to the card of the job they hang from
        assert out[n] == pytest.approx((auto[n][0] + 1000, auto[n][1] + 500))


@pytest.fixture(autouse=True)
def no_dialogs(monkeypatch):
    """A test that fails while editing: the window closes without asking (pytest-qt closes it before fixtures end)."""
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Discard)


@pytest.fixture
def window(qtbot, tmp_path):
    from cryo_savanna.ui.main_window import MainWindow

    def make(project):
        w = MainWindow(project, poll_s=1000.0, settings=QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat))
        qtbot.addWidget(w)
        w.resize(1400, 900)
        w.show()
        w.views.setCurrentWidget(w.graph)
        w.load_now()
        return w
    return make


def _drag(qtbot, g, card, by: QPoint, modifier=Qt.NoModifier):
    g.centerOn(card)
    start = g.mapFromScene(card.pos())
    vp = g.viewport()
    qtbot.mousePress(vp, Qt.LeftButton, modifier, start)
    qtbot.mouseMove(vp, start + by / 2)
    qtbot.mouseMove(vp, start + by)
    qtbot.mouseRelease(vp, Qt.LeftButton, modifier, start + by)


def test_drag_undo_reset_and_save(window, spa_copy, qtbot, monkeypatch):
    w = window(spa_copy)
    g, ed = w.graph, w.graph.editor
    assert not ed.act_undo.isVisible() or not ed.editing
    ed.act_edit.trigger()
    assert ed.editing and g.dragMode() == QGraphicsView.NoDrag
    card = g.nodes["PostProcess/job013/"]
    before = g.card_positions()
    _drag(qtbot, g, card, QPoint(300, 250))
    s = g.transform().m11()
    assert card.pos().x() - before[card.name][0] == pytest.approx(300 / s, abs=8 / s + 1)
    assert ed.state is not None and set(ed.state) == set(g.nodes)  # the first move fixes every card
    assert w.current == "PostProcess/job013/"
    edge = next(e for e in g.edges_of(card.name) if e.child_job == card.name)
    assert edge.lifted is not None  # drawn by the view while editing (its strips, not its box)
    tip = edge.lifted[1][1]  # its link follows: the arrow's tip on the top of the card
    assert (tip.x(), tip.y()) == pytest.approx((card.pos().x(), card.pos().y() - card.h / 2))

    ed.undo()
    assert ed.state is None and g.card_positions() == before
    ed.redo()
    assert g.card_positions()[card.name] != before[card.name]

    # several cards: Ctrl+click adds one, and a drag moves both by as much
    other = g.nodes["MaskCreate/job012/"]
    g.centerOn(other)
    qtbot.mouseClick(g.viewport(), Qt.LeftButton, Qt.ControlModifier, g.mapFromScene(other.pos()))
    assert {c.name for c in g.selected_cards()} == {card.name, other.name}
    a0, b0 = card.pos(), other.pos()
    _drag(qtbot, g, card, QPoint(-120, 60), Qt.NoModifier)
    assert {c.name for c in g.selected_cards()} == {card.name, other.name}
    assert (card.pos() - a0) == (other.pos() - b0)

    ed.reset_selected()  # back below the job they come from, as the automatic layout has them
    auto = g.auto_positions()
    parent = w.snapshot.jobs[card.name].primary_parent
    p = g.nodes[parent].pos()
    assert card.pos().x() == pytest.approx(p.x() + auto[card.name][0] - auto[parent][0])
    assert card.pos().y() == pytest.approx(p.y() + auto[card.name][1] - auto[parent][1])

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Save)
    ed.act_edit.trigger()  # off: saved
    assert not ed.editing and g.dragMode() == QGraphicsView.ScrollHandDrag
    assert len(g.selected_cards()) == 1
    assert all(e.lifted is None for e in g.edges)  # items again, where their cards are
    for e in g.edges_of(card.name):
        end = g.nodes[e.child_job]
        assert (e.arrow[1].x(), e.arrow[1].y()) == pytest.approx((end.pos().x(), end.pos().y() - end.h / 2))
    saved = Arrangement(spa_copy).positions()
    assert set(saved) == set(g.nodes)
    w.load_now()
    assert g.card_positions()[card.name] == pytest.approx(saved[card.name], abs=0.1)

    ed.act_edit.trigger()
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    ed.reset_all()
    assert ed.state is None and g.card_positions() == g.auto_positions()
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Save)
    ed.finish()
    assert Arrangement(spa_copy).positions() == {}


def test_discard_and_cancel(window, spa_copy, qtbot, monkeypatch):
    w = window(spa_copy)
    g, ed = w.graph, w.graph.editor
    before = g.card_positions()
    ed.start()
    _drag(qtbot, g, g.nodes["Import/job001/"], QPoint(200, 0))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Cancel)
    assert not ed.finish() and ed.editing  # still editing, the move kept
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Discard)
    assert ed.finish() and not ed.editing
    assert g.card_positions() == before and not (spa_copy / ".cryo-savanna" / "layout.json").exists()


def test_snapping_to_a_card_near_by(window, spa_copy):
    w = window(spa_copy)
    g, ed = w.graph, w.graph.editor
    ed.start()
    target = g.nodes["MaskCreate/job012/"]
    moving = g.nodes["PostProcess/job013/"]
    g.centerOn(target)
    x = target.pos().x() - target.w / 2 + moving.w / 2 + 0.5  # left edges almost in line
    y = target.pos().y() + 0.7 * target.h  # tops almost in line with its middle... nearer its bottom
    sx, sy, guides = ed._snap(moving.name, x, y, {moving.name})
    assert sx - moving.w / 2 == pytest.approx(target.pos().x() - target.w / 2)
    assert any(gd.x1() == gd.x2() == sx - moving.w / 2 for gd in guides)
    far = 3 * 8 / g.transform().m11()  # nothing within reach: left where dropped
    assert ed._snap(moving.name, x + far + 1234.5, y + 98765.4, {moving.name})[:2] == (x + far + 1234.5, y + 98765.4)


def test_the_edit_bar_done_and_cancel(window, spa_copy, qtbot, monkeypatch):
    w = window(spa_copy)
    g, ed = w.graph, w.graph.editor
    assert not w.edit_bar.isVisibleTo(w)
    ed.act_edit.trigger()
    assert w.edit_bar.isVisibleTo(w) and set(w.edit_bar.buttons) >= {"Undo", "Redo", "Done", "Cancel"}
    w.views.setCurrentWidget(w.tree)  # still editing, the bar with the tree only
    assert ed.editing and not w.edit_bar.isVisibleTo(w)
    w.views.setCurrentWidget(w.graph)
    assert w.edit_bar.isVisibleTo(w)
    before = g.card_positions()
    _drag(qtbot, g, g.nodes["Import/job001/"], QPoint(200, 0))
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a) or QMessageBox.Cancel)
    ed.act_cancel.trigger()  # asked first: the move is kept
    assert asked and ed.editing and g.card_positions() != before
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Discard)
    ed.act_cancel.trigger()
    assert not ed.editing and g.card_positions() == before and not w.edit_bar.isVisibleTo(w)
    ed.act_edit.trigger()
    _drag(qtbot, g, g.nodes["Import/job001/"], QPoint(200, 0))
    moved = g.card_positions()["Import/job001/"]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: pytest.fail("Done asks nothing"))
    ed.act_done.trigger()
    assert not ed.editing and Arrangement(spa_copy).positions()["Import/job001/"] == pytest.approx(moved, abs=0.1)


def test_a_deleted_jobs_place_does_not_count_as_a_change(window, spa_copy, monkeypatch):
    w = window(spa_copy)
    ed = w.graph.editor
    Arrangement(spa_copy).save({**w.graph.card_positions(), "Gone/job099/": (1.0, 2.0)})
    w.load_now()
    ed.start()
    assert not ed.dirty()
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a) or QMessageBox.Save)
    assert ed.finish() and not asked
    assert "Gone/job099/" in Arrangement(spa_copy).positions()
