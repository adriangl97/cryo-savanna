# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""What the window paints again, and so sends over X11, when little changes (offscreen: conftest.py).

Over X11 every repainted pixel is sent to the display, so a refresh that changes one line must paint that
line, not the panel it is in: the job overview (ui/richtext.py), the logs (ui/log_panel.py), the list's
header (ui/job_tree.py) and the busy note (ui/busy.py).
"""

import dataclasses
import random
import time

import pytest

pytest.importorskip("qtpy")
pytest.importorskip("pytestqt")

from qtpy.QtCore import QEvent, QObject, QSettings  # noqa: E402
from qtpy.QtWidgets import QApplication, QTextBrowser  # noqa: E402

from cryo_savanna.ui import richtext  # noqa: E402
from cryo_savanna.ui.busy import run_busy  # noqa: E402
from cryo_savanna.ui.log_panel import LogPanel, LogView, collapse_progress  # noqa: E402
from cryo_savanna.ui.main_window import MainWindow  # noqa: E402


class Painted(QObject):
    """Pixels painted (paint events' regions) of a widget, or of every widget with ``widget=None``."""

    def __init__(self, widget=None):
        super().__init__()
        self.widget, self.px, self.events = widget, 0, 0
        (widget or QApplication.instance()).installEventFilter(self)

    def eventFilter(self, obj, e):
        if e.type() == QEvent.Paint and (self.widget is None or obj is self.widget):
            self.px += sum(r.width() * r.height() for r in e.region())
            self.events += 1
        return False

    def reset(self):
        self.px = self.events = 0


def settle(qtbot, ms=60):
    qtbot.wait(ms)
    QApplication.processEvents()


# ---------------------------------------------------------------------------- the overview

def _page(last_change, progress, extra=""):
    return ("<h3>Class2D/job005</h3><table cellspacing=0 cellpadding=2>"
            "<tr><td style='color:gray'>Status</td><td><b style='color:#1f7ad0'>Running</b></td></tr>"
            f"<tr><td style='color:gray'>Progress</td><td>{progress}</td></tr>"
            f"<tr><td style='color:gray'>Last change</td><td>{last_change}</td></tr></table>"
            "<h4>Inputs (1)</h4><table><tr><td>Extract/job004/particles.star</td>"
            "<td>from <a href='job:Extract/job004/'>Extract/job004</a> <b>(main input)</b></td></tr></table>" + extra)


def test_set_html_changes_only_what_differs(qtbot):
    b = QTextBrowser()
    qtbot.addWidget(b)
    b.resize(600, 400)
    b.show()
    pages = [_page("13:00:01", "iteration 3/25"), _page("13:00:03", "iteration 3/25"),
             _page("13:00:05", "iteration <b>4</b>/25 · 2 min left"), _page("13:00:05", ""),
             _page("x", "y", "<p>more: <a href='job:A/'>A</a></p>"), _page("x", "z", "<p>more: <a href='job:B/'>B</a></p>"),
             "<p>Select a job.</p>", _page("a", "b"), _page("a", "c" * 300)]
    for html in pages:
        richtext.set_html(b, html)
        fresh = richtext._scratch(b.document(), html)
        assert richtext.changed_blocks(b.document(), fresh) == []
        assert b.document().toHtml() == fresh.toHtml()  # as setHtml would have made it


def test_set_html_paints_only_the_changed_rows(qtbot):
    b = QTextBrowser()
    qtbot.addWidget(b)
    b.resize(600, 400)
    b.show()
    richtext.set_html(b, _page("13:00:01 (just now)", "iteration 3/25"))
    settle(qtbot)
    painted = Painted(b.viewport())
    richtext.set_html(b, _page("13:00:01 (just now)", "iteration 3/25"))  # the same again: nothing
    settle(qtbot)
    assert painted.px == 0
    richtext.set_html(b, _page("13:00:03 (just now)", "iteration 3/25"))
    settle(qtbot)
    full = b.viewport().width() * b.viewport().height()
    assert 0 < painted.px < full / 2


def test_selected_running_job_is_not_painted_whole_at_every_poll(qtbot, tmp_path, spa_copy):
    w = MainWindow(spa_copy, poll_s=1000, settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(w)
    w.resize(1400, 850)
    w.show()
    w.load_now()
    w.select_job("Polish/job015/")  # running
    settle(qtbot, 200)
    overview, log = Painted(w.info.overview.viewport()), Painted(w.logs.views["run.out"].viewport())
    for i in range(3):
        with open(spa_copy / "Polish/job015/run.out", "a") as f:
            f.write(f"progress {i}\n")
        snap = w.loader.refresh()
        if snap is not None:
            w._on_loaded(snap)
        w.logs.refresh()
        settle(qtbot, 150)
    for p, widget in ((overview, w.info.overview), (log, w.logs.views["run.out"])):
        vp = widget.viewport()
        assert p.px < 3 * vp.width() * vp.height() / 2, (widget, p.px)


# ---------------------------------------------------------------------------- the logs

def test_log_view_paints_only_the_lines_added(qtbot, tmp_path):
    log = tmp_path / "run.out"
    log.write_text("".join(f"line {i}\n" for i in range(100)))
    v = LogView()
    qtbot.addWidget(v)
    v.resize(600, 300)
    v.show()
    v.load(log)
    settle(qtbot)
    painted = Painted(v.viewport())
    full = v.viewport().width() * v.viewport().height()
    for chunk in ("one line\n", "two\nlines\n", "  0.10/1.35 min ~~(,_,\">   ", "[oo]", "\r  0.20/1.35 min [oo]",
                  "\rdone", "\n", "\n\nblank lines before\n"):
        painted.reset()
        with open(log, "a") as f:
            f.write(chunk)
        assert v.refresh()
        settle(qtbot)
        assert painted.px < full / 3, (chunk, painted.px, full)
    assert v.toPlainText() == collapse_progress(log.read_bytes().decode())


def test_log_view_text_is_the_file_as_a_terminal_shows_it(qtbot, tmp_path):
    log = tmp_path / "run.out"
    log.write_text("")
    v = LogView()
    qtbot.addWidget(v)
    v.load(log)
    rnd = random.Random(7)
    pieces = ["a", "bc", "\n", "\r", "  ", "é", "█", "😀", "\n\n", "\r\n"]
    for i in range(600):
        with open(log, "a", encoding="utf-8", newline="") as f:
            f.write("".join(rnd.choice(pieces) for _ in range(rnd.randint(0, 12))))
        v.refresh()
        assert v.toPlainText() == collapse_progress(log.read_bytes().decode("utf-8")), i


def test_log_tab_text_set_only_when_it_changes(qtbot, tmp_path):
    job = tmp_path / "Class2D/job001"
    job.mkdir(parents=True)
    (job / "run.out").write_text("start\n")
    (job / "run.err").write_text("")
    panel = LogPanel()
    qtbot.addWidget(panel)
    panel.show()
    panel.show_job(job)
    settle(qtbot)
    bar = Painted(panel.tabBar())
    with open(job / "run.out", "a") as f:
        f.write("more\n")
    panel.refresh()
    settle(qtbot)
    assert bar.px == 0  # the tab bar is not painted again for the same "run.err"
    (job / "run.err").write_text("an error\n")
    panel.refresh()
    assert panel.tabText(1) == "run.err ⚠"


# ---------------------------------------------------------------------------- the list's header

def test_list_header_not_painted_when_no_fitted_text_changes(qtbot, tmp_path, spa_copy):
    w = MainWindow(spa_copy, poll_s=1000, settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(w)
    w.resize(1400, 850)
    w.show()
    w.load_now()
    settle(qtbot, 200)
    header = Painted(w.tree.header().viewport())
    snap = w.snapshot
    job = "Import/job001/"  # finished: no run time in its status, which would change with the clock
    for i in range(3):  # as at a poll: a job's last change moved, nothing the header fits
        jobs = dict(snap.jobs)
        jobs[job] = dataclasses.replace(jobs[job], modified=(jobs[job].modified or 0.0) + i + 1)
        w.tree.set_snapshot(dataclasses.replace(snap, jobs=jobs))
        settle(qtbot)
    assert header.px == 0


# ---------------------------------------------------------------------------- the busy note

def test_busy_note_is_not_animated(qtbot):
    painted = Painted()
    t = time.monotonic()
    assert run_busy(lambda: time.sleep(1.5) or 5, "Working…") == 5
    took = time.monotonic() - t
    # shown once, then its time written once a second (a busy bar: about 100 frames a second)
    assert painted.events < 15 * took, painted.events


# ---------------------------------------------------------------------------- the status bar

def test_status_bar_paints_only_the_time_at_a_poll(qtbot, tmp_path, spa_copy):
    w = MainWindow(spa_copy, poll_s=1000, settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(w)
    w.resize(1400, 850)
    w.show()
    w.load_now()
    settle(qtbot, 200)
    before = w.status_state.text()
    bar = Painted(w.statusBar())
    project = Painted(w.status_project)
    w.snapshot.loaded_at -= 3600  # read an hour earlier: another time
    w._update_status()
    settle(qtbot)
    assert w.status_state.text() != before and "updated" in w.status_state.text()
    time_label = w.status_state.time
    assert project.px == 0  # only the time's own label (and the bar under it)
    assert 0 < bar.px <= time_label.width() * time_label.height()


# ---------------------------------------------------------------------------- the New job menu's search

def test_new_job_search_resizes_the_menu_once_per_key(qtbot):
    """QMenu resizes its window at every action shown or hidden: a key resizes it once, not once per entry."""
    from qtpy.QtCore import QPoint
    from qtpy.QtWidgets import QMenu

    from cryo_savanna.ui.new_job_menu import Entry, NewJobMenu

    class Resized(QObject):
        def __init__(self, w):
            super().__init__()
            self.n = 0
            w.installEventFilter(self)

        def eventFilter(self, obj, e):
            self.n += e.type() == QEvent.Resize
            return False

    m = NewJobMenu("New job")
    qtbot.addWidget(m)
    jobs = [Entry(f"job:j{i}", f"Job {i} {'refine' if i % 3 else 'class'}", lambda: None) for i in range(40)]
    cli = [Entry(f"cli:relion_t{i}", f"relion_tool_{i}", lambda: None) for i in range(30)]
    m.set_entries(jobs, [Entry("pytom:a", "Other", lambda: None)], cli, QMenu("CLI", m))
    m.popup(QPoint(0, 0))
    settle(qtbot)
    resized = Resized(m)
    keys = ["c", "cl", "c", "", "tool_1", "zzz", ""]
    for text in keys:
        m.search.setText(text)
        settle(qtbot, 10)
    assert resized.n <= len(keys)
    m.search.setText("tool_2")
    settle(qtbot, 10)
    assert [a.text() for a in m.matches()] == ["relion_tool_2"] + [f"relion_tool_{i}" for i in range(20, 29)]
    assert m.height() == m.sizeHint().height()  # the window as QMenu would have made it


# ---------------------------------------------------------------------------- the tree's Edit (ui/graph_edit.py)

def _edit_window(qtbot, tmp_path, spa_copy):
    w = MainWindow(spa_copy, poll_s=1000, settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(w)
    w.resize(1400, 850)
    w.show()
    w.load_now()
    w.views.setCurrentWidget(w.graph)
    w.graph.editor.start()
    settle(qtbot, 100)
    return w


def _empty_point(g):
    """A point of the view on no card and no link (a box starts there)."""
    from qtpy.QtCore import QPoint
    vp = g.viewport()
    for y in range(10, vp.height() - 10, 15):
        for x in range(10, vp.width() // 2, 15):
            if g.itemAt(x, y) is None:
                return QPoint(x, y)
    raise AssertionError("no empty space in view")


def test_tree_edit_drag_paints_the_cards_moved_not_the_view(qtbot, tmp_path, spa_copy, monkeypatch):
    from qtpy.QtCore import QPoint, Qt
    from qtpy.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Discard)
    w = _edit_window(qtbot, tmp_path, spa_copy)
    g = w.graph
    vp = g.viewport()
    full = vp.width() * vp.height()
    card = g.nodes["Refine3D/job011/"]
    g.centerOn(card)
    settle(qtbot)
    painted = Painted(vp)
    start = g.mapFromScene(card.pos())
    qtbot.mousePress(vp, Qt.LeftButton, Qt.NoModifier, start)
    frames = 12
    for i in range(1, frames + 1):
        qtbot.mouseMove(vp, start + QPoint(i * 6, i * 4))
        qtbot.wait(45)  # longer than a frame: every move is drawn
    scale2 = g.transform().m11() ** 2
    card_px = card.sceneBoundingRect().width() * card.sceneBoundingRect().height() * scale2
    boxes = sum(e.boundingRect().width() * e.boundingRect().height() for e in g.edges_of(card.name)) * scale2
    assert painted.events >= frames // 2
    # the card (where it was and is) and strips along its links: not the view, not the links' boxes
    assert painted.px / painted.events < 2.5 * card_px + 0.5 * boxes < 0.25 * full
    painted.reset()
    qtbot.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, start + QPoint(frames * 6, frames * 4))
    settle(qtbot)
    assert painted.px < card_px  # dropped where it is drawn already
    painted.reset()
    g.editor.undo()  # back: that card and its links again, not every link of the tree
    settle(qtbot)
    assert 0 < painted.px < 0.25 * full


def test_tree_edit_selection_paints_strips_of_links_not_their_boxes(qtbot, tmp_path, spa_copy, monkeypatch):
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Discard)
    w = _edit_window(qtbot, tmp_path, spa_copy)
    g = w.graph
    vp = g.viewport()
    a, b = g.nodes["Refine3D/job011/"], g.nodes["Extract/job005/"]
    g.centerOn(a)
    settle(qtbot)
    qtbot.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, g.mapFromScene(a.pos()))
    settle(qtbot)
    painted = Painted(vp)
    g.centerOn(a)  # (no scroll: it is centred already)
    qtbot.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, g.mapFromScene(b.pos()))
    settle(qtbot)
    scale2 = g.transform().m11() ** 2
    cards = sum(c.sceneBoundingRect().width() * c.sceneBoundingRect().height() for c in (a, b)) * scale2
    boxes = sum(e.boundingRect().width() * e.boundingRect().height()
                for c in (a, b) for e in g.edges_of(c.name)) * scale2
    assert w.current == b.name
    assert painted.px < cards + 0.5 * boxes  # the two cards, and strips along their links


def test_tree_edit_box_paints_its_outline_not_its_inside(qtbot, tmp_path, spa_copy, monkeypatch):
    from qtpy.QtCore import QPoint, Qt
    from qtpy.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Discard)
    w = _edit_window(qtbot, tmp_path, spa_copy)
    g = w.graph
    vp = g.viewport()
    g.scene().clearSelection()
    origin = _empty_point(g)
    end = QPoint(vp.width() - 20, vp.height() - 20)
    painted = Painted(vp)
    qtbot.mousePress(vp, Qt.LeftButton, Qt.NoModifier, origin)
    steps = 10
    for i in range(1, steps + 1):
        qtbot.mouseMove(vp, origin + (end - origin) * i / steps)
        qtbot.wait(45)
    qtbot.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, end)
    settle(qtbot)
    box = abs(end.x() - origin.x()) * abs(end.y() - origin.y())
    selected = g.selected_cards()
    assert len(selected) > 3 and w.current in {c.name for c in selected}  # cards in the box, one of them shown
    cards = sum(c.sceneBoundingRect().width() * c.sceneBoundingRect().height() for c in selected) * g.transform().m11() ** 2
    assert painted.px < 2 * cards + 0.1 * box * steps  # the cards it selects and its outline, not its inside each time


def test_tree_edit_drawing_only_strips_leaves_nothing_behind(qtbot, tmp_path, spa_copy, monkeypatch):
    """What the drags, the drop and Undo draw again (strips, cards) is all that changed: the view is as a full
    drawing of it."""
    from qtpy.QtCore import QPoint, Qt
    from qtpy.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Discard)
    w = _edit_window(qtbot, tmp_path, spa_copy)
    g = w.graph
    vp = g.viewport()
    card = g.nodes["Refine3D/job011/"]
    g.centerOn(card)
    settle(qtbot)

    def as_drawn_whole(what):
        shown = vp.grab().toImage()
        vp.update()
        settle(qtbot, 40)
        assert shown == vp.grab().toImage(), f"left behind after {what}"

    start = g.mapFromScene(card.pos())
    qtbot.mousePress(vp, Qt.LeftButton, Qt.NoModifier, start)
    settle(qtbot)
    as_drawn_whole("the press")
    for i in range(1, 7):
        qtbot.mouseMove(vp, start + QPoint(i * 40, i * 12))  # far: its children end up above it
        qtbot.wait(45)
        as_drawn_whole(f"move {i}")
    qtbot.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, start + QPoint(240, 72))
    settle(qtbot)
    as_drawn_whole("the drop")
    g.editor.undo()
    settle(qtbot)
    as_drawn_whole("undo")
