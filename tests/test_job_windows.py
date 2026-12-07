# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""A job's overview in a window of its own (double-click), and jobs dragged onto the job editor's input fields."""

import pytest

pytest.importorskip("qtpy")
pytest.importorskip("pytestqt")

from qtpy.QtCore import QMimeData, QPointF, QSettings, Qt  # noqa: E402
from qtpy.QtGui import QDropEvent  # noqa: E402

from cryo_savanna.env.relion_env import RelionEnv  # noqa: E402
from cryo_savanna.jobdefs.flags import FlagSource  # noqa: E402
from cryo_savanna.ui import preferences as P  # noqa: E402
from cryo_savanna.ui.job_drag import JOB_MIME, dragged_job, job_mime  # noqa: E402
from cryo_savanna.ui.job_editor import DropTarget, pattern_globs  # noqa: E402
from cryo_savanna.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture
def window(qtbot, tmp_path):
    made = []

    def make(project, **settings):
        s = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
        for k, v in settings.items():
            s.setValue(k, v)
        w = MainWindow(project, poll_s=1000.0, env=RelionEnv({}), flag_source=FlagSource(which=lambda p: None),
                       settings=s)
        qtbot.addWidget(w)
        w.load_now()
        made.append(w)
        return w
    yield make
    for w in made:  # deleted, not only closed: windows left behind slow down the tests after these
        w.close()
        w.deleteLater()
    qtbot.wait(10)


def double_click_row(w, job):
    w.tree.select_job(job)
    w.tree.doubleClicked.emit(w.tree.currentIndex())


def test_double_click_opens_one_window_per_job(window, spa_project):
    w = window(spa_project)
    assert w.job_view == "window" and w.right.isHidden()  # the default: the list and tree take the whole width
    double_click_row(w, "PostProcess/job013/")
    jw = w.job_windows["PostProcess/job013/"]
    assert jw.isWindow() and jw.isVisible()
    assert "Refine3D/job011/run_half1_class001_unfil.mrc" in jw.info.overview.toPlainText()
    assert jw.logs.views["run.out"].toPlainText().startswith("Running PostProcess/job013/")
    assert "PostProcess/job013" in jw.windowTitle()
    w.select_job("Import/job001/")  # the window keeps its job
    assert jw.info._job == "PostProcess/job013/"
    double_click_row(w, "PostProcess/job013/")  # the same window, not a second one
    assert list(w.job_windows) == ["PostProcess/job013/"]
    w.graph.job_activated.emit("MaskCreate/job012/")  # a card double-clicked
    assert set(w.job_windows) == {"PostProcess/job013/", "MaskCreate/job012/"}
    jw.info.job_link.emit("Refine3D/job011/")  # a link in a job's window: that job's window
    assert "Refine3D/job011/" in w.job_windows and w.current == "Refine3D/job011/"
    jw.close()
    assert "PostProcess/job013/" not in w.job_windows
    w.act_job_window.trigger()  # Ctrl+Return: the selected job
    assert w.job_windows["Refine3D/job011/"].isVisible()


def test_job_windows_follow_the_project(window, spa_copy):
    w = window(spa_copy)
    jw = w.open_job_window("Class2D/job018/")
    held = {"Class2D/job018/": None}
    w.actions.runs.emit(held)
    assert jw.info.held is held
    w._show_queue(w.queue_state)
    assert jw.info.queue is w.queue_state
    w.load_now()
    assert jw.info._job == "Class2D/job018/" and not jw.gone
    w.open_project(spa_copy)  # another project (here the same again): the windows of the one before close
    assert not w.job_windows


def test_docked_overview_is_kept_as_a_preference(window, spa_project, monkeypatch):
    w = window(spa_project, job_view="docked")
    assert w.job_view == "docked" and not w.right.isHidden()
    double_click_row(w, "PostProcess/job013/")
    assert not w.job_windows  # the panel on the right shows the selected job
    assert w.info._job == "PostProcess/job013/"

    def fake_exec(dlg):
        dlg.job_view.setCurrentIndex(dlg.job_view.findData("window"))
        dlg.accept()
        return P.PreferencesDialog.Accepted
    monkeypatch.setattr(P.PreferencesDialog, "exec", fake_exec)
    w.show_preferences()
    assert P.setting(w.settings, "job_view") == "window" and w.right.isHidden()
    double_click_row(w, "PostProcess/job013/")
    assert list(w.job_windows) == ["PostProcess/job013/"]


def test_job_drag_carries_only_the_job():
    mime = job_mime("Refine3D/job011/")
    assert mime.hasFormat(JOB_MIME) and not mime.hasText()  # no field takes it as text
    assert dragged_job(mime) == "Refine3D/job011/"
    assert dragged_job(QMimeData()) is None
    assert pattern_globs("Maps (*.{mrc,map})") == ["*.mrc", "*.map"]
    assert pattern_globs("Input file (*)") == []


def test_dropped_job_fills_the_field_it_fits(window, spa_project, monkeypatch):
    w = window(spa_project)
    a = w.actions
    assert a.editor_place == "docked"
    w.select_job("Class3D/job009/")
    a.clone_job()
    e = a.editor
    assert e.variant.key.startswith("relion.class3d") and a.editor_shown()
    assert e.drop_choices("fn_img", "Refine3D/job011/") == [("Refine3D/job011/run_data.star",
                                                             "ParticleGroupMetadata.star.relion.refine3d")]
    assert e.drop_choices("fn_img", "MaskCreate/job012/") == []  # no particles there
    assert e.drop_choices("fn_ref", "Class3D/job009/")  # its four maps

    # while a job is dragged, the fields it fits are tinted
    w._on_job_drag("Refine3D/job011/")
    assert e.widgets["fn_img"]._mark == DropTarget.TINT and e.widgets["fn_mask"]._mark == 0.0
    w._on_job_drag(None)
    assert e.widgets["fn_img"]._mark == 0.0

    assert e.drop_job("fn_img", "Refine3D/job011/")  # one output fits: taken as it is
    assert e.values()["fn_img"] == "Refine3D/job011/run_data.star"
    assert "Refine3D/job011/" in w.tree.inputs  # marked in the list as one of the editor's inputs

    asked = []
    monkeypatch.setattr(type(e), "choose_output",
                        lambda self, key, choices, pos: asked.append(choices) or choices[2][0])
    assert e.drop_job("fn_ref", "Class3D/job009/")  # four maps: the one chosen from the menu
    assert len(asked[0]) == 4 and e.values()["fn_ref"] == "Class3D/job009/run_it025_class003.mrc"
    monkeypatch.setattr(type(e), "choose_output", lambda self, key, choices, pos: None)
    assert not e.drop_job("fn_ref", "Class3D/job009/")  # the menu closed: nothing changes
    assert e.values()["fn_ref"] == "Class3D/job009/run_it025_class003.mrc"
    assert not e.drop_job("fn_mask", "Refine3D/job011/")


def test_drop_event_on_a_field(window, spa_project, qtbot):
    w = window(spa_project)
    w.select_job("Class3D/job009/")
    w.actions.clone_job()
    field = w.actions.editor.widgets["fn_img"]
    mime = job_mime("Extract/job005/")  # kept: the event does not own it
    ev = QDropEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    field.dropEvent(ev)
    assert ev.isAccepted() and field.value() == "Extract/job005/particles.star"
    mime2 = job_mime("MaskCreate/job012/")
    ev = QDropEvent(QPointF(5, 5), Qt.CopyAction, mime2, Qt.LeftButton, Qt.NoModifier)
    ev.setAccepted(False)
    field.dropEvent(ev)
    assert not ev.isAccepted() and field.value() == "Extract/job005/particles.star"


def test_viewers_in_a_job_window(window, spa_project, qtbot):
    w = window(spa_project)
    jw = w.open_job_window("MotionCorr/job002/")
    qtbot.waitExposed(jw)
    v = jw.info.show_view("Micrographs")
    qtbot.waitUntil(lambda: v.isVisible(), timeout=3000)
    assert w.info.current_view() is None  # the hidden panel of the main window builds none
    jw.info.pop_out()
    assert len(jw.info.windows) == 1
    w.close()  # the jobs' windows close with the main window
    assert not w.job_windows and not jw.isVisible()
