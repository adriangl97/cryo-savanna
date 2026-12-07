# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Workspaces: the project's workspaces.json, the loader and the window."""

import json

import pytest
from qtpy.QtCore import QSettings

from cryo_savanna.project.snapshot import ProjectLoader
from cryo_savanna.project.workspaces import ALL_JOBS, Workspaces, WorkspaceError


def test_workspaces_are_kept_in_the_project_and_shared(tmp_path):
    a, b = Workspaces(tmp_path), Workspaces(tmp_path)
    a.create("Ribosome", ["Refine3D/job011/"])
    b.create("Membrane")  # another window: both kept
    b.add("Membrane", ["Refine3D/job011/", "Class3D/job009/"])  # a job in two workspaces
    assert Workspaces(tmp_path).all() == {"Ribosome": ["Refine3D/job011/"],
                                          "Membrane": ["Class3D/job009/", "Refine3D/job011/"]}  # kept sorted
    assert a.of_job("Refine3D/job011/") == ["Ribosome", "Membrane"]  # read again when the file changes
    a.remove("Membrane", ["Refine3D/job011/"])
    a.rename("Ribosome", "Ribo")
    assert json.loads((tmp_path / ".cryo-savanna" / "workspaces.json").read_text()) == {"workspaces": [
        {"name": "Ribo", "jobs": ["Refine3D/job011/"]}, {"name": "Membrane", "jobs": ["Class3D/job009/"]}]}
    b.delete("Ribo")
    assert a.names() == ["Membrane"]
    (tmp_path / ".cryo-savanna" / "workspaces.json").write_text("{not json")
    assert Workspaces(tmp_path).all() == {}


def test_names_that_cannot_be_used(tmp_path):
    ws = Workspaces(tmp_path)
    ws.create("  Ribosome ")
    assert ws.names() == ["Ribosome"]
    for bad in ("", "   ", "ribosome", ALL_JOBS, ALL_JOBS.upper()):
        with pytest.raises(WorkspaceError):
            ws.create(bad)
    ws.create("Other")
    with pytest.raises(WorkspaceError):
        ws.rename("Other", "RIBOSOME")
    ws.rename("Ribosome", "RIBOSOME")  # its own name in other letters
    with pytest.raises(WorkspaceError):
        ws.add("Gone", ["Import/job001/"])


def test_read_only_changes_last_for_the_session(tmp_path):
    Workspaces(tmp_path).create("Shared", ["Import/job001/"])
    ro = Workspaces(tmp_path, persist=False)
    ro.create("Mine", ["Class2D/job005/"])
    ro.add("Shared", ["Class2D/job005/"])
    Workspaces(tmp_path).create("Later")  # made elsewhere meanwhile: seen too
    assert ro.all() == {"Shared": ["Import/job001/", "Class2D/job005/"], "Later": [], "Mine": ["Class2D/job005/"]}
    assert Workspaces(tmp_path).all() == {"Shared": ["Import/job001/"], "Later": []}


def test_a_workspace_change_is_picked_up_without_reading_the_pipeline_again(spa_copy):
    ws = Workspaces(spa_copy)
    loader = ProjectLoader(spa_copy, workspaces=ws)
    first = loader.refresh()
    assert first.workspaces == () and not any(j.workspaces for j in first.jobs.values())
    assert loader.refresh() is None
    ws.create("Map", ["PostProcess/job013/", "Gone/job099/"])  # a job not in the pipeline (deleted) is kept
    snap = loader.refresh()
    assert snap is not None and snap.pipeline is first.pipeline
    assert snap.workspaces == ("Map",)
    assert snap.workspace_jobs("Map") == {"PostProcess/job013/"}
    assert snap.jobs["PostProcess/job013/"].workspaces == ("Map",)


def test_downstream_jobs(spa_copy):
    snap = ProjectLoader(spa_copy).refresh()
    down = snap.downstream("Refine3D/job011/")
    assert down[0] == "Refine3D/job011/" and "PostProcess/job013/" in down
    assert "Import/job001/" not in down and "Class2D/job018/" not in down
    assert set(snap.downstream("Import/job001/")) == set(snap.jobs)


@pytest.fixture
def window(qtbot, tmp_path):
    from cryo_savanna.ui.main_window import MainWindow

    def make(project):
        w = MainWindow(project, poll_s=1000.0, settings=QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat))
        qtbot.addWidget(w)
        w.load_now()
        return w
    return make


def test_window_shows_one_workspace(window, spa_copy):
    w = window(spa_copy)
    ctl = w.workspaces
    assert ctl.active() is None and ctl.combo.currentText() == ALL_JOBS
    Workspaces(spa_copy).create("Map")
    w.load_now()
    assert ctl.combo.findText("Map") > 0

    w.select_job("PostProcess/job013/")
    ctl._fill_job_menu()
    entry = next(a for a in ctl.job_menu.actions() if a.text() == "Map")
    assert not entry.isChecked()
    entry.trigger()  # Job → Workspaces → Map
    w.load_now()
    assert Workspaces(spa_copy).jobs("Map") == {"PostProcess/job013/"}
    assert w.snapshot.jobs["PostProcess/job013/"].workspaces == ("Map",)

    w.select_job("Class2D/job018/")
    ctl.combo.setCurrentIndex(ctl.combo.findText("Map"))
    ctl.combo.activated.emit(ctl.combo.currentIndex())
    assert ctl.active() == "Map"
    visible = w.tree.visible_jobs()  # its job and the jobs it comes from, greyed
    assert "PostProcess/job013/" in visible and "Import/job001/" in visible and "Class2D/job018/" not in visible
    assert w.tree.proxy.outside("Import/job001/") and not w.tree.proxy.outside("PostProcess/job013/")
    assert w.current == "PostProcess/job013/"  # the one selected was not in it
    assert w.graph.nodes["PostProcess/job013/"].opacity() == 1.0
    assert 0.2 < w.graph.nodes["Import/job001/"].opacity() < 1.0
    assert w.graph.nodes["Class2D/job018/"].opacity() <= 0.2

    w.actions.created.emit(["Class2D/job018/"])  # a job made in this window joins the workspace shown
    w.load_now()
    assert "Class2D/job018/" in w.tree.visible_jobs()

    Workspaces(spa_copy).delete("Map")  # in another window
    w.load_now()
    assert ctl.active() is None and ctl.combo.findText("Map") < 0
    assert len(w.tree.visible_jobs()) == len(w.snapshot.jobs)
    assert all(n.opacity() == 1.0 for n in w.graph.nodes.values())


def test_add_with_downstream_jobs(window, spa_copy):
    w = window(spa_copy)
    Workspaces(spa_copy).create("Refine")
    w.load_now()
    w.select_job("Refine3D/job011/")
    w.workspaces._fill_job_menu()
    add = next(a.menu() for a in w.workspaces.job_menu.actions() if a.text().startswith("Add with downstream"))
    next(a for a in add.actions() if a.text() == "Refine").trigger()
    assert Workspaces(spa_copy).jobs("Refine") == set(w.snapshot.downstream("Refine3D/job011/"))


def test_rename_and_delete_the_workspace_shown(window, spa_copy, monkeypatch):
    from qtpy.QtWidgets import QInputDialog, QMessageBox

    w = window(spa_copy)
    ctl = w.workspaces
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Map", True))
    ctl.new_workspace()  # an empty one is shown at once: new jobs go in it
    assert ctl.active() == "Map" and w.tree.visible_jobs() == []
    ctl.put("Map", ["PostProcess/job013/"], True)
    w.load_now()
    assert "PostProcess/job013/" in w.tree.visible_jobs()

    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Sharpened", True))
    ctl.rename_workspace()
    assert ctl.active() == "Sharpened" and ctl.combo.currentText() == "Sharpened"
    w.load_now()
    assert "PostProcess/job013/" in w.tree.visible_jobs()

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    ctl.delete_workspace()
    assert ctl.active() is None and Workspaces(spa_copy).names() == []
    assert len(w.tree.visible_jobs()) == len(w.snapshot.jobs)
