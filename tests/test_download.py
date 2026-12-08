# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Copy download command (ui/download.py): the command from the Preferences template, in the Files tab and the
job menus."""

import os

import pytest

from cryo_savanna.ui import download as D


@pytest.fixture(autouse=True)
def fixed_host(monkeypatch):
    monkeypatch.setattr(D, "detected_user", lambda: "me")
    monkeypatch.setattr(D, "detected_host", lambda: "login1")
    D.set_template("")
    yield
    D.set_template("")


def test_default_template(tmp_path):
    f = tmp_path / "a.star"
    f.write_text("")
    assert D.command([f]) == f"rsync -avP me@login1:{os.path.realpath(f)} ."


def test_several_paths_repeat_the_word_with_the_path(tmp_path):
    a, b = tmp_path / "a b.mrc", tmp_path / "c"
    assert D.command([a, b], "scp -r cluster:{path} ~/Downloads/") == \
        f"scp -r cluster:'{os.path.realpath(a)}' cluster:{os.path.realpath(b)} ~/Downloads/"
    # no {path}: the paths at the end; other braces as written
    assert D.command([b], "echo {x}") == f"echo {{x}} {os.path.realpath(b)}"


def test_links_are_followed(tmp_path):
    real = tmp_path / "movies" / "m.tiff"
    real.parent.mkdir()
    real.write_text("")
    (tmp_path / "link.tiff").symlink_to(real)
    assert D.command([tmp_path / "link.tiff"], "{path}") == os.path.realpath(real)


def test_preference_sets_the_template(tmp_path):
    from qtpy.QtCore import QSettings

    from cryo_savanna.ui.preferences import apply_environment
    s = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    s.setValue("download_template", " rsync -av mybox:{path} . ")
    apply_environment(s)
    assert D.template() == "rsync -av mybox:{path} ."
    s.setValue("download_template", "")
    apply_environment(s)
    assert D.template() == D.DEFAULT_TEMPLATE


def test_files_tab_copies_the_selection(qtbot, tmp_path):
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication

    from cryo_savanna.viewers.views import FilesView
    job = tmp_path / "Refine3D" / "job010"
    (job / "sub").mkdir(parents=True)
    for name in ("run.out", "run_data.star", "sub/x.mrc"):
        (job / name).write_text("")
    D.set_template("scp {path} .")
    v = FilesView(tmp_path, "Refine3D/job010/")
    qtbot.addWidget(v)
    assert v.tasks.wait()
    items = {it.text(0): it for it in v.tree.findItems("*", Qt.MatchWildcard | Qt.MatchRecursive)}
    # nothing selected: the job's folder
    assert v.copy_download_command() == f"scp {os.path.realpath(job)} ."
    assert QApplication.clipboard().text() == f"scp {os.path.realpath(job)} ."
    for name in ("run.out", "sub/", "x.mrc"):
        items[name].setSelected(True)
    # the folder's own file comes with it
    assert v.selected_paths() == [str(job / "run.out"), str(job / "sub")]
    assert v.copy_download_command() == f"scp {os.path.realpath(job / 'run.out')} {os.path.realpath(job / 'sub')} ."


def test_job_menu_copies_the_jobs_folder(qtbot, tomo_project, tmp_path):
    from qtpy.QtCore import QSettings
    from qtpy.QtWidgets import QApplication

    from cryo_savanna.ui.main_window import MainWindow
    w = MainWindow(tomo_project, poll_s=1000.0, settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(w)
    w.load_now()
    assert w.actions.act_download in w.actions.job_menu.actions()
    w.actions.current = "Tomograms/job006/"
    w.actions.update_state()
    assert w.actions.act_download.isEnabled()
    w.actions.act_download.trigger()
    expected = f"rsync -avP me@login1:{os.path.realpath(tomo_project / 'Tomograms/job006')} ."
    assert QApplication.clipboard().text() == expected
    assert "Copied to the clipboard" in w.statusBar().currentMessage()
