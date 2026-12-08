# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Copy download command (ui/download.py): the command from the Preferences template, in the Files tab and the
job menus."""

import os
import shlex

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


def test_paths_are_quoted_for_where_the_template_puts_them(tmp_path):
    p = os.path.realpath(tmp_path / "a b'c$d")
    assert D.command([p], "scp h:{path} .") == "scp h:" + shlex.quote(p) + " ."
    assert D.command([p], 'scp "h:{path}" .') == 'scp "h:' + p.replace("$", "\\$") + '" .'
    assert D.command([p], "scp 'h:{path}' .") == "scp 'h:" + p.replace("'", "'\"'\"'") + "' ."
    import subprocess
    for tmpl in ("h:{path}", '"h:{path}"', "'h:{path}'"):  # what a real shell makes of it
        out = subprocess.run(["/bin/sh", "-c", "printf '%s' " + D.command([p], tmpl)], capture_output=True, text=True)
        assert out.stdout == "h:" + p


def test_unsafe_paths_are_told_before_they_are_copied(tmp_path, monkeypatch, qtbot):
    from qtpy.QtWidgets import QApplication
    safe, spaced, command = tmp_path / "TS_01.mrc", tmp_path / "my file.mrc", tmp_path / "x$(rm -rf ~).mrc"
    assert D.unsafe_paths([safe]) == []
    assert D.unsafe_paths([safe, spaced]) == [os.path.realpath(spaced)]
    assert "run part of the name as a command" not in D.warning(D.unsafe_paths([spaced]))
    assert "run part of the name as a command" in D.warning(D.unsafe_paths([command]))
    asked = []
    monkeypatch.setattr(D, "confirm", lambda parent, text: asked.append(text) or False)
    QApplication.clipboard().setText("before")
    assert D.copy_command([spaced]) is None and asked
    assert QApplication.clipboard().text() == "before"  # cancelled: nothing copied
    monkeypatch.setattr(D, "confirm", lambda parent, text: True)
    assert D.copy_command([spaced]) == D.command([spaced])
    asked.clear()
    monkeypatch.setattr(D, "confirm", lambda parent, text: asked.append(text) or False)
    assert D.copy_command([safe]) is not None and not asked  # safe paths: no question
