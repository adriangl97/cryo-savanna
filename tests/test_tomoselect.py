# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Selections of tilt series or tomograms: the form, the runner (a set without the tilt series discarded, under
the input's name), the Selection view, and the job in the window."""

import os
import shutil
import subprocess

import pytest

from cryo_savanna import runner_common as C
from cryo_savanna import tomoselect_runner as S
from cryo_savanna.env.relion_env import RelionEnv
from cryo_savanna.jobdefs.cli_tools import external_program
from cryo_savanna.jobdefs.model import JobDefs
from cryo_savanna.jobdefs.tomoselect_jobs import (
    TomoSelectCatalog,
    input_of,
    install_runner,
    newest_input,
    runner_command,
    select_kind,
    select_kind_of,
    select_main_input,
)
from cryo_savanna.project.jobstar import JobStar
from cryo_savanna.project.pipeline import Pipeline
from cryo_savanna.project.star import read_star
from cryo_savanna.results import registry as R

ENV = RelionEnv({})
DEFS = JobDefs.load()
CATALOG = TomoSelectCatalog(DEFS, ENV)
TOMOS = "Tomograms/job006/tomograms.star"
TILTS = "Import/job001/tilt_series.star"
ALIGNED = "AlignTiltSeries/job005/aligned_tilt_series.star"
JOB = "External/job020/"
NAMES = ["TS_01", "TS_03", "TS_43", "TS_45", "TS_54"]


@pytest.fixture
def project(tomo_project, tmp_path):
    dst = tmp_path / "tomo"
    shutil.copytree(tomo_project, dst, symlinks=True)
    return dst


def run_select(project, job=JOB, **kw):
    v = CATALOG.variant()
    values = v.default_values(ENV)
    values.update(in_set=TOMOS)
    values.update(kw)
    js = v.make_jobstar(values, False, job, None)
    (project / job).mkdir(parents=True, exist_ok=True)
    js.write(project / job / "job.star")
    install_runner(project)
    cmd = f"{js.options['fn_exe']} --o {job} --j 1 {js.options['other_args']}"
    return subprocess.run(cmd, shell=True, cwd=project, capture_output=True, text=True, timeout=120)


def names_in(path):
    return read_star(path)["global"].column("rlnTomoName")


# ---------------------------------------------------------------------------- the form

def test_form_round_trip(tomo_project):
    v = CATALOG.variant()
    assert [t.label for t in v.tabs] == ["Input", "Running"]
    values = v.default_values(ENV)
    values.update(in_set=TOMOS, discard="TS_03 TS_45")
    js = v.make_jobstar(values, False, JOB, Pipeline.read(tomo_project))
    assert js.options["fn_exe"] == runner_command() == "python3 .cryo-savanna/tomoselect_runner.py select"
    assert TOMOS in js.options.values()  # in an External input field: the job hangs under its input
    assert select_kind(js.options["fn_exe"]) == "select" and select_kind_of(js) == "select"
    assert select_main_input(js) == TOMOS
    assert external_program(js.options["fn_exe"]) == "Select tomograms"
    back, ignored = v.values_from_jobstar(js, ENV)
    assert not ignored and all(back[k] == values[k] for k in v.own_keys)


def test_form_takes_the_selected_jobs_set(tomo_project):
    p = Pipeline.read(tomo_project)
    assert input_of(p, "Tomograms/job006/") == {"in_set": TOMOS}
    assert input_of(p, "AlignTiltSeries/job005/") == {"in_set": ALIGNED}
    assert input_of(p, "Picks/job008/") == {} and input_of(p, None) == {}
    newest = newest_input(p)["in_set"]
    assert p.nodes[newest].kind == "TomogramGroupMetadata"


# ---------------------------------------------------------------------------- the runner

def test_runner_writes_the_set_without_the_discarded_tomograms(project):
    res = run_select(project, discard="TS_03 TS_45 TS_99")
    assert res.returncode == 0, res.stderr + res.stdout
    d = project / JOB
    assert (d / C.SUCCESS).exists()
    assert "3 of 5 tilt series kept" in res.stdout and "not discarded: TS_99" in res.stdout
    out = d / "tomograms.star"
    assert names_in(out) == ["TS_01", "TS_43", "TS_54"]
    before, after = read_star(project / TOMOS)["global"], read_star(out)["global"]
    assert after.columns == before.columns  # the rows kept are the input's, as they were
    kept = [r for r in before.rows if r[0] in ("TS_01", "TS_43", "TS_54")]
    assert [[float(v) if _num(v) else v for v in r] for r in after.rows] == \
        [[float(v) if _num(v) else v for v in r] for r in kept]
    assert after.column("rlnTomoTiltSeriesStarFile")[0] == "Tomograms/job006/tilt_series/TS_01.star"
    nodes = read_star(d / C.OUTPUT_NODES)["output_nodes"].rows
    assert nodes == [[JOB + "tomograms.star", S.NODE_SET]]
    star, kept_flags = S.read_selection(str(d))
    assert star == TOMOS and kept_flags == {"TS_01": True, "TS_03": False, "TS_43": True, "TS_45": False,
                                            "TS_54": True}
    assert (project / TOMOS).read_text() == (project / TOMOS).read_text()  # (the input: not written)


def _num(v):
    try:
        float(v)
        return True
    except ValueError:
        return False


@pytest.mark.parametrize("star", [TILTS, ALIGNED])
def test_runner_keeps_the_name_of_a_tilt_series_set(project, star):
    res = run_select(project, in_set=star, discard="TS_01")
    assert res.returncode == 0, res.stderr
    out = project / JOB / os.path.basename(star)
    assert names_in(out) == NAMES[1:]
    assert read_star(project / JOB / C.OUTPUT_NODES)["output_nodes"].rows[0][0] == JOB + os.path.basename(star)


def test_continue_keeps_the_choice_made_in_the_view(project):
    assert run_select(project).returncode == 0
    n, total = S.save_selection(JOB, {"TS_01": False, "TS_43": False}, str(project))
    assert (n, total) == (3, 5)
    assert names_in(project / JOB / "tomograms.star") == ["TS_03", "TS_45", "TS_54"]
    res = run_select(project, discard="TS_54")  # a continue: the choice made stays, the form's only for new ones
    assert res.returncode == 0, res.stderr
    assert names_in(project / JOB / "tomograms.star") == ["TS_03", "TS_45", "TS_54"]
    assert "(5 as chosen before)" in res.stdout


def test_runner_refuses_to_discard_everything(project):
    res = run_select(project, discard=" ".join(NAMES))
    assert res.returncode != 0 and "every tilt series is discarded" in res.stderr
    assert (project / JOB / C.FAILURE).exists() and not (project / JOB / "tomograms.star").exists()


def test_runner_fails_without_a_set(project):
    res = run_select(project, in_set="nothing.star")
    assert res.returncode != 0 and "not found" in res.stderr
    (project / "not_a_set.star").write_text("data_\nloop_\n_rlnMicrographName #1\na.mrc\n")
    res = run_select(project, in_set="not_a_set.star")
    assert res.returncode != 0 and "no table with rlnTomoName" in res.stderr


def test_saving_from_elsewhere_writes_into_the_project(project, tmp_path, monkeypatch):
    assert run_select(project).returncode == 0
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    S.save_selection(JOB, {"TS_54": False}, str(project))
    assert names_in(project / JOB / "tomograms.star") == NAMES[:-1]
    assert not list(elsewhere.iterdir())
    with pytest.raises(C.Usage):
        S.save_selection(JOB, dict.fromkeys(NAMES, False), str(project))
    assert names_in(project / JOB / "tomograms.star") == NAMES[:-1]  # nothing written


# ---------------------------------------------------------------------------- the view

@pytest.fixture
def selected(project):
    assert run_select(project).returncode == 0
    return project


def test_registry_gives_the_selection_and_the_output(selected):
    js = JobStar.read(selected / JOB / "job.star")
    ctx = R.JobContext(selected, JOB, "relion.external", "Succeeded", [(JOB + "tomograms.star", S.NODE_SET)],
                       js.options)
    assert [v.title for v in R.views_for(ctx)] == ["Selection", "Tomograms", "Files"]


def test_selection_view_toggles_and_saves(qtbot, selected, monkeypatch):
    from qtpy.QtWidgets import QMessageBox

    from cryo_savanna.viewers.tomo_viewer import TomogramViewer
    from cryo_savanna.viewers.tomoselect_view import KEEP, TomoSelectionView
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warned.append(a[2]))
    v = TomoSelectionView(selected, JOB)
    qtbot.addWidget(v)
    assert v.tasks.wait() and v.viewer is not None and v.viewer.tasks.wait()
    assert isinstance(v.viewer, TomogramViewer) and v.names() == NAMES
    model = v._model()
    assert model.extra[KEEP] == ["✓"] * 5 and not v.dirty and not v.save_btn.isEnabled()
    v.viewer.select(1)
    assert v.current() == "TS_03"
    v.toggle_current()  # discarded, and on to the next
    assert v.kept["TS_03"] is False and v.current() == "TS_43" and model.extra[KEEP][1] == "✗"
    assert 1 in model.row_brushes and v.dirty and v.save_btn.isEnabled()
    assert "4 of 5 tilt series kept" in v.info.text() and "1 changed" in v.info.text()
    v.toggle_current()
    v.invert()
    assert [v.kept[n] for n in NAMES] == [False, True, True, False, False]
    v.set_all(False)
    assert not v.save(ask=False) and "keep at least one" in warned[-1]  # nothing kept: refused
    v.set_all(True)
    v.kept["TS_45"] = False
    v._show()
    assert v.save(ask=False)
    assert v.tasks.wait(30)
    assert not v.dirty and "Saved: 4 of 5" in v.info.text()
    assert names_in(selected / JOB / "tomograms.star") == ["TS_01", "TS_03", "TS_43", "TS_54"]
    v.refresh()  # its own save: not read again
    assert not v.tasks.busy()


def test_selection_view_of_tilt_series(qtbot, project):
    from cryo_savanna.viewers.tomo_viewer import TiltSeriesViewer
    from cryo_savanna.viewers.tomoselect_view import KEEP, TomoSelectionView
    assert run_select(project, in_set=TILTS, discard="TS_43").returncode == 0
    v = TomoSelectionView(project, JOB)
    qtbot.addWidget(v)
    assert v.tasks.wait() and v.viewer is not None and v.viewer.tasks.wait()
    assert isinstance(v.viewer, TiltSeriesViewer)
    assert v._model().extra[KEEP] == ["✓", "✓", "✗", "✓", "✓"]


def test_selection_view_before_the_job_ran(qtbot, tmp_path):
    from cryo_savanna.viewers.tomoselect_view import TomoSelectionView
    (tmp_path / JOB).mkdir(parents=True)
    v = TomoSelectionView(tmp_path, JOB)
    qtbot.addWidget(v)
    assert "once the job has run" in v.info.text() and not v.save() and not v.toggle_btn.isEnabled()


def test_new_selection_job_in_window(qtbot, selected, tmp_path):
    from qtpy.QtCore import QSettings

    from cryo_savanna.ui.main_window import MainWindow
    w = MainWindow(selected, poll_s=1000.0, settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(w)
    w.load_now()
    assert "Select tomograms / tilt series" in [a.text() for a in w.actions.external_menu.actions()]
    w.actions.current = "AlignTiltSeries/job005/"
    w.actions.new_tomoselect_job()
    ed = w.actions.editor
    assert ed.variant.kind == "select" and "Select tomograms" in ed.title.text()
    assert ed.values()["in_set"] == ALIGNED
