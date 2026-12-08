# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""The outputs of cryo-savanna's own External jobs, declared when they are added (jobdefs/external_jobs.py:
expected_outputs; project/pipeliner.py), so that a job scheduled after one can take them before it ran."""

import os
import shutil
import time

import pytest

from cryo_savanna import aretomo_runner as A
from cryo_savanna import mask_runner as MR
from cryo_savanna import missalign_runner as MA
from cryo_savanna import pytom_runner as P
from cryo_savanna import runner_common as C
from cryo_savanna import tomoselect_runner as S
from cryo_savanna.env.relion_env import RelionEnv
from cryo_savanna.jobdefs import external_jobs as X
from cryo_savanna.jobdefs.flags import FlagSource
from cryo_savanna.jobdefs.model import JobDefs
from cryo_savanna.project.pipeline import Pipeline
from cryo_savanna.project.star import read_star, write_star

ENV, DEFS = RelionEnv({}), JobDefs.load()
FORMS = X.Forms(DEFS, ENV, FlagSource(which=lambda program: None))  # the bundled --help texts
JOB = "External/job020/"
TOMOS = "Tomograms/job006/tomograms.star"


def jobstar(family, kind, pipeline=None, job=JOB, **values):
    v = FORMS.variant(family, kind)
    return v.make_jobstar({**v.default_values(ENV), **values}, False, job, pipeline)


def declared(family, kind, pipeline=None, **values):
    return X.expected_outputs(jobstar(family, kind, pipeline, **values), JOB, pipeline)


def test_every_family_declares_what_it_always_writes():
    assert all(f.outputs is not None for f in X.FAMILIES)
    assert declared(X.TOMOSELECT, "select", in_set=TOMOS) == [(JOB + "tomograms.star", S.NODE_SET)]
    assert declared(X.TOMOSELECT, "select", in_set="AlignTiltSeries/job005/aligned_tilt_series.star") == \
        [(JOB + "aligned_tilt_series.star", S.NODE_SET)]
    assert declared(X.TOMOMASK, "masks", in_tomograms=TOMOS) == [(JOB + MR.LIST, MR.NODE_LIST)]
    assert declared(X.HAND, "hand", in_tiltseries="AlignTiltSeries/job005/aligned_tilt_series.star") == \
        [(JOB + "aligned_tilt_series.star", "TomogramGroupMetadata.star.relion.tomo.handedness")]
    assert [n for n, _ in declared(X.MEMBRAIN, "segment", in_tomograms=TOMOS)] == \
        [JOB + "tomograms.star", JOB + "membrain_seg.star"]
    assert declared(X.CSPARC, "csparc2star") == [(JOB + "particles.star", "ParticleGroupMetadata.star.relion")]
    assert [n for n, _ in declared(X.SPLIT, "zero_weights", in_job="Refine3D/job012")] == \
        [JOB + "accepted_particles.star", JOB + "rejected_particles.star"]
    # AreTomo3: aligning and reconstructing, or reconstructing with the input's alignment, or aligning only
    aligns = declared(X.ARETOMO, "align", alignment=A.ALIGN_ARETOMO, do_recon="Yes")
    assert aligns == [(JOB + A.ALIGNED, A.NODE_ALIGNED), (JOB + A.TOMOGRAMS, A.NODE_TOMOGRAMS),
                      (JOB + A.SUMMARY, A.NODE_SUMMARY)]
    assert [n for n, _ in declared(X.ARETOMO, "align", alignment=A.ALIGN_INPUT, do_recon="Yes")] == \
        [JOB + A.TOMOGRAMS, JOB + A.SUMMARY]
    assert [n for n, _ in declared(X.ARETOMO, "align", alignment=A.ALIGN_ARETOMO, do_recon="No")] == \
        [JOB + A.ALIGNED, JOB + A.SUMMARY]
    # pytom: the template and mask it prepares, and the extraction's files when it extracts
    full = dict(declared(X.PYTOM, "match", in_tomograms=TOMOS, do_prep_template="Yes", mask_source=P.MASK_CREATE,
                         do_extract="Yes"))
    assert full == {JOB + P.SUMMARY: P.NODE_SUMMARY, JOB + "template.mrc": P.NODE_TEMPLATE,
                    JOB + "mask.mrc": P.NODE_MASK, JOB + P.PARTICLES: P.NODE_PARTICLES,
                    JOB + P.OPTIMISATION_SET: P.NODE_OPTIMISATION, JOB + P.CANDIDATES: P.NODE_CANDIDATES,
                    JOB + P.THRESHOLDS: P.NODE_THRESHOLDS}
    bare = declared(X.PYTOM, "match", in_tomograms=TOMOS, do_prep_template="No", mask_source=P.MASK_FILE,
                    do_prep_mask="No", do_extract="No")
    assert bare == [(JOB + P.SUMMARY, P.NODE_SUMMARY)]
    # miss-alignment: a train job's models; the aligned set from RELION tilt series only
    train = [n for n, _ in declared(X.MISSALIGN, "train", input_kind=MA.RELION_INPUT)]
    assert train == [JOB + MA.OUT_SET, JOB + MA.MODELS, JOB + MA.SUMMARY]
    assert [n for n, _ in declared(X.MISSALIGN, "infer", input_kind=MA.WARP_INPUT)] == [JOB + MA.SUMMARY]
    # any other job: nothing
    other = DEFS.variant("relion.external").new_jobstar(ENV)
    other.options["fn_exe"] = "/opt/tools/my_script.sh"
    assert X.expected_outputs(other, JOB) == []


def test_cli_tools_declare_the_files_they_are_told_to_write(tomo_project):
    p = Pipeline.read(tomo_project)
    handler = declared(X.CLI, "relion_image_handler", p, **{"--i": "Refine3D/job010/run_class001.mrc",
                                                           "--o": "flipped.mrc"})
    assert handler == [(JOB + "flipped.mrc", "DensityMap.mrc")]
    # a STAR file: the kind of the STAR input the job takes
    star = declared(X.CLI, "relion_star_handler", p, **{"--i": TOMOS, "--o": "selected.star"})
    assert star == [(JOB + "selected.star", "TomogramGroupMetadata.star.relion")]
    # an output with a folder of its own, or none given: nothing declared (what it writes comes when it ends)
    assert declared(X.CLI, "relion_image_handler", p, **{"--i": "a.mrc", "--o": "elsewhere/b.mrc"}) == []


@pytest.mark.parametrize("family, kind, values, runner", [
    (X.TOMOSELECT, "select", {"in_set": TOMOS, "discard": "TS_03"}, "tomoselect_runner.py"),
    (X.TOMOMASK, "masks", {"in_tomograms": TOMOS}, "mask_runner.py"),
])
def test_declared_outputs_are_what_the_runner_lists(tomo_project, tmp_path, family, kind, values, runner):
    """Run as RELION runs it: what the job lists in RELION_OUTPUT_NODES.star when it ends has what was declared,
    under the same node types."""
    import subprocess
    project = tmp_path / "tomo"
    shutil.copytree(tomo_project, project, symlinks=True)
    js = jobstar(family, kind, **values)
    (project / JOB).mkdir(parents=True)
    X.install_runner(js, project)
    r = subprocess.run(f"{js.options['fn_exe']} --o {JOB} --j 1 {js.options['other_args']}", shell=True,
                       cwd=project, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    listed = {tuple(row) for row in read_star(project / JOB / C.OUTPUT_NODES)["output_nodes"].rows}
    assert set(X.expected_outputs(js, JOB)) <= listed


# ---------------------------------------------------------------------------- through the pipeliner

def _fake_pipeliner(project, tmp_path):
    from cryo_savanna.project.pipeliner import Pipeliner
    from tests.fixtures.fake_pipeliner import install
    install(tmp_path / "bin")
    environ = dict(os.environ, PATH=f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    return Pipeliner(project, exe=str(tmp_path / "bin/relion_pipeliner"), environ=environ)


def _wait(project, jobs, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        p = Pipeline.read(project)
        if all(p.processes[j].status in ("Succeeded", "Failed", "Aborted") for j in jobs):
            return p
        time.sleep(0.2)
    raise AssertionError({j: Pipeline.read(project).processes[j].status for j in jobs})


def test_a_job_scheduled_on_a_scheduled_jobs_output_waits_for_it(tomo_project, tmp_path, monkeypatch):
    monkeypatch.setenv("CRYO_SAVANNA_POLL_S", "0.05")
    project = tmp_path / "tomo"
    shutil.copytree(tomo_project, project, symlinks=True)
    pl = _fake_pipeliner(project, tmp_path)
    p = Pipeline.read(project)
    guess = f"External/job{p.job_counter:03d}/"
    first = pl.add_job(jobstar(X.TOMOSELECT, "select", p, guess, in_set=TOMOS, discard="TS_01")).job
    out = first + "tomograms.star"
    p = Pipeline.read(project)
    assert p.processes[first].status == "Scheduled" and out in p.processes[first].outputs
    assert p.nodes[out].producer == first and p.nodes[out].type_label == S.NODE_SET
    assert not (project / out).exists()
    assert (project / ".Nodes" / "TomogramGroupMetadata" / out).exists()  # as RELION's for scheduled jobs
    # the next job takes it as its input: it hangs under the first, and runs after it
    nxt = f"External/job{p.job_counter:03d}/"
    second = pl.add_job(jobstar(X.TOMOSELECT, "select", p, nxt, in_set=out, discard="TS_03")).job
    p = Pipeline.read(project)
    assert out in p.processes[second].inputs and second in p.nodes[out].consumers
    pl.run([first, second])
    p = _wait(project, [first, second])
    assert p.processes[first].status == p.processes[second].status == "Succeeded"
    assert read_star(project / second / "tomograms.star")["global"].column("rlnTomoName") == \
        ["TS_43", "TS_45", "TS_54"]
    assert p.processes[first].outputs.count(out) == 1  # declared once, not again from RELION_OUTPUT_NODES.star


def test_declaring_keeps_nodes_already_there(tmp_path):
    from cryo_savanna.project.ops import PipelineOps
    from cryo_savanna.project.pipeline import Node, Process
    p = Pipeline(job_counter=3)
    p.processes["External/job001/"] = Process("External/job001/", "None", "relion.external", "Scheduled")
    p.processes["External/job002/"] = Process("External/job002/", "None", "relion.external", "Succeeded",
                                              outputs=["External/job002/a.star"])
    p.nodes["External/job002/a.star"] = Node("External/job002/a.star", "ProcessData.star", producer="External/job002/")
    write_star(tmp_path / "default_pipeline.star", p.to_blocks(), atomic=False)
    ops = PipelineOps(tmp_path)
    added = ops.declare_outputs("External/job001/", [("External/job001/b.star", "ProcessData.star"),
                                                     ("External/job002/a.star", "ProcessData.star")])
    assert added == ["External/job001/b.star"]
    q = Pipeline.read(tmp_path)
    assert q.processes["External/job001/"].outputs == ["External/job001/b.star"]
    assert q.nodes["External/job002/a.star"].producer == "External/job002/"
