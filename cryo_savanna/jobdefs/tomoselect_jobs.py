# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""A selection of tilt series or tomograms as a job ("Additional external jobs"): the tilt series not to take
further left out of a RELION 5 set (tilt_series.star, aligned_tilt_series.star, tomograms.star, ...).

Like the tomogram masks (jobdefs/tomomask_jobs.py), a RELION External job (relion.external, tomo): the
executable is "python3 .cryo-savanna/tomoselect_runner.py select" (a copy of cryo_savanna/tomoselect_runner.py
in the project, with the runner_common.py whose helpers it uses), every option of the form goes to External's
"Additional arguments" as ``--key value``, and the form reads them back from there. The input set also goes in
an External input field, so the job hangs under the job it selects from. The job writes the set without the
tilt series named on the form; they are then chosen in the job's Selection view (viewers/tomoselect_view.py).
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from cryo_savanna import tomoselect_runner as S
from cryo_savanna.env.relion_env import RelionEnv
from cryo_savanna.jobdefs import runner_files
from cryo_savanna.jobdefs.model import Group, JobDefs, OptionDef, Row, Tab
from cryo_savanna.jobdefs.pytom_jobs import EXTERNAL, PytomVariant, _o, add_running_tab, decode
from cryo_savanna.project.jobstar import JobStar
from cryo_savanna.project.pipeline import Pipeline

RUNNER = str(Path(S.__file__).resolve())
RUNNER_IN_PROJECT = ".cryo-savanna/tomoselect_runner.py"
SELECT = S.SELECT
TITLES = {SELECT: "Select tomograms"}
DESCRIPTIONS = {
    SELECT: "Leave tilt series or tomograms out of a RELION 5 set (tilt_series.star, aligned_tilt_series.star, "
            "tomograms.star, ...), chosen interactively in the job's Selection view: writes the same set "
            "without them, for the jobs after it",
}
MENU_TEXT = {SELECT: "Select tomograms / tilt series"}
MAIN_INPUTS = {SELECT: "in_set"}


def select_options() -> tuple[list[OptionDef], list[Tab], dict[int, Group]]:
    opts = [
        _o("in_set", "Input tilt series or tomograms:", "", "A RELION 5 tilt-series or tomogram set: Import's "
           "tilt_series.star, MotionCorr's corrected_tilt_series.star, CtfFind's tilt_series_ctf.star, Exclude "
           "tilt images' selected_tilt_series.star, an alignment's aligned_tilt_series.star, or a reconstruction's "
           "(or denoising's) tomograms.star. The job writes the same file, under the same name, without the rows "
           "of the tilt series discarded; the tilt series kept still name the input's per-tilt STAR files and "
           "tomograms.", kind="inputnode", node_type="TomogramGroupMetadata.star.relion",
           pattern="Tilt-series or tomogram set STAR file (*.star)"),
        _o("discard", "Discard from the start:", "", "rlnTomoName of the tilt series to leave out when the job "
           "first runs, separated by spaces. Empty: all are kept. Change the choice afterwards in the job's "
           "Selection view (its Save writes the output again); a continue keeps what was chosen there, and tilt "
           "series new in the input are discarded only if named here."),
    ]
    tabs = [Tab("Input", (Row(("in_set",)), Row(("discard",))))]
    return opts, tabs, {}


class TomoSelectVariant(PytomVariant):
    """The selection form: a PytomVariant (an own form written to an External job.star) with this runner."""


def runner_command(kind: str = SELECT) -> str:
    return f"python3 {RUNNER_IN_PROJECT} {kind}"


def select_kind(fn_exe: str) -> str | None:
    """select for an External executable made by runner_command, else None."""
    parts = fn_exe.split()
    if len(parts) >= 2 and parts[-1] in S.MODES and \
            any(Path(p.strip("'\"")).name == "tomoselect_runner.py" for p in parts[:-1]):
        return parts[-1]
    return None


def select_kind_of(js: JobStar) -> str | None:
    return select_kind(js.options.get("fn_exe", "")) if js.type_label == EXTERNAL else None


def select_main_input(js: JobStar) -> str | None:
    """The set a selection job selects from (its main input field), else None."""
    kind = select_kind_of(js)
    if kind is None:
        return None
    own, _ = decode(js.options.get("other_args", ""))
    value = own.get(MAIN_INPUTS[kind], "").strip()
    while value.startswith("./"):
        value = value[2:]
    return value or None


def install_runner(project_dir: str | os.PathLike) -> Path:
    """Put this cryo-savanna's tomoselect_runner.py and the runner_common.py it imports into the project."""
    return runner_files.install_runner(project_dir, RUNNER, RUNNER_IN_PROJECT)


class TomoSelectCatalog:
    """The selection form, built once per RELION environment (its queue settings)."""

    def __init__(self, defs: JobDefs, env: RelionEnv):
        self.defs, self.env = defs, env
        self._cache: dict[str, TomoSelectVariant] = {}

    def variant(self, kind: str = SELECT) -> TomoSelectVariant:
        if kind not in self._cache:
            self._cache[kind] = self._build(kind)
        return self._cache[kind]

    def _build(self, kind: str) -> TomoSelectVariant:
        external = self.defs.variant(EXTERNAL, True)
        ext = external.resolved_options(self.env)
        own, tabs, groups = select_options()
        options = {o.key: o for o in own}
        options["nr_threads"] = replace(ext["nr_threads"], help=(
            "CPU threads to reserve on the queue (XXXthreadsXXX). The job only writes a STAR file: 1 is enough."))
        tabs, groups = add_running_tab(options, tabs, groups, ext)
        return TomoSelectVariant(key=f"tomoselect:{kind}", label=EXTERNAL, proc_id=external.proc_id,
                                 dirname=external.dirname, is_tomo=True, options=options, tabs=tabs, groups=groups,
                                 kind=kind, program=TITLES[kind], description=DESCRIPTIONS[kind],
                                 own_keys=tuple(o.key for o in own), external=external, env=self.env,
                                 fn_exe=runner_command(kind))


def input_of(pipeline: Pipeline, job: str | None) -> dict[str, str]:
    """The tilt-series or tomogram set of ``job`` (the one selected in the tree), as the form's input; {} when it
    has none. Of several (an AreTomo3 job's aligned_tilt_series.star and tomograms.star), the tomograms."""
    pr = pipeline.processes.get(job or "")
    if pr is None:
        return {}
    sets = [n for n in pr.outputs if n in pipeline.nodes and pipeline.nodes[n].kind == "TomogramGroupMetadata"
            and n.endswith(".star")]
    if not sets:
        return {}
    return {"in_set": next((n for n in sets if n.endswith("tomograms.star")), sets[-1])}


def newest_input(pipeline: Pipeline) -> dict[str, str]:
    """The newest tilt-series or tomogram set of the pipeline, as the form's input."""
    for name in reversed(list(pipeline.nodes)):
        n = pipeline.nodes[name]
        if n.producer and n.kind == "TomogramGroupMetadata" and name.endswith(".star"):
            return {"in_set": name}
    return {}


def expected_outputs(js: JobStar, job: str, pipeline: Pipeline | None = None) -> list[tuple[str, str]]:
    """What a selection writes (tomoselect_runner.run_select): its input set, under the input's name."""
    star = select_main_input(js)
    return [(job + S.output_name(star), S.NODE_SET)] if star else []
