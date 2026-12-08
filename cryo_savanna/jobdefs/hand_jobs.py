# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""The defocus handedness of aligned tilt series as a job ("Additional external jobs"): rlnTomoHand from
CTFFIND fits of patches of the tilted images.

Like the AreTomo3 job (jobdefs/aretomo_jobs.py), a RELION External job (relion.external, tomo): the executable
is "python3 .cryo-savanna/hand_runner.py hand" (a copy of cryo_savanna/hand_runner.py in the project, with the
runner_common.py whose helpers it uses), every option of the form goes to External's "Additional arguments"
as ``--key value``, and the form reads them back from there. The input tilt-series set also goes in an
External input field, so the job hangs under the job it reads from. CTFFIND is a program the runner starts
(its executable, after the job's environment modules).
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from cryo_savanna import hand_runner as H
from cryo_savanna.env.relion_env import RelionEnv
from cryo_savanna.jobdefs import runner_files
from cryo_savanna.jobdefs.model import Group, JobDefs, OptionDef, Row, Tab
from cryo_savanna.jobdefs.pytom_jobs import EXTERNAL, PytomVariant, _o, _yn, add_running_tab, decode
from cryo_savanna.project.jobstar import JobStar
from cryo_savanna.project.pipeline import Pipeline

RUNNER = str(Path(H.__file__).resolve())
RUNNER_IN_PROJECT = ".cryo-savanna/hand_runner.py"
HAND = H.HAND
TITLES = {HAND: "Defocus handedness"}
DESCRIPTIONS = {
    HAND: "The defocus handedness (rlnTomoHand) of aligned RELION 5 tilt series: CTFFIND fits the defocus of "
          "patches of the tilted images, and its change with depth in the alignment's geometry gives the sign; "
          "writes the tilt-series set with rlnTomoHand set",
}
MENU_TEXT = {HAND: "Defocus handedness (rlnTomoHand) from CTF patches"}
MAIN_INPUTS = {HAND: "in_tiltseries"}
SHARED = ("cuda_module", "ctffind_exe")  # taken from the project's last such job


def default_exe() -> str:
    return os.environ.get("RELION_CTFFIND_EXECUTABLE", "ctffind")


def hand_options() -> tuple[list[OptionDef], list[Tab], dict[int, Group]]:
    opts = [
        # Input
        _o("in_tiltseries", "Input aligned tilt series:", "", "A RELION 5 tilt-series set with an alignment: "
           "the aligned_tilt_series.star of an alignment job (AreTomo3, IMOD, RELION's), or a tomograms.star. "
           "The defocus handedness belongs to an alignment: measure it on the one the particles will use. The "
           "tilts' own defocus (rlnDefocusU, from CtfFind) narrows CTFFIND's search when it is there.",
           kind="inputnode", node_type="TomogramGroupMetadata.star.relion",
           pattern="Tilt-series set STAR file (*.star)"),
        _o("tomo_names", "Only these tilt series:", "", "rlnTomoName of the tilt series to measure from, "
           "separated by spaces. Empty: all of them. The others are not measured; they get the common hand too."),
        _o("n_fit", "Tilt series to fit:", str(H.DEFAULT_N_FIT), "How many tilt series are measured, spread "
           "over the set (or over those named above); 0: all of them. One microscope and one alignment program "
           "give one hand, so every tilt series of the output gets the hand most of them have (those without a "
           "clear estimate, or not measured, too). A majority needs at least two tilt series with a clear "
           "estimate of one sign, and more of it than of the other; without one, the tilt series keep their "
           "rlnTomoHand and the job says to measure more. An odd number avoids a tie. A larger number keeps the "
           "tilt series a smaller one took, so a continue with more fits only the new ones."),
        _o("min_tilt", "Use tilts beyond (°):", "15", "Only tilts whose nominal tilt angle is at least this "
           "(either sign): near zero tilt the defocus hardly changes across the image."),
        _o("patch_grid", "Patches per row:", str(H.DEFAULT_GRID), "How many square patches cut the shorter side "
           "of each tilted image; the longer side gets as many of the same size as fit (a 4096 × 5760 image with "
           "4: 4 × 5 patches of 1024 px). The patches tile the image whatever its binning: fewer and larger "
           "patches give CTFFIND more signal each, more give more points to fit."),
        _o("patch_size", "Patch size (px):", "", "Empty: the shorter side of the image divided by the patches "
           "per row. A size here (tilt-series pixels, at most the shorter side) overrides it; the patches are "
           "then spread from edge to edge, overlapping or with gaps."),
        _yn("fit_slant", "Fit the specimen slant?", "Yes", "Also fit the specimen plane's slant in the tomogram "
            "(a lamella not levelled, e.g. without AreTomo3's -TiltCor 1). It is kept only when it fits the "
            "defocus clearly better. No: the specimen is flat in the tomogram."),
        _o("accept_res", "Use patches fit to (Å):", "15", "Patches whose CTF fit reaches no finer than this "
           "(CTFFIND's resolution) are left out, as are fits at the edge of the defocus search."),
        # CTFFIND
        _o("box", "Amplitude spectrum size (px):", "512", "CTFFIND's box (at most the patch size: smaller patches get a box "
           "of their size)."),
        _o("res_min", "Lowest resolution (Å):", "30", "CTFFIND's minimum resolution."),
        _o("res_max", "Highest resolution (Å):", "8", "CTFFIND's maximum resolution (low-dose patches of tilted "
           "images seldom show finer Thon rings)."),
        _o("df_window", "Search around each tilt's defocus (± Å):", "10000", "When the tilts have a defocus "
           "(rlnDefocusU/V), CTFFIND searches this far either side of it."),
        _o("df_range", "Defocus range without a CTF (Å):", "5000 50000", "Minimum and maximum defocus CTFFIND "
           "searches for tilts without a defocus in the input."),
        _o("df_step", "Defocus search step (Å):", "100", "CTFFIND's defocus step."),
        _o("d_ast", "Expected astigmatism (Å):", "500", "CTFFIND's astigmatism restraint."),
        _yn("slow_search", "Slower, more exhaustive search?", "No", "CTFFIND's exhaustive search."),
        # Compute
        _yn("skip_done", "Skip patches already fitted?", "Yes", "When the job runs again (continue), patches "
            "with a CTFFIND result are not fitted again (unless the patch or CTFFIND settings changed: then all "
            "of that tilt series)."),
        _o("ctffind_exe", "CTFFIND executable:", "", "CTFFIND 4.1 or 5 (a name on the job's PATH, or a path). "
           "The default is $RELION_CTFFIND_EXECUTABLE, else 'ctffind'."),
        _o("cuda_module", "Modules:", "", "Environment module(s) loaded with 'module load' before CTFFIND runs "
           "(several separated by spaces). Empty: nothing is loaded."),
    ]
    tabs = [
        Tab("Input", (Row(("in_tiltseries",)), Row(("tomo_names",)), Row(("n_fit",)), Row(("min_tilt",)), Row(("patch_grid",)),
                      Row(("patch_size",)), Row(("fit_slant",)), Row(("accept_res",)))),
        Tab("CTFFIND", tuple(Row((k,)) for k in ("box", "res_min", "res_max", "df_window", "df_range", "df_step",
                                                  "d_ast", "slow_search"))),
        Tab("Compute", tuple(Row((k,)) for k in ("skip_done", "ctffind_exe", "cuda_module"))),
    ]
    return opts, tabs, {}


class HandVariant(PytomVariant):
    """The defocus handedness form: a PytomVariant (an own form written to an External job.star) with this
    runner."""


def runner_command(kind: str = HAND) -> str:
    return f"python3 {RUNNER_IN_PROJECT} {kind}"


def hand_kind(fn_exe: str) -> str | None:
    """hand for an External executable made by runner_command, else None."""
    parts = fn_exe.split()
    if len(parts) >= 2 and parts[-1] in H.MODES and \
            any(Path(p.strip("'\"")).name == "hand_runner.py" for p in parts[:-1]):
        return parts[-1]
    return None


def hand_kind_of(js: JobStar) -> str | None:
    return hand_kind(js.options.get("fn_exe", "")) if js.type_label == EXTERNAL else None


def hand_main_input(js: JobStar) -> str | None:
    """The tilt-series set a defocus handedness job works on (its main input field), else None."""
    kind = hand_kind_of(js)
    if kind is None:
        return None
    own, _ = decode(js.options.get("other_args", ""))
    value = own.get(MAIN_INPUTS[kind], "").strip()
    while value.startswith("./"):
        value = value[2:]
    return value or None


def install_runner(project_dir: str | os.PathLike) -> Path:
    """Put this cryo-savanna's hand_runner.py and the runner_common.py it imports into the project."""
    return runner_files.install_runner(project_dir, RUNNER, RUNNER_IN_PROJECT)


class HandCatalog:
    """The defocus handedness form, built once per RELION environment (its queue settings)."""

    def __init__(self, defs: JobDefs, env: RelionEnv):
        self.defs, self.env = defs, env
        self._cache: dict[str, HandVariant] = {}

    def variant(self, kind: str = HAND) -> HandVariant:
        if kind not in self._cache:
            self._cache[kind] = self._build(kind)
        return self._cache[kind]

    def _build(self, kind: str) -> HandVariant:
        external = self.defs.variant(EXTERNAL, True)
        ext = external.resolved_options(self.env)
        own, tabs, groups = hand_options()
        options = {o.key: o for o in own}
        options["ctffind_exe"] = replace(options["ctffind_exe"], default=default_exe())
        options["nr_threads"] = replace(ext["nr_threads"], help=(
            "CTFFIND processes at the same time (one tilt image each), and the CPU threads to reserve on the "
            "queue (XXXthreadsXXX)."))
        tabs, groups = add_running_tab(options, tabs, groups, ext)
        return HandVariant(key=f"hand:{kind}", label=EXTERNAL, proc_id=external.proc_id,
                           dirname=external.dirname, is_tomo=True, options=options, tabs=tabs, groups=groups,
                           kind=kind, program=TITLES[kind], description=DESCRIPTIONS[kind],
                           own_keys=tuple(o.key for o in own), external=external, env=self.env,
                           fn_exe=runner_command(kind))


def last_settings(project_dir: Path, pipeline: Pipeline | None, jobs: list[str] | None = None) -> dict[str, str]:
    """Modules and CTFFIND executable of the newest such job in the project. ``jobs``: the project's defocus
    handedness jobs, when the caller knows them (only those are read)."""
    if pipeline is None:
        return {}
    for name, pr in reversed(list(pipeline.processes.items())):
        if pr.type_label != EXTERNAL or (jobs is not None and name not in jobs):
            continue
        try:
            js = JobStar.read(Path(project_dir) / name / "job.star")
        except (OSError, ValueError, KeyError):
            continue
        if hand_kind_of(js) is None:
            continue
        own, _ = decode(js.options.get("other_args", ""))
        return {k: own[k] for k in SHARED if k in own}
    return {}


def newest_input(pipeline: Pipeline) -> dict[str, str]:
    """The newest aligned tilt-series set (or tomogram set) of the pipeline, as the form's input."""
    for name in reversed(list(pipeline.nodes)):
        n = pipeline.nodes[name]
        if n.producer and n.kind == "TomogramGroupMetadata" and \
                (name.endswith("aligned_tilt_series.star") or name.endswith("tomograms.star")):
            return {"in_tiltseries": name}
    return {}


def expected_outputs(js: JobStar, job: str, pipeline: Pipeline | None = None) -> list[tuple[str, str]]:
    """What a defocus handedness job always writes when it succeeds (hand_runner.write_outputs): its input set,
    under the input's name, with rlnTomoHand (the other sets of the input's directory come when the job ends)."""
    star = hand_main_input(js)
    out = [(H.output_star(job, star), H.NODE_TILT_SERIES)] if star else []
    return [(p.replace(os.sep, "/"), t) for p, t in out]
