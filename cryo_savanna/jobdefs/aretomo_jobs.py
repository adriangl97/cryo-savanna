# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""AreTomo3 as a job ("Additional external jobs"): tilt-series alignment and tomogram reconstruction.

Like the pytom jobs (jobdefs/pytom_jobs.py), a RELION External job (relion.external, tomo): the executable
is "python3 .cryo-savanna/aretomo_runner.py align" (a copy of cryo_savanna/aretomo_runner.py in the project,
with the runner_common.py whose helpers it uses, put there before such a job is added or run), every option
of the form goes to External's "Additional arguments" as ``--key value``, and the form reads them back
from there (clone, continue, overwrite). The input tilt-series set also goes in an External input field,
so the job hangs under the job it reads from.

AreTomo3 itself is a program the runner starts (its executable, after the job's environment modules).

The alignment thickness (-AlignZ) can be another for some tilt series (option tomo_align_z, which the
Tomograms view of the job sets: ``read_align_z`` / ``save_align_z``); a continue of the job aligns again
only the tilt series whose thickness is not the one they were aligned with. The rotation of the tilt axis by
180° (-Cmd 4: options rotate_axis, tomo_rotate_axis) works the same way: a continue rotates (or turns back)
only the tilt series whose rotation is not the one wanted, without aligning them again.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from cryo_savanna import aretomo_runner as A
from cryo_savanna.env.relion_env import RelionEnv
from cryo_savanna.jobdefs import runner_files
from cryo_savanna.jobdefs.model import Group, JobDefs, OptionDef, Row, Tab
from cryo_savanna.jobdefs.pytom_jobs import (
    CUDA_ENV_VAR,
    EXTERNAL,
    PytomVariant,
    _o,
    _radio,
    _warmed_cuda_module,
    _yn,
    add_running_tab,
    decode,
    encode,
)
from cryo_savanna.project.jobstar import JobStar
from cryo_savanna.project.pipeline import Pipeline

RUNNER = str(Path(A.__file__).resolve())
RUNNER_IN_PROJECT = ".cryo-savanna/aretomo_runner.py"
ALIGN = A.ALIGN
TITLES = {ALIGN: "AreTomo3 alignment and reconstruction"}
DESCRIPTIONS = {
    ALIGN: "Tilt-series alignment and tomogram reconstruction of RELION 5 tilt series with AreTomo3 (CTF "
           "estimation, global and local alignment, CTF correction, SART or WBP), on one or more GPUs; the "
           "alignment goes back into RELION's tilt-series STAR files",
}
MENU_TEXT = {ALIGN: "AreTomo3: align and reconstruct tilt series"}
EXE_ENV_VAR = "CRYO_SAVANNA_ARETOMO3"  # default AreTomo3 executable
MAIN_INPUTS = {ALIGN: "in_tiltseries"}
SHARED = ("cuda_module", "aretomo_exe")  # taken from the project's last AreTomo3 job


def default_exe() -> str:
    return os.environ.get(EXE_ENV_VAR, "AreTomo3")


def align_options() -> tuple[list[OptionDef], list[Tab], dict[int, Group]]:
    opts = [
        # Input
        _o("in_tiltseries", "Input tilt series:", "", "A RELION 5 tilt-series set: the tilt_series.star of "
           "MotionCorr, CtfFind or Exclude tilt images (motion-corrected images, rlnMicrographName), or of an "
           "alignment job to reconstruct with its alignment. The images of each tilt series are stacked, "
           "sorted by tilt angle, with their tilt angles, acquisition order and dose "
           "(rlnMicrographPreExposure), for AreTomo3.", kind="inputnode",
           node_type="TomogramGroupMetadata.star.relion", pattern="Tilt-series set STAR file (*.star)"),
        _o("tomo_names", "Only these tilt series:", "", "rlnTomoName of the tilt series to process, separated by "
           "spaces. Empty: all of them."),
        _o("angpix", "Tilt-series pixel size (Å):", "", "Pixel size of the motion-corrected images. Empty: "
           "rlnTomoTiltSeriesPixelSize, else the MRC header of the images."),
        _yn("do_halves", "Odd/even tomograms?", "No", "Also reconstruct tomograms from the odd and even frames "
            "(rlnMicrographNameEven/Odd: MotionCorr's 'Save images for denoising?'), as "
            "rlnTomoReconstructedTomogramHalf1/2 for denoising (-SplitSum 1)."),
        _yn("keep_stacks", "Keep the tilt-series stacks?", "No", "The stacks AreTomo3 reads "
            "(inputs/<name>/<name>.mrc: every image of a tilt series, as float32) are deleted once the tilt series "
            "is done. They are made again when needed."),
        # Alignment
        _radio("alignment", "Alignment:", (A.ALIGN_ARETOMO, A.ALIGN_INPUT), A.ALIGN_ARETOMO,
               "Align with AreTomo3 (-Cmd 1: CTF estimation, alignment, reconstruction), writing its alignment "
               "into aligned_tilt_series.star as RELION's own AreTomo wrapper does (rlnTomoYTilt, rlnTomoZRot, "
               "rlnTomoX/YShiftAngst), so that RELION's Reconstruct tomograms can use it. Or only reconstruct "
               "(-Cmd 2) with the alignment of the input (an alignment job's tilt series, e.g. an earlier "
               "AreTomo3 job, whose local alignment is kept, or RELION's IMOD alignment) and its CTF values."),
        _radio("tilt_axis_mode", "Tilt axis:", (A.AXIS_REFINE, A.AXIS_FIXED, A.AXIS_SEARCH), A.AXIS_REFINE,
               "Start from the nominal tilt axis (rlnTomoNominalTiltAxisAngle, or the angle below) and refine "
               "it (-TiltAxis a), keep it (-TiltAxis a -1), or let AreTomo3 search all angles."),
        _o("tilt_axis", "Tilt axis angle (°):", "", "Empty: rlnTomoNominalTiltAxisAngle of the tilt series."),
        _o("align_z", "Alignment thickness (px):", "", "Height of the volume used for the alignment, in pixels "
           "of the tilt series (-AlignZ). Empty: the sample thickness AreTomo3 measures."),
        _o("tomo_align_z", "Alignment thickness of some tilt series:", "", "Another alignment thickness for "
           "some tilt series, as <rlnTomoName>=<px> separated by spaces (e.g. TS_01=1200; 0: measured by "
           "AreTomo3); the Tomograms view sets it. When the job is continued, only the tilt series whose "
           "alignment thickness changed are aligned and reconstructed again."),
        _o("at_patch", "Local alignment patches (x y):", "", "Patches for local alignment (-AtPatch), e.g. 4 4. "
           "Empty: global alignment only."),
        _radio("tilt_cor", "Tilt angle offset:", tuple(A.TILTCOR), next(iter(A.TILTCOR)),
               "-TiltCor: measure the offset of the tilt angles and use it in the alignment only (0, AreTomo3's "
               "default), also to level the tomogram (1), or neither (-1). Do not use 1 for tomograms to pick "
               "particles in (template matching): the levelling is not in the alignment written for RELION, so "
               "the picks are off in z (more so away from the tilt axis) when RELION extracts subtomograms."),
        _o("tilt_offset", "Tilt angle offset (°):", "", "Use this offset instead of the measured one (the "
           "second value of -TiltCor). Empty: measured."),
        _o("dark_tol", "Dark image tolerance:", "0.7", "-DarkTol, 0 to 1: higher is stricter. Tilts AreTomo3 "
           "finds dark are left out of the aligned tilt series."),
        _radio("ctf_to_star", "AreTomo3's CTF in the tilt series:", (A.CTF_IF_NONE, A.CTF_ALWAYS, A.CTF_NEVER),
               A.CTF_IF_NONE, "AreTomo3 estimates the CTF of every tilt. Write its defocus (rlnDefocusU/V/Angle, "
               "rlnCtfMaxResolution, rlnCtfFigureOfMerit) into the aligned tilt series when the input has none "
               "(before CtfFind), always, or never."),
        _o("ext_phase", "Phase shift and search range (°):", "", "For a phase plate (-ExtPhase), e.g. 90 30. "
           "Empty: none."),
        # Reconstruction
        _yn("do_recon", "Reconstruct tomograms?", "Yes", "No: only align the tilt series (CTF estimation and "
            "alignment, -VolZ 0), writing aligned_tilt_series.star but no tomograms (no tomograms.star), e.g. "
            "to reconstruct them with RELION's Reconstruct tomograms. Needs 'Align with AreTomo3'."),
        _o("at_bin", "Binning:", "4", "Binning of the tomogram relative to the tilt series (-AtBin). Up to three "
           "numbers: the second and third give further tomograms (_2ND_Vol: WBP, _3RD_Vol: SART) in "
           "aretomo/<name>/; tomograms.star lists the first."),
        _o("vol_z", "Tomogram thickness (px):", "", "In pixels of the tilt series (-VolZ, before binning). Empty: "
           "the measured sample thickness plus the extra thickness below (-VolZ -1). Needed to reconstruct "
           "with an alignment that is not AreTomo3's."),
        _o("ext_z", "Extra thickness (px):", "300", "Added to the measured thickness (-ExtZ), in pixels of the "
           "tilt series."),
        _radio("recon_method", "Reconstruction:", (A.RECON_SART, A.RECON_WBP), A.RECON_SART,
               "SART (AreTomo3's default) or weighted back-projection (-Wbp 1; often preferred for template "
               "matching and subtomogram averaging)."),
        _o("sart", "SART iterations, projections per subset:", "", "-Sart. Empty: AreTomo3's (20 3)."),
        _radio("corr_ctf", "CTF correction:", tuple(A.CORR_CTF), next(iter(A.CORR_CTF)),
               "-CorrCTF, with AreTomo3's CTF (or the input's, when only reconstructing)."),
        _o("recon_range", "Tilt range (°):", "", "Only tilts in this range are reconstructed (-ReconRange), e.g. "
           "-50 50. Empty: all."),
        _radio("flip_vol", "Tomogram layout:", tuple(A.FLIP_VOL), next(iter(A.FLIP_VOL)),
               "Both write the tomograms with z as the slowest axis, as RELION's are. -FlipVol 1 (what "
               "AreTomo3's examples use) flips AreTomo3's xzy volume: the tomograms are oriented as RELION's "
               "reconstructions of the aligned tilt series. -FlipVol 2 rotates it instead, keeping AreTomo3's "
               "hand: the tomograms are flipped in z relative to RELION's. Do not use 2 for tomograms to pick "
               "particles in (template matching): the picks land at the wrong depth when RELION extracts "
               "subtomograms."),
        _yn("flip_int", "Invert contrast?", "No", "Make the density white (-FlipInt 1)."),
        _yn("rotate_axis", "Rotate the tilt axis by 180°?", "No", "For tilt series whose tomograms (or "
            "subtomogram averages) have the wrong hand: AreTomo3 -Cmd 4 (AreTomo3 2.0.10 or later) turns the tilt "
            "axis of the alignment by 180° and reconstructs again. The rotated alignment goes into "
            "aligned_tilt_series.star (rlnTomoZRot), AreTomo3's _CTF.txt (defocus handedness 1) and the tomograms "
            "(odd/even and further binnings too). When AreTomo3 aligns, it aligns first without a tomogram, then "
            "rotates. To correct a job already done, set this (or the tilt series below) and continue it: only "
            "the rotation and the reconstruction run, without aligning or estimating the CTF again. Or make a job "
            "with 'Use the alignment of the input' on the aligned_tilt_series.star of the earlier job."),
        _o("tomo_rotate_axis", "Rotate the tilt axis of some tilt series:", "", "Another setting for some tilt "
           "series, as <rlnTomoName>=1 (rotate) or <rlnTomoName>=0 (do not), separated by spaces (e.g. TS_01=1 "
           "TS_07=1); the Tomograms view sets it. When the job is continued, only the tilt series whose rotation "
           "changed are rotated (or turned back) and reconstructed again."),
        _yn("flip_hand", "Also flip rlnTomoHand?", "No", "Multiply rlnTomoHand (RELION's defocus handedness) by -1 "
            "in the tilt series whose tilt axis is rotated. To measure it on the rotated alignment instead, run "
            "'Defocus handedness (rlnTomoHand) from CTF patches' on this job's aligned_tilt_series.star."),
        _o("aretomo_args", "More AreTomo3 arguments:", "", "Added to its command line, e.g. -OutImod 1."),
        # Compute
        _o("gpu_ids", "GPUs to use:", "0", "GPU ids separated by colons, as in RELION, e.g. 0:1:2:3: one tilt series "
           "per GPU at a time. Empty: every GPU the job sees (CUDA_VISIBLE_DEVICES, nvidia-smi). On a cluster, ids "
           "count from 0 among the GPUs the queue gave the job; ask for them in the submission script."),
        _o("per_gpu", "Tilt series per GPU:", "1", "AreTomo3 processes run on each GPU at the same time (more "
           "than one can keep a GPU busy while the other reads or writes files; needs the GPU memory)."),
        _yn("skip_done", "Skip tilt series already done?", "Yes", "When the job runs again (continue), tilt "
            "series with an alignment and a tomogram are not processed again: after a failure only the rest run."),
        _o("aretomo_exe", "AreTomo3 executable:", "", f"The AreTomo3 program (a name on the job's PATH, or a "
           f"path). The default comes from ${EXE_ENV_VAR}, else 'AreTomo3'."),
        _o("cuda_module", "Modules:", "", "Environment module(s) loaded with 'module load' before AreTomo3 runs "
           "(e.g. cuda/12.4, or AreTomo3's own module; several separated by spaces). Empty: nothing is loaded. "
           "The default is the CUDA module loaded where cryo-savanna runs, else the default CUDA module of "
           f"'module avail' (${CUDA_ENV_VAR} overrides it)."),
    ]
    tabs = [
        Tab("Input", (Row(("in_tiltseries",)), Row(("tomo_names",)), Row(("angpix",)), Row(("do_halves",), group=3),
                      Row(("keep_stacks",)))),
        Tab("Alignment", (
            Row(("alignment",)), Row(("tilt_axis_mode",), group=1), Row(("tilt_axis",), group=1),
            Row(("align_z",), group=1), Row(("tomo_align_z",), group=1), Row(("at_patch",), group=1), Row(("tilt_cor",), group=1),
            Row(("tilt_offset",), group=1), Row(("dark_tol",), group=1), Row(("ctf_to_star",), group=1),
            Row(("ext_phase",), group=1))),
        Tab("Reconstruction", (
            Row(("do_recon",)), Row(("at_bin",), group=3), Row(("vol_z",), group=3), Row(("ext_z",), group=3),
            Row(("recon_method",), group=3), Row(("sart",), group=2), Row(("corr_ctf",), group=3),
            Row(("recon_range",), group=3), Row(("flip_vol",), group=3), Row(("flip_int",), group=3),
            Row(("rotate_axis",), group=3), Row(("tomo_rotate_axis",), group=3), Row(("flip_hand",), group=3),
            Row(("aretomo_args",)))),
        Tab("Compute", tuple(Row((k,)) for k in ("gpu_ids", "per_gpu", "skip_done", "aretomo_exe", "cuda_module"))),
    ]
    groups = {1: Group(1, None, "alignment", A.ALIGN_ARETOMO), 2: Group(2, 3, "recon_method", A.RECON_SART),
              3: Group(3, None, "do_recon")}
    return opts, tabs, groups


class AretomoVariant(PytomVariant):
    """The AreTomo3 form: a PytomVariant (an own form written to an External job.star) with this runner."""


def runner_command(kind: str) -> str:
    return f"python3 {RUNNER_IN_PROJECT} {kind}"


def aretomo_kind(fn_exe: str) -> str | None:
    """align for an External executable made by runner_command, else None."""
    parts = fn_exe.split()
    if len(parts) >= 2 and parts[-1] in A.MODES and \
            any(Path(p.strip("'\"")).name == "aretomo_runner.py" for p in parts[:-1]):
        return parts[-1]
    return None


def aretomo_kind_of(js: JobStar) -> str | None:
    return aretomo_kind(js.options.get("fn_exe", "")) if js.type_label == EXTERNAL else None


def aretomo_main_input(js: JobStar) -> str | None:
    """The tilt-series set an AreTomo3 job works on (its main input field), else None."""
    kind = aretomo_kind_of(js)
    if kind is None:
        return None
    own, _ = decode(js.options.get("other_args", ""))
    value = own.get(MAIN_INPUTS[kind], "").strip()
    while value.startswith("./"):
        value = value[2:]
    return value or None


def install_runner(project_dir: str | os.PathLike) -> Path:
    """Put this cryo-savanna's aretomo_runner.py and the runner_common.py it imports into the project."""
    return runner_files.install_runner(project_dir, RUNNER, RUNNER_IN_PROJECT)


class AretomoCatalog:
    """The AreTomo3 form, built once per RELION environment (its queue settings and RELION_QSUB_EXTRA fields)."""

    def __init__(self, defs: JobDefs, env: RelionEnv):
        self.defs, self.env = defs, env
        self._cache: dict[str, AretomoVariant] = {}

    def variant(self, kind: str) -> AretomoVariant:
        if kind not in self._cache:
            self._cache[kind] = self._build(kind)
        return self._cache[kind]

    def _build(self, kind: str) -> AretomoVariant:
        external = self.defs.variant(EXTERNAL, True)
        ext = external.resolved_options(self.env)
        own, tabs, groups = align_options()
        options = {o.key: o for o in own}
        options["aretomo_exe"] = replace(options["aretomo_exe"], default=default_exe())
        options["cuda_module"] = replace(options["cuda_module"], default=_warmed_cuda_module())
        options["nr_threads"] = replace(ext["nr_threads"], help=(
            "CPU threads to reserve on the queue (XXXthreadsXXX in the submission script). AreTomo3 runs on "
            "the GPUs; making the stacks uses one CPU per tilt series being processed."))
        tabs, groups = add_running_tab(options, tabs, groups, ext)
        return AretomoVariant(key=f"aretomo:{kind}", label=EXTERNAL, proc_id=external.proc_id,
                              dirname=external.dirname, is_tomo=True, options=options, tabs=tabs, groups=groups,
                              kind=kind, program=TITLES[kind], description=DESCRIPTIONS[kind],
                              own_keys=tuple(o.key for o in own), external=external, env=self.env,
                              fn_exe=runner_command(kind))


def last_settings(project_dir: Path, pipeline: Pipeline | None, jobs: list[str] | None = None) -> dict[str, str]:
    """Modules and AreTomo3 executable of the newest AreTomo3 job in the project, so they need typing only
    once. ``jobs``: the project's AreTomo3 jobs, when the caller knows them (only those are read)."""
    if pipeline is None:
        return {}
    for name, pr in reversed(list(pipeline.processes.items())):
        if pr.type_label != EXTERNAL or (jobs is not None and name not in jobs):
            continue
        try:
            js = JobStar.read(Path(project_dir) / name / "job.star")
        except (OSError, ValueError, KeyError):
            continue
        if aretomo_kind_of(js) is None:
            continue
        own, _ = decode(js.options.get("other_args", ""))
        return {k: own[k] for k in SHARED if k in own}
    return {}


def newest_input(pipeline: Pipeline) -> dict[str, str]:
    """The newest tilt-series set (not a tomogram set) of the pipeline, as the form's input."""
    for name in reversed(list(pipeline.nodes)):
        n = pipeline.nodes[name]
        if n.producer and n.kind == "TomogramGroupMetadata" and not name.endswith("tomograms.star"):
            return {"in_tiltseries": name}
    return {}


# ---------------------------------------------------------------------------- alignment thickness per tilt series

@dataclass
class AlignZSettings:
    """The alignment thickness (-AlignZ, tilt-series px; 0: none, AreTomo3 measures it) of the tilt series of
    an AreTomo3 job: ``job_z`` and ``per_series`` are the job's options (job.star: what a continue uses),
    ``used`` what each tilt series done was aligned with (aretomo3.star), ``measured`` the sample thickness
    AreTomo3 found (Å), ``axis`` the tilt axis angle of each one's alignment (°). ``use_input``: the job only reconstructs (no alignment, no thickness to change).
    The rotation of the tilt axis by 180° (-Cmd 4) likewise: ``job_rot`` and ``rot_per_series`` the job's
    options, ``rot_used`` whether each tilt series done is rotated; ``recon``: the job reconstructs (needed
    to rotate)."""
    job_z: int
    per_series: dict[str, int]
    used: dict[str, int | None] = field(default_factory=dict)
    measured: dict[str, float] = field(default_factory=dict)
    use_input: bool = False
    job_rot: bool = False
    rot_per_series: dict[str, bool] = field(default_factory=dict)
    rot_used: dict[str, bool] = field(default_factory=dict)
    recon: bool = True
    axis: dict[str, float] = field(default_factory=dict)  # the tilt axis angle of the alignment (°, AreTomo3's)

    def wanted(self, name: str) -> int:
        return self.per_series.get(name, self.job_z)

    def to_align(self, names) -> list[str]:
        """The tilt series done that a continue of the job aligns again for these settings."""
        return [n for n in names if n in self.used and self.used[n] != self.wanted(n)]

    def rotation_wanted(self, name: str) -> bool:
        return self.rot_per_series.get(name, self.job_rot)

    def to_rotate(self, names) -> list[str]:
        """The tilt series done (and not aligned again) that a continue of the job rotates, or turns back."""
        again = set(self.to_align(names))
        return [n for n in names if n in self.rot_used and n not in again
                and self.rot_used[n] != self.rotation_wanted(n)]


def _options(project_dir: Path, job: str) -> tuple[JobStar, dict[str, str], list[str]]:
    js = JobStar.read(Path(project_dir) / job / "job.star")
    own, other = decode(js.options.get("other_args", ""))
    return js, own, other


def _job_z(own: dict[str, str]) -> int:
    try:
        return max(0, int(float(own.get("align_z", "") or 0)))
    except ValueError:
        return 0


def read_align_z(project_dir: Path, job: str) -> AlignZSettings:
    """From the job's job.star and aretomo3.star. Raises OSError / ValueError / KeyError / A.Usage."""
    from cryo_savanna.project.star import read_star
    _, own, _ = _options(project_dir, job)
    out = AlignZSettings(_job_z(own), A.per_series(own, "tomo_align_z"),
                         use_input=own.get("alignment", "") == A.ALIGN_INPUT,
                         job_rot=own.get("rotate_axis", "No") == "Yes",
                         rot_per_series={k: v == 1 for k, v in A.per_series(own, "tomo_rotate_axis").items()},
                         recon=A.reconstruct(own))
    summary = Path(project_dir) / job / A.SUMMARY
    if not summary.is_file():
        return out
    b = read_star(summary).get("global")
    if b is None or A.TOMO_NAME not in b.columns:
        return out
    has_z = A.COL_ALIGN_Z in b.columns
    for r in b.rows:
        row = dict(zip(b.columns, r))
        name = row[A.TOMO_NAME]
        for col, into in ((A.COL_THICKNESS, out.measured), (A.COL_AXIS, out.axis)):
            try:
                into[name] = float(row.get(col, ""))
            except ValueError:
                pass
        if row.get(A.COL_STATUS) != "done":
            continue
        # a job of an older cryo-savanna (no such column): none rotated
        out.rot_used[name] = row.get(A.COL_ROTATED, "") == "1"
        if not has_z:  # a job of an older cryo-savanna: aligned with the job's thickness
            out.used[name] = out.job_z
            continue
        try:
            out.used[name] = int(float(row[A.COL_ALIGN_Z]))
        except (ValueError, KeyError):
            out.used[name] = None
    return out


def save_align_z(project_dir: Path, job: str, per_series: dict[str, int],
                 rotate: dict[str, bool] | None = None) -> None:
    """Writes the alignment thickness of some tilt series into the job's job.star (its option tomo_align_z),
    and, when given, whether their tilt axis is rotated (tomo_rotate_axis), for the next continue of the job:
    it aligns again only the tilt series whose thickness changed, and rotates (or turns back) only those whose
    rotation changed. Values equal to the job's own are left out."""
    js, own, other = _options(project_dir, job)
    job_z = _job_z(own)
    own["tomo_align_z"] = " ".join(f"{k}={int(v)}" for k, v in sorted(per_series.items())
                                   if v is not None and int(v) >= 0 and int(v) != job_z)
    if rotate is not None:
        job_rot = own.get("rotate_axis", "No") == "Yes"
        own["tomo_rotate_axis"] = " ".join(f"{k}={int(bool(v))}" for k, v in sorted(rotate.items())
                                           if bool(v) != job_rot)
    text = encode(own, list(own))
    if other:
        text += " " + " ".join(other)
    js.options["other_args"] = text
    js.write(Path(project_dir) / job / "job.star")


def expected_outputs(js: JobStar, job: str, pipeline: Pipeline | None = None) -> list[tuple[str, str]]:
    """What an AreTomo3 job always writes when it succeeds (aretomo_runner.run_align): its summary, its tomograms
    when it reconstructs, its aligned tilt series when AreTomo3 aligns (with the input's alignment, only when a tilt
    axis is rotated: that one comes when the job ends)."""
    o, _ = decode(js.options.get("other_args", ""))
    out = []
    if o.get("alignment", "") != A.ALIGN_INPUT:
        out.append((job + A.ALIGNED, A.NODE_ALIGNED))
    if A.reconstruct(o):
        out.append((job + A.TOMOGRAMS, A.NODE_TOMOGRAMS))
    return out + [(job + A.SUMMARY, A.NODE_SUMMARY)]
