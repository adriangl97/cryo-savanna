#!/usr/bin/env python3
# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
#
# Part of cryo-savanna; a copy of it goes into every project that runs its miss-alignment jobs, and travels with
# it (with runner_common.py, whose helpers it uses).
#
# This program is free software; you can redistribute it and/or modify it under the terms of the GNU
# General Public License as published by the Free Software Foundation; either version 2 of the License,
# or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
# the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public
# License for more details. You should have received a copy of the GNU General Public License along with
# this program; if not, see <https://www.gnu.org/licenses/old-licenses/gpl-2.0.html>.
"""Run miss-alignment (deep-learning tilt-series alignment, https://github.com/warpem/miss-alignment) as a RELION
External job.

cryo-savanna's "Additional external jobs" menu makes External jobs whose executable is

    python3 .cryo-savanna/missalign_runner.py train      (or: infer)

(a copy of this file in the project, beside a copy of runner_common.py). RELION runs it as
``... --o <job dir> [--in_* F]... --j <threads> --<option> <value> ...``, the options after ``--j`` being the job's
settings (cryo-savanna writes them into "Additional arguments"). miss-alignment is not imported: its
``miss-alignment`` program is run (``conda run -n <env>`` when an environment is given), so this file needs nothing
but the standard library (Python 3.6+: RELION may start it on a compute node with the system python3).

train: ``miss-alignment train``: macro-iterations of training a model that scores reconstructions, then aligning
the tilt series with it, coarse to fine (the schedule). infer: ``miss-alignment infer``: only the alignment, with
easymode's pretrained models (by Mart So-Last, GPL-3.0; downloaded once, then cached) or the models of a train job.

miss-alignment works on Warp tilt series (an XML per tilt series, its stack in tiltstack/<name>/<name>.st) and
rewrites the XMLs in place. The job works in a folder of its own, <job>/warp_tiltseries/, filled from either input:

- Warp tilt series (a WarpTools warp_tiltseries/ folder): the XMLs are copied (the source is never changed), the
  stacks linked when they are used as they are. With a stack pixel size, miss-alignment makes the stacks again from
  Warp's averages (--prepare-stacks), in the job's folder. The aligned XMLs (and iterN/, each iteration's) are the
  result, for WarpTools (ts_ctf, ts_reconstruct, ...).
- RELION tilt series (a RELION 5 tilt-series set with an alignment: an aligned_tilt_series.star or tomograms.star):
  each tilt series becomes a Warp XML with the same projection (to_warp below), its motion-corrected images
  (rlnMicrographName) are linked as Warp's averages (average/<name>_<tilt>.mrc) and miss-alignment stacks them at
  the stack pixel size. After the last iteration the alignment is written back (from_warp) as a RELION 5
  tilt-series set, aligned_tilt_series.star with tilt_series/<name>.star (the job's output node), for RELION's
  Reconstruct tomograms and what follows. RELION 5 has one shift per tilt: miss-alignment's local refinement (an
  image warp grid per tilt, alignment AxB) goes into the shift as the mean of the warp over the image (the grid's
  spline evaluated as Warp does), and what is left of it (its RMS about that mean, column savannaMissAlignWarpRms
  of each tilt) is lost; a volume warp (AxBxCxD) is not carried over.

Geometry. RELION 5 projects a point p of the tomogram (pixels) to the image as
``Rz(zrot)·Ry(ytilt)·Rx(xtilt)·(p − c) + shift / pixel size + int(size / 2)`` (Tomogram::setProjectionMatrix,
right-handed rotations, degrees), with the defocus ``D + rlnTomoHand · pixel size · depth``, the depth the z of the
rotated p − c (getCtf, rlnTomoDefocusSlope 1). Warp (warpylib's TiltSeries.get_positions_in_one_tilt, C#'s
GetPositionsInOneTilt) as ``R·(p − c) + AxisOffset + size / 2`` (Ångström), R = E(0, angle + LevelAngleY,
−AxisAngle)·RotateX(LevelAngleX) = Rz(AxisAngle)·Ry(−angle − LevelAngleY)·Rx(LevelAngleX), with the defocus
``D + z`` (AreAnglesInverted: ``D − z``). Warp and RELION import the same AreTomo or IMOD alignment with the same tilt
angles (rlnTomoYTilt = TILT; Warp's Angles = the .tlt's), so Warp's volume is RELION's mirrored in Z: with
F = diag(1, 1, −1), Rz(a)·Ry(−b)·Rx(−c) = F·Rz(a)·Ry(b)·Rx(c)·F projects F·(p − c) as RELION projects p − c, and
its z is minus RELION's depth. So angle = ytilt, LevelAngleX = −xtilt, AxisAngle = zrot, AxisOffset = shift (plus
RELION's centre, half a pixel off for an odd image size), and AreAnglesInverted is rlnTomoHand = +1, as Warp's own
RELION export has it (RelionParticleSeriesExport.GetRelionHand): RELION's usual −1 is Warp's usual not inverted.
An xtilt that changes from tilt to tilt has no Warp equivalent. CTF: Defocus = (U + V) / 2, DefocusDelta = U − V
(Warp's CTF: Defocus ± DefocusDelta / 2), DefocusAngle as it is, the phase shift in π.

Runs again (continue) start after the last iteration finished in the job's folder (or at the iteration given).
miss_alignment.star (the iterations, the final loss of each tilt series in each) is rewritten as iterations finish;
a train job also writes miss_alignment_models.star (its models, by iteration, and the schedule they were made
with), which an infer job takes as its models.

Like every External job it writes RELION_JOB_EXIT_SUCCESS / _FAILURE / _ABORTED and, before success,
RELION_OUTPUT_NODES.star. RELION_JOB_ABORT_NOW and SIGTERM/SIGINT/SIGHUP (scancel) stop miss-alignment (its
process group: SIGTERM, then SIGKILL).
"""

import glob
import json
import math
import os
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET

if __package__:  # imported from cryo-savanna
    from cryo_savanna import runner_common as C
else:  # run in a project: the copy of runner_common.py beside this one
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import runner_common as C  # type: ignore[no-redef]

Usage, Aborted, say = C.Usage, C.Aborted, C.say
TOMO_NAME = C.TOMO_NAME
yes, text, number, words, num = C.yes, C.text, C.number, C.words, C.num
_f, _rel, _link, _touch = C._f, C._rel, C._link, C._touch

WHO = "miss-alignment"  # say(): " ++++ miss-alignment: ..."
TRAIN, INFER = "train", "infer"
MODES = (TRAIN, INFER)

# the input
RELION_INPUT, WARP_INPUT = "RELION tilt series", "Warp tilt series"
INPUT_KINDS = (RELION_INPUT, WARP_INPUT)
# the models of an infer job
PRETRAINED, TRAINED = "Pretrained (easymode)", "From a train job"
MODEL_SOURCES = (PRETRAINED, TRAINED)
ARCHITECTURES = ("default", "simple", "gelu", "spread", "wide", "deep", "resnet")
LOG_LEVELS = ("WARNING", "INFO", "DEBUG")
ALIGNMENT_MODES = ("global", "anchoring", "spline")
DEFAULT_SCHEDULE = "3:anchoring 2:anchoring 1:global 1:global 1:3x3 1:3x3 1:3x3 1:3x3"  # also the pretrained one
N_PRETRAINED = 8  # iterations the pretrained models cover

# files of the job
WORK = "warp_tiltseries"  # where miss-alignment works: XMLs, tiltstack/, iterN/ (its training/data directory)
SUMMARY = "miss_alignment.star"  # the iterations and the losses: rewritten as iterations finish
MODELS = "miss_alignment_models.star"  # a train job's models, by iteration
OUT_SET = "aligned_tilt_series.star"  # RELION input: the alignment, as a RELION 5 tilt-series set
TS_DIR = "tilt_series"  # its tilt series' STAR files
CONFIG, CONFIG_JSON = "config.yaml", "config.json"  # miss-alignment's config, and the same as JSON (for the views)
OVERRIDES = "config_fields.json"  # the form's settings, merged into a base config by MERGE
LOG = "miss_alignment.log"
DATA_DIRS = "data_directories.json"  # Warp input: the XMLs' own DataDirectory, put back after --prepare-stacks

# node types of the outputs (RELION_OUTPUT_NODES.star)
NODE_SUMMARY = "ProcessData.star.missalignment.summary"
NODE_MODELS = "ProcessData.star.missalignment.models"
NODE_TILT_SERIES = "TomogramGroupMetadata.star.relion.tomo.missalignment"

# columns cryo-savanna adds (not RELION's: RELION keeps labels it does not know)
P = "savannaMissAlign"
COL_ITER, COL_DOWNSAMPLE, COL_ALIGNMENT = P + "Iteration", P + "Downsample", P + "Alignment"
COL_STATUS, COL_MEAN_LOSS, COL_N = P + "Status", P + "MeanLoss", P + "TiltSeries"
COL_LOSS, COL_STEPS, COL_MODEL = P + "FinalLoss", P + "Steps", P + "Model"
COL_WARP_RMS = P + "WarpRms"  # Å: the local warp of a tilt that RELION's one shift per tilt cannot hold
COL_RUN_DIR, COL_MODE, COL_INPUT = P + "RunDirectory", P + "Mode", P + "Input"
COL_PLANNED, COL_DONE = P + "Iterations", P + "IterationsDone"

TS_STAR = "rlnTomoTiltSeriesStarFile"
GEOMETRY = ("rlnTomoXTilt", "rlnTomoYTilt", "rlnTomoZRot", "rlnTomoXShiftAngst", "rlnTomoYShiftAngst")
ALIGN_NEEDED = GEOMETRY[1:]
XTILT_TOLERANCE = 0.01  # degrees: rlnTomoXTilt is one value per tilt series in Warp (LevelAngleX)


# ---------------------------------------------------------------------------- arguments


def parse(argv):
    return C.parse(argv, MODES)


def conda_prefix(opts):
    """The start of every command run in miss-alignment's environment (nothing: on the PATH)."""
    return C.conda_run(opts, "missalign_env")


def input_kind(opts):
    kind = text(opts, "input_kind") or RELION_INPUT
    if kind not in INPUT_KINDS:
        raise Usage("Input: %s or %s (got %r)" % (RELION_INPUT, WARP_INPUT, kind))
    return kind


def parse_schedule(value, what="Iteration schedule"):
    """The iterations, as miss-alignment's iteration_settings: ``<downsample>:<alignment>`` per iteration,
    separated by spaces, alignment global, anchoring, spline, AxB (an image warp grid) or AxBxCxD (a volume warp
    grid)."""
    out = []
    for word in re.split(r"[\s;,]+", value.strip()):
        if not word:
            continue
        ds, sep, mode = word.partition(":")
        try:
            downsample = int(ds)
        except ValueError:
            downsample = 0
        if not sep or downsample < 1:
            raise Usage("%s: each iteration is <downsample>:<alignment>, e.g. 3:anchoring or 1:3x3 (got %r)"
                        % (what, word))
        mode = mode.strip().lower()
        if mode in ALIGNMENT_MODES:
            alignment = mode
        else:
            try:
                grid = [int(v) for v in mode.split("x")]
            except ValueError:
                grid = []
            if len(grid) not in (2, 4) or min(grid) < 1:
                raise Usage("%s: the alignment of %r is global, anchoring, spline, AxB (an image warp grid, e.g. "
                            "3x3) or AxBxCxD (a volume warp grid)" % (what, word))
            alignment = grid
        out.append({"downsample": downsample, "alignment": alignment})
    return out


def schedule_text(schedule):
    return " ".join("%d:%s" % (s["downsample"], s["alignment"] if isinstance(s["alignment"], str)
                               else "x".join(str(v) for v in s["alignment"])) for s in schedule)


def _floats(opts, key, what):
    out = []
    for w in re.split(r"[\s,]+", text(opts, key)):
        if w:
            try:
                out.append(float(w))
            except ValueError:
                raise Usage("%s: numbers separated by spaces (got %r)" % (what, text(opts, key)))
    return out


def _num(opts, key, kind, default, what):
    v = number(opts, key, kind, what=what)
    return default if v is None else v


def device_lists(opts, mode):
    """(CUDA_VISIBLE_DEVICES for miss-alignment, training devices, reconstruction devices): the job's GPUs (as
    gpu_ids numbers them) shown to miss-alignment, the training and reconstruction GPUs given by the same numbers
    and passed as their positions among them (miss-alignment counts the GPUs it sees from 0)."""
    ids = C.gpu_ids(opts)
    visible = ",".join(C.cuda_device(g) for g in ids)
    if mode != TRAIN:
        return visible, [], []
    position = dict((g, i) for i, g in enumerate(ids))

    def listed(key, what):
        out = []
        for w in re.split(r"[\s,:;]+", text(opts, key)):
            if not w:
                continue
            try:
                g = int(w)
            except ValueError:
                raise Usage("%s: GPU numbers separated by commas, e.g. 0,1 (got %r)" % (what, text(opts, key)))
            if g not in position:
                raise Usage("%s: GPU %d is not one of the job's GPUs (%s)" % (what, g, ":".join(map(str, ids))))
            out.append(position[g])
        return out or [0]

    return visible, listed("training_devices", "Training GPUs"), listed("reconstruction_devices", "Reconstruction workers")


# ---------------------------------------------------------------------------- the config


def alignment_section(opts):
    return {"patch_size": _num(opts, "align_patch_size", int, 96, "Alignment patch size"),
            "patch_overlap": _num(opts, "patch_overlap", float, 0.1, "Patch overlap"),
            "batch_size": _num(opts, "align_batch_size", int, 32, "Alignment batch size")}


def train_config(opts, run_dir):
    milestones = [int(v) for v in _floats(opts, "lr_milestones", "Learning-rate milestones")]
    ckpt = text(opts, "model_checkpoint")
    if ckpt and not os.path.isfile(ckpt):
        raise Usage("initial model checkpoint not found: %s" % ckpt)
    arch = text(opts, "model_architecture") or "default"
    if arch not in ARCHITECTURES:
        raise Usage("Model architecture: one of %s (got %r)" % (", ".join(ARCHITECTURES), arch))
    return {
        "general": {
            "training_directory": run_dir,
            "apply_ctf": yes(opts, "apply_ctf"),
            "iteration_settings": parse_schedule(text(opts, "schedule") or DEFAULT_SCHEDULE),
            "seed": _num(opts, "seed", int, 45132, "Random seed"),
        },
        "model_training": {
            "model_architecture": arch,
            "model_checkpoint": os.path.abspath(ckpt) if ckpt else None,
            "loss_margin": _num(opts, "loss_margin", float, 0.5, "Loss margin"),
            "learning_rate": _num(opts, "learning_rate", float, 1e-3, "Learning rate"),
            "weight_decay": _num(opts, "weight_decay", float, 1e-4, "Weight decay"),
            "max_epochs_per_iteration": _num(opts, "max_epochs", int, 30, "Epochs per iteration"),
            "warmup_steps": _num(opts, "warmup_steps", int, 500, "Warm-up steps"),
            "multistep_lr_scheduler": {"milestones": milestones,
                                       "gamma": _num(opts, "lr_gamma", float, 0.5, "Learning-rate factor")},
        },
        "data_loading": {
            "batch_size": _num(opts, "batch_size", int, 32, "Training batch size"),
            "patch_size": _num(opts, "patch_size", int, 96, "Training patch size"),
            "steps_per_epoch": _num(opts, "steps_per_epoch", int, 1000, "Steps per epoch"),
        },
        "shift_generation": dict(
            (k, _num(opts, k, float, d, k)) for k, d in (
                ("trajectory_probability", 0.5), ("trajectory_max_shift", 10.0), ("jitter_probability", 0.5),
                ("jitter_max_std", 2.0), ("outlier_probability", 0.5), ("outlier_max_shift", 20.0),
                ("fracture_probability", 0.5), ("fracture_max_shift", 20.0))),
        "tilt_series_alignment": alignment_section(opts),
    }


def infer_config(opts, run_dir, model_dir, schedule):
    general = {"data_directory": run_dir, "apply_ctf": yes(opts, "apply_ctf"),
               "seed": _num(opts, "seed", int, 45132, "Random seed")}
    if model_dir:
        general["model_run_directory"] = model_dir
    if schedule:
        general["iteration_settings"] = schedule
    return {"general": general, "tilt_series_alignment": alignment_section(opts)}


def _yaml_scalar(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, dict)):
        return json.dumps(v)  # a flow collection: JSON is YAML
    return json.dumps(str(v))


def to_yaml(data, indent=0):
    """A config (dicts of scalars, lists and dicts) as YAML; lists of collections one item per line."""
    out = []
    pad = "  " * indent
    for k, v in data.items():
        if isinstance(v, dict):
            out.append("%s%s:" % (pad, k))
            out.append(to_yaml(v, indent + 1))
        elif isinstance(v, list) and any(isinstance(x, (list, dict)) for x in v):
            out.append("%s%s:" % (pad, k))
            out += ["%s  - %s" % (pad, _yaml_scalar(x)) for x in v]
        else:
            out.append("%s%s: %s" % (pad, k, _yaml_scalar(v)))
    return "\n".join(out)


# merges the form's settings (JSON) into a base config (YAML), in miss-alignment's environment (PyYAML)
MERGE = r"""
import json, sys, yaml
with open(sys.argv[1]) as fh:
    base = yaml.safe_load(fh) or {}
with open(sys.argv[2]) as fh:
    over = json.load(fh)
def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            merge(a[k], v)
        else:
            a[k] = v
    return a
with open(sys.argv[3], "w") as fh:
    yaml.safe_dump(merge(base, over), fh, sort_keys=False, default_flow_style=None)
"""


def write_config(sup, opts, job_dir, config):
    """config.yaml for miss-alignment (with a base config: the form's settings merged into it, in miss-alignment's
    environment) and config.json (the form's settings)."""
    path = os.path.join(job_dir, CONFIG)
    with open(os.path.join(job_dir, CONFIG_JSON), "w") as fh:
        json.dump(config, fh, indent=2)
    base = text(opts, "base_config")
    if not base:
        with open(path, "w") as fh:
            fh.write("# written by cryo-savanna from the job's settings\n" + to_yaml(config) + "\n")
        return path
    if not os.path.isfile(base):
        raise Usage("base config file not found: %s" % base)
    over = os.path.join(job_dir, OVERRIDES)
    with open(over, "w") as fh:
        json.dump(config, fh, indent=2)
    say("the job's settings merged into %s" % base)
    log = os.path.join(job_dir, LOG)
    rc = sup.run(conda_prefix(opts) + ["python", "-c", MERGE, base, over, path], log)
    if rc != 0 or not os.path.isfile(path):
        C._show_tail(log)
        raise Usage("could not merge the settings into the base config (exit code %s; is PyYAML in miss-alignment's "
                    "environment?)" % rc)
    return path


# ---------------------------------------------------------------------------- RELION -> Warp


def _r(deg):
    return math.radians(deg)


def centre_offset(size_px, pixel):
    """Where RELION's image centre (int(size / 2), Tomogram::setProjectionMatrix) is from Warp's (size / 2), in Å:
    -half a pixel for an odd size."""
    return (int(size_px) // 2 - size_px / 2.0) * pixel


def to_warp(tilts, hand=None, image=None):
    """Warp's geometry of a RELION 5 tilt series (its tilts' rows, in order): {"angles", "axis", "offset_x",
    "offset_y", "level_x", "level_y", "inverted"}, image: {"nx", "ny", "pixel"} of its images (None: even sizes).
    Warp's volume is RELION's mirrored in Z (see the module's docstring), as Warp and RELION import the same
    AreTomo or IMOD alignment: Warp's angles are RELION's tilt angles. Raises Usage for an xtilt that changes from
    tilt to tilt."""
    xt = [_f(t, "rlnTomoXTilt") or 0.0 for t in tilts]
    if max(xt) - min(xt) > XTILT_TOLERANCE:
        raise Usage("rlnTomoXTilt changes from tilt to tilt (%s to %s°): Warp's geometry has one X tilt per tilt "
                    "series (LevelAngleX)" % (num(round(min(xt), 3)), num(round(max(xt), 3))))
    cx = centre_offset(image["nx"], image["pixel"]) if image else 0.0
    cy = centre_offset(image["ny"], image["pixel"]) if image else 0.0
    return {"angles": [_f(t, "rlnTomoYTilt") or 0.0 for t in tilts],
            "axis": [_f(t, "rlnTomoZRot") or 0.0 for t in tilts],
            "offset_x": [(_f(t, "rlnTomoXShiftAngst") or 0.0) + cx for t in tilts],
            "offset_y": [(_f(t, "rlnTomoYShiftAngst") or 0.0) + cy for t in tilts],
            "level_x": -sum(xt) / len(xt), "level_y": 0.0,
            "inverted": hand is not None and hand > 0}


def from_warp(geo, n):
    """RELION 5's geometry from Warp's (as read_xml gives it): [{column: value}] per tilt, the inverse of to_warp,
    the shifts with the mean of the image warp grid of each tilt over the image taken out (Warp subtracts that warp
    from the projected position)."""
    out = []
    for i in range(n):
        mx, my = geo["warp_x"][i][0], geo["warp_y"][i][0]
        out.append({"rlnTomoXTilt": -geo["level_x"], "rlnTomoYTilt": geo["angles"][i] + geo["level_y"],
                    "rlnTomoZRot": geo["axis"][i],
                    "rlnTomoXShiftAngst": geo["offset_x"][i] - mx - geo["centre_x"],
                    "rlnTomoYShiftAngst": geo["offset_y"][i] - my - geo["centre_y"],
                    COL_WARP_RMS: math.hypot(geo["warp_x"][i][1], geo["warp_y"][i][1])})
    return out


def _g(v):
    return "%.9g" % v


def _grid(parent, tag, depth_values):
    """A Warp CubicGrid of 1 × 1 × n nodes (a value per tilt)."""
    g = ET.SubElement(parent, tag, Width="1", Height="1", Depth=str(len(depth_values)))
    for z, v in enumerate(depth_values):
        ET.SubElement(g, "Node", X="0", Y="0", Z=str(z), Value=_g(v))


def write_xml(path, geo, ts):
    """A Warp tilt-series XML (as warpylib's TiltSeries.save_meta writes them; what it leaves out loads as its
    defaults): the geometry, doses, movies, dimensions and CTF."""
    root = ET.Element("TiltSeries", {
        "AreAnglesInverted": str(bool(geo["inverted"])), "LevelAngleX": _g(geo["level_x"]),
        "LevelAngleY": _g(geo["level_y"]),
        "VolumeDimensionsAngstrom": ", ".join(_g(v) for v in ts["volume"]),
        "ImageDimensionsAngstrom": ", ".join(_g(v) for v in ts["image"])})

    def lines(tag, values):
        ET.SubElement(root, tag).text = "\n".join(values)

    n = len(geo["angles"])
    lines("Angles", [_g(v) for v in geo["angles"]])
    lines("Dose", [_g(v) for v in ts["dose"]])
    lines("UseTilt", ["True"] * n)
    lines("AxisAngle", [_g(v) for v in geo["axis"]])
    lines("AxisOffsetX", [_g(v) for v in geo["offset_x"]])
    lines("AxisOffsetY", [_g(v) for v in geo["offset_y"]])
    lines("MoviePath", ts["movies"])
    lines("FOVFraction", ["1"] * n)
    ctf = ET.SubElement(root, "CTF")
    defocus = ts.get("defocus") or []
    mean = sum(d[0] for d in defocus) / len(defocus) if defocus else 0.0
    for name, v in (("PixelSize", ts["pixel"]), ("Cs", ts["cs"]), ("Voltage", ts["voltage"]),
                    ("Amplitude", ts["amplitude"]), ("Defocus", mean)):
        ET.SubElement(ctf, "Param", Name=name, Value=_g(v))
    if defocus:
        _grid(root, "GridCTF", [d[0] for d in defocus])
        _grid(root, "GridCTFDefocusDelta", [d[1] for d in defocus])
        _grid(root, "GridCTFDefocusAngle", [d[2] for d in defocus])
    if any(ts.get("phase") or []):
        _grid(root, "GridCTFPhase", ts["phase"])
    tmp = path + ".tmp"
    ET.ElementTree(root).write(tmp, encoding="utf-8", xml_declaration=True)
    os.replace(tmp, path)


def _values(root, tag):
    e = root.find(tag)
    if e is None or not e.text:
        return []
    return [float(v) for v in e.text.split()]


SAMPLES = 33  # per side of the image, where a warp grid is evaluated for its mean and RMS


def spline_weights(n, at):
    """The weight of each of n nodes (equally spaced over [0, 1]) in the natural cubic spline through them at
    position at (Warp's CubicGrid: einspline's interpolating B-spline, natural boundaries)."""
    if n == 1:
        return [1.0]
    h = 1.0 / (n - 1)
    weights = []
    for k in range(n):
        y = [1.0 if i == k else 0.0 for i in range(n)]
        m = [0.0] * n  # second derivatives (natural: 0 at both ends), the tridiagonal system by Thomas' algorithm
        if n > 2:
            a, b, c = [h / 6.0] * (n - 2), [2.0 * h / 3.0] * (n - 2), [h / 6.0] * (n - 2)
            d = [(y[i + 2] - 2 * y[i + 1] + y[i]) / h for i in range(n - 2)]
            for i in range(1, n - 2):
                w = a[i] / b[i - 1]
                b[i] -= w * c[i - 1]
                d[i] -= w * d[i - 1]
            x = [0.0] * (n - 2)
            x[-1] = d[-1] / b[-1]
            for i in range(n - 4, -1, -1):
                x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
            m[1:-1] = x
        i = min(n - 2, max(0, int(at / h)))
        t0, t1 = i * h, (i + 1) * h
        A, B = (t1 - at) / h, (at - t0) / h
        weights.append(A * y[i] + B * y[i + 1] + ((A ** 3 - A) * m[i] + (B ** 3 - B) * m[i + 1]) * h * h / 6.0)
    return weights


def _grid_per_tilt(root, tag, n):
    """(mean, RMS about the mean) over the image of a Warp CubicGrid of image warps, in each tilt (its Z: the
    tilt; at the nodes the spline is the node), n tilts: the grid evaluated as Warp does (natural cubic spline
    through the nodes, its X and Y the image's [0, 1], in from its margins) on SAMPLES × SAMPLES points. A grid of
    another depth is spread over the tilts linearly (depth 1: the same for all)."""
    e = root.find(tag)
    zero = [(0.0, 0.0)] * n
    if e is None:
        return zero
    width, height = int(e.get("Width", "1") or 1), int(e.get("Height", "1") or 1)
    depth = int(e.get("Depth", "1") or 1)
    margins = [float(e.get(k, "0") or 0) for k in ("MarginX", "MarginY")]
    values = {}  # type: dict
    for node in e.findall("Node"):
        values[(int(node.get("X", "0")), int(node.get("Y", "0")), int(node.get("Z", "0")))] = \
            float(node.get("Value", "0"))
    samples = [(i + 0.5) / SAMPLES for i in range(SAMPLES)]
    wx = [spline_weights(width, u * (1 - 2 * margins[0]) + margins[0]) for u in samples]
    wy = [spline_weights(height, v * (1 - 2 * margins[1]) + margins[1]) for v in samples]
    stats = []
    for z in range(depth):
        field = []  # type: list
        for row in wy:
            line = [sum(row[y] * values.get((x, y, z), 0.0) for y in range(height)) for x in range(width)]
            field.extend(sum(w[x] * line[x] for x in range(width)) for w in wx)
        m = sum(field) / len(field)
        stats.append((m, math.sqrt(sum((v - m) ** 2 for v in field) / len(field))))
    if depth == n:
        return stats
    if depth == 1:
        return stats * n
    out = []  # linear along the tilts, as the grid's Z spans them
    for i in range(n):
        at = i * (depth - 1) / float(n - 1) if n > 1 else 0.0
        a = int(math.floor(at))
        b = min(depth - 1, a + 1)
        w = at - a
        out.append((stats[a][0] * (1 - w) + stats[b][0] * w, stats[a][1] * (1 - w) + stats[b][1] * w))
    return out


def read_xml(path):
    """The geometry of a Warp tilt-series XML, for from_warp."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as e:
        raise Usage("cannot read %s: %s" % (path, e))
    angles = _values(root, "Angles")
    n = len(angles)
    ctf_px = root.find("CTF/Param[@Name='PixelSize']")
    px = float(ctf_px.get("Value") or 0) if ctf_px is not None else 0.0
    dims = [float(v) for v in (root.get("ImageDimensionsAngstrom") or "").split(",") if v.strip()]
    if px > 0 and len(dims) == 2:  # the images' size in pixels, for RELION's centre
        centre = [centre_offset(int(round(d / px)), px) for d in dims]
    else:
        centre = [0.0, 0.0]
    geo = {"angles": angles, "centre_x": centre[0], "centre_y": centre[1], "axis": _values(root, "AxisAngle") or [0.0] * n,
           "offset_x": _values(root, "AxisOffsetX") or [0.0] * n,
           "offset_y": _values(root, "AxisOffsetY") or [0.0] * n,
           "level_x": float(root.get("LevelAngleX") or 0), "level_y": float(root.get("LevelAngleY") or 0),
           "warp_x": _grid_per_tilt(root, "GridMovementX", n), "warp_y": _grid_per_tilt(root, "GridMovementY", n),
           "volume_warp": any(abs(float(node.get("Value", "0"))) > 0
                              for tag in ("GridVolumeWarpX", "GridVolumeWarpY", "GridVolumeWarpZ")
                              for node in root.findall(tag + "/Node"))}
    for k in ("axis", "offset_x", "offset_y"):
        if len(geo[k]) != n:
            raise Usage("%s: %d tilt angles but %d values of %s" % (path, n, len(geo[k]), k))
    return geo


def _image(path):
    return path[:-4] if path.endswith(":mrc") else path


def tilt_series_set(opts):
    """(set STAR file, its blocks, the global rows to align)."""
    star = text(opts, "in_tiltseries")
    if not star or not os.path.isfile(star):
        raise Usage("input tilt-series STAR file not found: %r" % star)
    blocks = C.read_star(star)
    b = blocks.get("global")
    if b is None or not b.is_loop or TOMO_NAME not in b.columns or TS_STAR not in b.columns:
        raise Usage("%s: not a RELION 5 tilt-series set (no data_global with %s and %s)" % (star, TOMO_NAME, TS_STAR))
    rows = b.dicts()
    names = C.selected_names(opts)
    if names:
        missing = names - set(r[TOMO_NAME] for r in rows)
        if missing:
            raise Usage("not in %s: %s" % (star, " ".join(sorted(missing))))
        rows = [r for r in rows if r[TOMO_NAME] in names]
    if not rows:
        raise Usage("%s: no tilt series" % star)
    return star, blocks, rows


def read_tilts(row):
    name, star = row[TOMO_NAME], row.get(TS_STAR, "")
    if not os.path.isfile(star):
        raise Usage("%s: tilt-series STAR file not found: %s" % (name, star))
    b = C.loop_block(star, name)
    missing = [c for c in ("rlnMicrographName",) + ALIGN_NEEDED if c not in b.columns]
    if missing:
        raise Usage("%s: no %s in %s: the tilt series is not aligned (use the aligned_tilt_series.star or "
                    "tomograms.star of an alignment job)" % (name, " ".join(missing), star))
    if not b.rows:
        raise Usage("%s: no tilts in %s" % (name, star))
    return b


def _optics(row, tilts, label, default=None):
    v = _f(row, label)
    if v is None and tilts:
        v = _f(tilts[0], label)
    if v is None:
        v = default
    if v is None:
        raise Usage("%s: no %s in the tilt-series set" % (row[TOMO_NAME], label))
    return v


def sample_volume(opts, row, image, zrot):
    """(X, Y, Z) of the volume miss-alignment samples (Å): the job's sample size and thickness, else the tomogram's
    (rlnTomoSizeX/Y/Z × the tilt-series pixel size), else the image's size (turned as the tilt axis turns it)."""
    name, px = row[TOMO_NAME], image["pixel"]
    xy = _floats(opts, "volume_xy", "Sample size X Y")
    if xy and len(xy) != 2:
        raise Usage("Sample size X Y: two numbers in Å, e.g. 6000 4000 (got %r)" % text(opts, "volume_xy"))
    if not xy:
        sx, sy = _f(row, "rlnTomoSizeX"), _f(row, "rlnTomoSizeY")
        if sx and sy:
            xy = [sx * px, sy * px]
        else:
            w, h = image["nx"] * px, image["ny"] * px
            xy = [h, w] if abs(math.sin(_r(zrot))) > abs(math.cos(_r(zrot))) else [w, h]
    z = number(opts, "thickness", what="Sample thickness")
    if not z:
        sz = _f(row, "rlnTomoSizeZ")
        if not sz:
            raise Usage("%s: no rlnTomoSizeZ in the tilt-series set: give the sample thickness (Input tab)" % name)
        z = sz * px
    if min(xy[0], xy[1], z) <= 0:
        raise Usage("%s: the sample volume must not be empty (%s Å)" % (name, " × ".join(num(round(v)) for v in xy + [z])))
    return [xy[0], xy[1], z]


def prepare_relion(opts, run_dir):
    """The tilt series of a RELION 5 set as Warp XMLs in run_dir, their images linked as Warp's averages.
    [(name, XML, number of tilts)]."""
    _, _, rows = tilt_series_set(opts)
    avg = os.path.join(run_dir, "average")
    if not os.path.isdir(avg):
        os.makedirs(avg)
    out = []
    for row in rows:  # every tilt series first: a wrong one shows before anything is written
        name = row[TOMO_NAME]
        b = read_tilts(row)
        tilts = b.dicts()
        first = _image(tilts[0]["rlnMicrographName"])
        if not os.path.isfile(first):
            raise Usage("%s: image not found: %s" % (name, first))
        nx, ny, _, header_px = C.mrc_header(first)
        px = _f(row, "rlnTomoTiltSeriesPixelSize") or header_px
        if not px or px <= 0:
            raise Usage("%s: no pixel size (rlnTomoTiltSeriesPixelSize, MRC header)" % name)
        if header_px and abs(header_px - px) > 0.01 * px:
            raise Usage("%s: the images' header says %s Å per pixel, the tilt-series set %s Å: miss-alignment "
                        "takes the header's (fix the header, or the set)" % (name, num(round(header_px, 4)), num(px)))
        image = {"nx": nx, "ny": ny, "pixel": px}
        geo = to_warp(tilts, _f(row, "rlnTomoHand"), image)
        ts = {"volume": sample_volume(opts, row, image, sum(geo["axis"]) / len(geo["axis"])),
              "image": [nx * px, ny * px], "pixel": px,
              "dose": [_f(t, "rlnMicrographPreExposure") or 0.0 for t in tilts],
              "voltage": _optics(row, tilts, "rlnVoltage"), "cs": _optics(row, tilts, "rlnSphericalAberration"),
              "amplitude": _optics(row, tilts, "rlnAmplitudeContrast", 0.07), "movies": [], "links": []}
        if all(_f(t, "rlnDefocusU") is not None and _f(t, "rlnDefocusV") is not None for t in tilts):
            # Warp's µm: Defocus the mean, DefocusDelta the difference (U = Defocus + DefocusDelta / 2)
            ts["defocus"] = [((_f(t, "rlnDefocusU") + _f(t, "rlnDefocusV")) / 2e4,
                              (_f(t, "rlnDefocusU") - _f(t, "rlnDefocusV")) / 1e4,
                              _f(t, "rlnDefocusAngle") or 0.0) for t in tilts]
        ts["phase"] = [(_f(t, "rlnPhaseShift") or 0.0) / 180.0 for t in tilts]  # Warp's: in π
        for i, t in enumerate(tilts):
            image_path = _image(t["rlnMicrographName"])
            if not os.path.isfile(image_path):
                raise Usage("%s: image not found: %s" % (name, image_path))
            movie = "%s_%03d" % (name, i + 1)
            ts["movies"].append(movie + ".mrc")
            ts["links"].append((image_path, os.path.join(avg, movie + ".mrc")))
        out.append((name, geo, ts, len(tilts)))
    written = []
    for name, geo, ts, n in out:
        for target, link in ts["links"]:
            if not _link(target, link):
                shutil.copyfile(target, link)
        xml = os.path.join(run_dir, name + ".xml")
        write_xml(xml, geo, ts)
        written.append((name, xml, n))
    say("%d tilt series written as Warp XMLs in %s" % (len(written), _rel(run_dir)))
    return written


def write_relion(job_dir, run_dir, opts, source_dir):
    """The alignment of the XMLs in source_dir (the last iteration's) as a RELION 5 tilt-series set:
    aligned_tilt_series.star and tilt_series/<name>.star, the input's with the new geometry."""
    star, blocks, rows = tilt_series_set(opts)
    ts_dir = os.path.join(job_dir, TS_DIR)
    if not os.path.isdir(ts_dir):
        os.makedirs(ts_dir)
    warps, volume = [], []
    out_rows = []
    g = blocks["global"]
    drop = set(C.TOMOGRAM_KINDS.values())  # the tomograms of the old alignment
    columns = [c for c in g.columns if c not in drop]
    for row in rows:
        name = row[TOMO_NAME]
        b = read_tilts(row)
        xml = os.path.join(source_dir, name + ".xml")
        if not os.path.isfile(xml):
            xml = os.path.join(run_dir, name + ".xml")
        geo = read_xml(xml)
        if len(geo["angles"]) != len(b.rows):
            raise Usage("%s: %d tilts in %s, %d in %s" % (name, len(geo["angles"]), xml, len(b.rows), row[TS_STAR]))
        if geo["volume_warp"]:
            volume.append(name)
        new = from_warp(geo, len(b.rows))
        cols = list(b.columns)
        for c in GEOMETRY + (COL_WARP_RMS,):
            if c not in cols:
                cols.append(c)
        tilt_rows = []
        for r, values in zip(b.dicts(), new):
            r.update(dict((k, "%.6f" % v) for k, v in values.items()))
            tilt_rows.append([r.get(c, "") for c in cols])
        warps.append(max(v[COL_WARP_RMS] for v in new))
        path = os.path.join(ts_dir, name + ".star")
        C.write_star(path, [(name, None, cols, tilt_rows)])
        row = dict(row)
        row[TS_STAR] = _rel(path)
        out_rows.append([row.get(c, "") for c in columns])
    out = os.path.join(job_dir, OUT_SET)
    others = [(b.name, b.pairs or None, b.columns if b.is_loop else None, b.rows)
              for b in blocks.values() if b.name != "global"]
    C.write_star(out, [("global", None, columns, out_rows)] + others)
    if warps and max(warps) > 0:
        say("local warps of up to %.1f Å RMS (savannaMissAlignWarpRms of the tilts) are not in RELION's alignment: "
            "only their mean is in the shifts" % max(warps))
    if volume:
        say("WARNING: volume warp grids (AxBxCxD) of %s are not in RELION's alignment" % " ".join(volume))
    say("the alignment as a RELION 5 tilt-series set: %s (from %s)" % (_rel(out), _rel(source_dir)))
    return out


# ---------------------------------------------------------------------------- Warp input


_DATA_DIR = re.compile(r'\sDataDirectory="[^"]*"')


def _xml_escape(v):
    return v.replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;")


def set_data_directory(path, value):
    """Sets (value None: removes) DataDirectory of a Warp XML's root element, leaving the rest as it is."""
    with open(path, "r", encoding="utf-8") as fh:
        content = fh.read()
    m = re.search(r"<TiltSeries\b[^>]*>", content)
    if m is None:
        raise Usage("%s: not a Warp tilt-series XML (no <TiltSeries>)" % path)
    tag = _DATA_DIR.sub("", m.group(0))
    if value is not None:
        tag = tag.replace("<TiltSeries", '<TiltSeries DataDirectory="%s"' % _xml_escape(value), 1)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(content[:m.start()] + tag + content[m.end():])
    os.replace(tmp, path)


def data_directory(path):
    try:
        return ET.parse(path).getroot().get("DataDirectory")
    except (OSError, ET.ParseError) as e:
        raise Usage("cannot read %s: %s" % (path, e))


def warp_xmls(opts):
    src = text(opts, "warp_dir").rstrip("/")
    if not src or not os.path.isdir(src):
        raise Usage("Warp tilt-series folder not found: %r" % src)
    xmls = sorted(glob.glob(os.path.join(src, "*.xml")))
    names = C.selected_names(opts)
    if names:
        found = set(os.path.splitext(os.path.basename(x))[0] for x in xmls)
        missing = names - found
        if missing:
            raise Usage("no XML in %s for: %s" % (src, " ".join(sorted(missing))))
        xmls = [x for x in xmls if os.path.splitext(os.path.basename(x))[0] in names]
    if not xmls:
        raise Usage("%s: no tilt-series XMLs (*.xml)" % src)
    return src, xmls


def prepare_warp(opts, run_dir, prepare):
    """The Warp XMLs copied into run_dir (the source stays as it is); without --prepare-stacks their stacks linked
    from the source's tiltstack/. [(name, XML, number of tilts)]."""
    src, xmls = warp_xmls(opts)
    out = []
    for x in xmls:
        name = os.path.splitext(os.path.basename(x))[0]
        stack = os.path.join(src, "tiltstack", name, name + ".st")
        if not prepare and not os.path.isfile(stack):
            raise Usage("%s: no tilt stack (%s): give a stack pixel size, so miss-alignment makes it from Warp's "
                        "averages" % (name, stack))
        dst = os.path.join(run_dir, name + ".xml")
        shutil.copyfile(x, dst)
        out.append((name, dst, len(read_xml(dst)["angles"])))
        if not prepare:
            d = os.path.join(run_dir, "tiltstack", name)
            if not os.path.isdir(d):
                os.makedirs(d)
            _link(stack, os.path.join(d, name + ".st"))
    say("%d Warp tilt series copied from %s" % (len(out), src))
    return out


def link_data_directories(run_dir, src):
    """Every XML of the job (iterN/ too) gets the DataDirectory its movies are found from in the source (its own,
    else the source folder), so that --prepare-stacks finds Warp's averages; what each had is kept in
    data_directories.json, for restore_data_directories."""
    record = os.path.join(run_dir, DATA_DIRS)
    try:
        with open(record) as fh:
            kept = json.load(fh)
    except (OSError, ValueError):
        kept = {}
    src_abs = os.path.abspath(src)
    for x in sorted(glob.glob(os.path.join(run_dir, "*.xml")) + glob.glob(os.path.join(run_dir, "*", "*.xml"))):
        name = os.path.splitext(os.path.basename(x))[0]
        if name not in kept:
            original = os.path.join(src, name + ".xml")
            kept[name] = data_directory(original) if os.path.isfile(original) else None
        own = kept[name]
        target = own if own and os.path.isabs(own) else os.path.normpath(os.path.join(src_abs, own or "."))
        set_data_directory(x, target)
    with open(record, "w") as fh:
        json.dump(kept, fh, indent=2)


def restore_data_directories(run_dir):
    record = os.path.join(run_dir, DATA_DIRS)
    try:
        with open(record) as fh:
            kept = json.load(fh)
    except (OSError, ValueError):
        return
    for x in sorted(glob.glob(os.path.join(run_dir, "*.xml")) + glob.glob(os.path.join(run_dir, "*", "*.xml"))):
        name = os.path.splitext(os.path.basename(x))[0]
        if name in kept:
            set_data_directory(x, kept[name])


# ---------------------------------------------------------------------------- stacks, iterations, models


def unlink_stacks(run_dir):
    """Links in tiltstack/ removed before miss-alignment writes stacks (it would write through them)."""
    for p in glob.glob(os.path.join(run_dir, "tiltstack", "*", "*")):
        if os.path.islink(p):
            os.remove(p)


def stacks_ready(run_dir, tilt_series, pixel):
    """Whether every tilt series has its stack (a file, not a link) at this pixel size with all its tilts."""
    for name, _, n in tilt_series:
        p = os.path.join(run_dir, "tiltstack", name, name + ".st")
        if not os.path.isfile(p) or os.path.islink(p):
            return False
        try:
            nx, ny, nz, px = C.mrc_header(p)
        except (OSError, Usage):
            return False
        if nz != n or abs(px - pixel) > 0.01 * pixel:
            return False
    return True


def iterations_done(run_dir, mode):
    """How many iterations finished in run_dir: iterN/ with its model (train) or its model_source.txt (infer), the
    last things miss-alignment writes there."""
    marker = "model.ckpt" if mode == TRAIN else "model_source.txt"
    n = 0
    while os.path.isfile(os.path.join(run_dir, "iter%d" % (n + 1), marker)):
        n += 1
    return n


def read_models(path):
    """(run directory, schedule) of a train job's miss_alignment_models.star."""
    blocks = C.read_star(path)
    g = blocks.get("general")
    run_dir = g.pairs.get(COL_RUN_DIR, "") if g is not None else ""
    m = blocks.get("models")
    schedule = []
    if m is not None and m.is_loop:
        for r in m.dicts():
            schedule += parse_schedule("%s:%s" % (r.get(COL_DOWNSAMPLE, ""), r.get(COL_ALIGNMENT, "")),
                                       "the schedule in %s" % path)
    if not run_dir:
        raise Usage("%s: no %s (not a miss-alignment train job's models?)" % (path, COL_RUN_DIR))
    return run_dir, schedule


def model_run(opts):
    """(model run directory, its schedule): for pretrained models (None, [])."""
    if (text(opts, "model_source") or PRETRAINED) == PRETRAINED:
        return None, []
    value = text(opts, "model_run")
    if not value:
        raise Usage("give the models: a miss-alignment train job's %s, or its folder with iter1/model.ckpt, ..." % MODELS)
    if os.path.isdir(value):
        star = os.path.join(value, MODELS)
        if os.path.isfile(star):
            return read_models(star)
        return value.rstrip("/"), []
    if not os.path.isfile(value):
        raise Usage("models not found: %s" % value)
    return read_models(value)


def write_models(job_dir, run_dir, schedule):
    rows = [[i + 1, s["downsample"], schedule_text([s]).split(":", 1)[1],
             _rel(os.path.join(run_dir, "iter%d" % (i + 1), "model.ckpt"))] for i, s in enumerate(schedule)]
    path = os.path.join(job_dir, MODELS)
    C.write_star(path, [("general", {COL_RUN_DIR: _rel(run_dir)}, None, []),
                        ("models", None, [COL_ITER, COL_DOWNSAMPLE, COL_ALIGNMENT, COL_MODEL], rows)])
    return path


def losses(run_dir, iteration):
    """{tilt series: (final loss, steps)} of an iteration, from its *_alignment_loss.json."""
    out = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "iter%d" % iteration, "*_alignment_loss.json"))):
        try:
            with open(p) as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        name = d.get("tilt_series") or os.path.basename(p)[:-len("_alignment_loss.json")]
        loss = d.get("final_loss")
        out[name] = (float(loss) if loss is not None else float("nan"), int(d.get("n_optimization_steps") or 0))
    return out


def write_summary(job_dir, run_dir, mode, kind, schedule, done, running):
    """miss_alignment.star: data_general, data_iterations (each iteration's settings, status and mean final loss)
    and data_losses (the final loss of each tilt series in each iteration finished)."""
    it_rows, loss_rows = [], []
    for i, s in enumerate(schedule):
        n = i + 1
        lo = losses(run_dir, n) if n <= done else {}
        finite = [v for v, _ in lo.values() if v == v]
        status = "done" if n <= done else ("running" if running and n == done + 1 else "pending")
        it_rows.append([n, s["downsample"], schedule_text([s]).split(":", 1)[1], status,
                        "%.6f" % (sum(finite) / len(finite)) if finite else "", len(lo)])
        for name, (loss, steps) in sorted(lo.items()):
            loss_rows.append([name, n, "%.6f" % loss if loss == loss else "nan", steps])
    path = os.path.join(job_dir, SUMMARY)
    C.write_star(path, [
        ("general", {COL_MODE: mode, COL_INPUT: kind, COL_PLANNED: len(schedule), COL_DONE: done,
                     COL_RUN_DIR: _rel(run_dir)}, None, []),
        ("iterations", None, [COL_ITER, COL_DOWNSAMPLE, COL_ALIGNMENT, COL_STATUS, COL_MEAN_LOSS, COL_N], it_rows),
        ("losses", None, [TOMO_NAME, COL_ITER, COL_LOSS, COL_STEPS], loss_rows)])
    return path


# ---------------------------------------------------------------------------- the command


def command(opts, mode, config, run_dir, start, prepare, model_dir, train_devs, recon_devs):
    cmd = conda_prefix(opts) + ["miss-alignment", mode, "--config-file", config,
                                "--start-at-iteration", str(start)]
    if mode == TRAIN:
        cmd += ["--training-devices", ",".join(map(str, train_devs)),
                "--reconstruction-devices", ",".join(map(str, recon_devs)),
                "--dataloaders-per-trainer", str(_num(opts, "dataloaders", int, 2, "DataLoader workers per GPU")),
                "--pool-size", str(_num(opts, "pool_size", int, 1000, "Reconstruction pool size"))]
    else:
        cmd += ["--data-directory", run_dir]
        if model_dir:
            cmd += ["--model-run-directory", model_dir]
    if prepare is not None:
        cmd += ["--prepare-stacks", num(prepare)]
    if yes(opts, "preprocess") and start == 0:
        cmd.append("--preprocess")
    workers = number(opts, "n_cluster_workers", int, what="Cluster workers")
    if workers:
        cmd += ["--n-cluster-workers", str(workers)]
    return cmd + words(opts, "more_args")


def environment(opts, visible):
    """What miss-alignment gets besides the runner's environment: its GPUs, one thread per process (its
    README), its log level, and the cluster's and caches' settings."""
    env = {"CUDA_VISIBLE_DEVICES": visible, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "MISS_ALIGNMENT_LOG_LEVEL": text(opts, "log_level") or "WARNING"}
    if yes(opts, "nccl_p2p_disable"):
        env["NCCL_P2P_DISABLE"] = "1"
    for key, var in (("tmpdir", "TMPDIR"), ("cache_dir", "MISS_ALIGNMENT_CACHE_DIR")):
        v = text(opts, key)
        if v:
            if not os.path.isdir(v):
                os.makedirs(v)
            env[var] = os.path.abspath(v)
    if number(opts, "n_cluster_workers", int, what="Cluster workers"):
        for key, var, what in (("cluster_config", "MISS_CLUSTER_CONFIG", "Cluster config"),
                               ("cluster_script", "MISS_CLUSTER_SCRIPT", "Cluster worker script")):
            v = text(opts, key)
            if not v or not os.path.isfile(v):
                raise Usage("%s not found: %r (needed with cluster workers)" % (what, v))
            env[var] = os.path.abspath(v)
        for w in words(opts, "cluster_vars"):
            k, sep, v = w.partition("=")
            if not sep or not k:
                raise Usage("Cluster variables: name=value separated by spaces (got %r)" % w)
            env["MISS_CLUSTER_VAR_" + k] = v
    return env


def start_iteration(opts, run_dir, mode, total):
    """The iteration to start at: the job's, else after the last one finished in this job (0 in a new job)."""
    start = number(opts, "start_iteration", int, what="Start at iteration")
    if start is None:
        start = iterations_done(run_dir, mode)
    if start < 0 or start > total:
        raise Usage("Start at iteration: 0 to %d (got %d)" % (total, start))
    if start and not os.path.isdir(os.path.join(run_dir, "iter%d" % start)):
        raise Usage("cannot start at iteration %d: %s does not exist" % (start, _rel(os.path.join(run_dir, "iter%d" % start))))
    return start


def stack_pixel(opts, kind):
    px = number(opts, "prepare_stacks", what="Stack pixel size")
    if px is not None and px <= 0:
        raise Usage("Stack pixel size: more than 0 Å")
    if px is None and kind == RELION_INPUT:
        raise Usage("give the stack pixel size (Input tab): RELION's images are stacked at it")
    return px


def run_job(sup, job_dir, mode, opts):
    kind = input_kind(opts)
    run_dir = os.path.join(job_dir, WORK)
    if not os.path.isdir(run_dir):
        os.makedirs(run_dir)
    model_dir, model_schedule = (None, []) if mode == TRAIN else model_run(opts)
    if mode == TRAIN:
        config = train_config(opts, run_dir)
        schedule = config["general"]["iteration_settings"]
    else:
        given = text(opts, "schedule")
        schedule = parse_schedule(given) if given else model_schedule
        if model_dir is None:
            if len(schedule) > N_PRETRAINED:
                raise Usage("the pretrained models cover %d iterations, the schedule has %d" % (N_PRETRAINED, len(schedule)))
            if given and schedule_text(schedule) != DEFAULT_SCHEDULE:
                say("WARNING: the pretrained models were trained for the schedule %s; model iterN is used for "
                    "iteration N of this one" % DEFAULT_SCHEDULE)
        else:
            if not schedule:
                raise Usage("give the iteration schedule of the models of %s (or the train job's %s)" % (model_dir, MODELS))
            missing = [i + 1 for i in range(len(schedule))
                       if not os.path.isfile(os.path.join(model_dir, "iter%d" % (i + 1), "model.ckpt"))]
            if missing:
                raise Usage("%s has no models for iteration(s) %s of the schedule" % (model_dir, " ".join(map(str, missing))))
        config = infer_config(opts, run_dir, model_dir, schedule if given or model_dir else [])
        schedule = schedule or parse_schedule(DEFAULT_SCHEDULE)
    if kind == RELION_INPUT and any(not isinstance(s["alignment"], str) and len(s["alignment"]) == 4 for s in schedule):
        say("WARNING: volume warp grids (AxBxCxD) cannot go into RELION's alignment: only the shifts are written back")
    visible, train_devs, recon_devs = device_lists(opts, mode)
    env = environment(opts, visible)
    px = stack_pixel(opts, kind)
    total = len(schedule)
    start = start_iteration(opts, run_dir, mode, total)
    config_path = write_config(sup, opts, job_dir, config)

    if start == 0:  # a new run: the inputs as they are (not what a run stopped half-way left)
        if kind == RELION_INPUT:
            tilt_series = prepare_relion(opts, run_dir)
        else:
            tilt_series = prepare_warp(opts, run_dir, px is not None)
    else:
        tilt_series = [(os.path.splitext(os.path.basename(x))[0], x, len(read_xml(x)["angles"]))
                       for x in sorted(glob.glob(os.path.join(run_dir, "*.xml")))]
        say("continuing after iteration %d of %d" % (start, total))
    prepare = px
    if px is not None:
        if stacks_ready(run_dir, tilt_series, px):
            say("the stacks are there at %s Å: not made again" % num(px))
            prepare = None
        else:
            unlink_stacks(run_dir)
    src = text(opts, "warp_dir").rstrip("/") if kind == WARP_INPUT else ""
    log = os.path.join(job_dir, LOG)

    def summary(running):
        return write_summary(job_dir, run_dir, mode, kind, schedule, iterations_done(run_dir, mode), running)

    if start < total:
        if prepare is not None and kind == WARP_INPUT:
            link_data_directories(run_dir, src)
        cmd = command(opts, mode, config_path, run_dir, start, prepare, model_dir, train_devs, recon_devs)
        say("%s: %d tilt series, iterations %d to %d of %d, GPU(s) %s (log: %s)"
            % (mode, len(tilt_series), start + 1, total, total, visible or "all", _rel(log)))
        if mode == INFER and model_dir is None:
            say("pretrained models from easymode, by Mart So-Last (GPL-3.0; cite its preprint, "
                "https://doi.org/10.64898/2026.05.19.726344)")
        summary(True)
        try:
            proc = sup.start(cmd, log, env)
            seen = start
            while True:
                rc = sup.finished(proc)
                done = iterations_done(run_dir, mode)
                if done != seen:
                    for n in range(seen + 1, done + 1):
                        lo = [v for v, _ in losses(run_dir, n).values() if v == v]
                        say("iteration %d of %d done%s" % (n, total, ", mean final loss %.4f" % (sum(lo) / len(lo))
                                                          if lo else ""))
                    seen = done
                    summary(rc is None)
                if rc is not None:
                    break
                sup.check()
                time.sleep(C.POLL_S)
        except Aborted:
            summary(False)
            raise
        finally:
            if kind == WARP_INPUT:
                restore_data_directories(run_dir)
        summary(False)
        if rc != 0:
            C._show_tail(log)
            raise Usage("miss-alignment %s exited with %s (log: %s). Continue the job to go on after the last "
                        "iteration that finished." % (mode, rc, _rel(log)))
    else:
        say("all %d iterations are done: nothing to run" % total)
    done = iterations_done(run_dir, mode)
    if done < total:
        raise Usage("miss-alignment ended after %d of %d iterations" % (done, total))
    nodes = [(write_summary(job_dir, run_dir, mode, kind, schedule, done, False), NODE_SUMMARY)]
    if mode == TRAIN:
        nodes.insert(0, (write_models(job_dir, run_dir, schedule), NODE_MODELS))
    if kind == RELION_INPUT:
        nodes.insert(0, (write_relion(job_dir, run_dir, opts, os.path.join(run_dir, "iter%d" % total)),
                         NODE_TILT_SERIES))
    else:
        say("the aligned Warp XMLs: %s (each iteration's in iterN/)" % _rel(run_dir))
    return nodes


# ---------------------------------------------------------------------------- main


def run(argv):
    mode, job_dir, threads, opts = parse(argv)
    C.WHO = WHO
    for f in (C.SUCCESS, C.FAILURE, C.ABORTED):
        if os.path.exists(os.path.join(job_dir, f)):
            os.remove(os.path.join(job_dir, f))
    sup = C.Supervisor(job_dir, hint=" (is miss-alignment's conda environment right?)")
    say("cryo-savanna miss-alignment %s, job %s" % (mode, job_dir))
    try:
        C.load_modules(opts)
        nodes = run_job(sup, job_dir, mode, opts)
    except Aborted:
        _touch(os.path.join(job_dir, C.ABORTED))
        return 128 + sup.stopped if sup.stopped else 1
    except Usage as e:
        print("ERROR: " + str(e), file=sys.stderr, flush=True)
        _touch(os.path.join(job_dir, C.FAILURE))
        return 1
    C.write_output_nodes(job_dir, [(_rel(p), t) for p, t in nodes])
    say("done")
    _touch(os.path.join(job_dir, C.SUCCESS))
    return 0


def main():
    C.main(run)


if __name__ == "__main__":
    main()
