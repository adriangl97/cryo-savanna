#!/usr/bin/env python3
# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
#
# Part of cryo-savanna; a copy of it goes into every project that runs its AreTomo3 jobs, and travels with it
# (with runner_common.py, whose helpers it uses).
#
# This program is free software; you can redistribute it and/or modify it under the terms of the GNU
# General Public License as published by the Free Software Foundation; either version 2 of the License,
# or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
# the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public
# License for more details. You should have received a copy of the GNU General Public License along with
# this program; if not, see <https://www.gnu.org/licenses/old-licenses/gpl-2.0.html>.
"""Run AreTomo3 (tilt-series alignment and tomogram reconstruction) as a RELION External job.

cryo-savanna's "Additional external jobs" menu makes External jobs whose executable is

    python3 .cryo-savanna/aretomo_runner.py align

(a copy of this file in the project, beside a copy of runner_common.py, whose STAR, MRC, process and
module helpers it uses). RELION runs it as

    ... --o <job dir> [--in_movies|--in_mics|... F]... --j <threads> --<option> <value> ...

where the options after ``--j`` are the job's settings, written by cryo-savanna into "Additional
arguments". AreTomo3 is run as a program: this file needs nothing but the standard library (Python
3.6+: RELION may start it on a compute node with the system python3).

For each tilt series of a RELION 5 tilt-series set (from MotionCorr, CtfFind, Exclude tilt images or
an alignment job), the job stacks its motion-corrected images (sorted by tilt angle, odd/even halves
too when asked) into inputs/<name>/<name>.mrc with <name>_TLT.txt (tilt angle, acquisition order,
dose of each image), and runs AreTomo3 on it, one tilt series per GPU at a time:

- "Align with AreTomo3" (-Cmd 1): CTF estimation, alignment (global, optionally local), CTF
  correction and reconstruction. The alignment (AreTomo3's .aln) goes back into RELION 5's per-tilt
  STAR files as RELION's own AreTomo wrapper writes it (rlnTomoXTilt 0, rlnTomoYTilt the tilt,
  rlnTomoZRot the tilt axis, rlnTomoX/YShiftAngst the shifts × pixel size); tilts AreTomo3 found dark
  are left out. aligned_tilt_series.star can go into RELION's Reconstruct tomograms, and AreTomo3's
  CTF fit can go into the per-tilt rlnDefocusU/V/Angle.
- "Use the alignment of the input" (-Cmd 2): reconstruction only, from the alignment in the input STAR
  files (written into an .aln for AreTomo3; the local alignment of an earlier AreTomo3 job is kept
  when the tilts are still the same), with their CTF values (as a _CTF.txt).

"Reconstruct tomograms?" No (with "Align with AreTomo3" only): AreTomo3 aligns without reconstructing
(-VolZ 0), and the job writes aligned_tilt_series.star but no tomograms.star.

AreTomo3's tomograms (aretomo/<name>/<name>_Vol.mrc, _EVN_Vol / _ODD_Vol for the halves) are listed
in tomograms.star (rlnTomoReconstructedTomogram, Half1/2, rlnTomoSize[XYZ], rlnTomoTomogramBinning)
for cryo-savanna's tomogram viewer and template matching. aretomo3.star has one row per tilt series
(status, run time, tilt axis, thickness, ...); it and the two STAR files are rewritten as tilt series
finish. Tilt series already done are skipped when the job runs again (continue), except those whose
alignment thickness (-AlignZ) is not the one they were aligned with: the job's "Alignment thickness", or
that of the tilt series in "Alignment thickness of some tilt series" (<rlnTomoName>=<px> ..., which
cryo-savanna's Tomograms view sets). aretomo3.star keeps the thickness each tilt series was aligned with.

"Rotate the tilt axis by 180°?" (and "Rotate the tilt axis of some tilt series": <rlnTomoName>=1 or =0, which
the Tomograms view sets too) runs AreTomo3 -Cmd 4 (AreTomo3 2.0.10 or later), for tilt series whose
tomograms have the wrong hand: it reads an .aln and a _CTF.txt from the folder of the stack, turns the tilt
axis by 180°, writes them into aretomo/<name>/ (the CTF with defocus handedness 1) and reconstructs. With
"Align with AreTomo3" AreTomo3 first aligns without a tomogram (-Cmd 1 -VolZ 0); its alignment and CTF are
kept as inputs/<name>/<name>_Cmd1.aln and _Cmd1_CTF.txt, against which the job tells whether the alignment in
aretomo/<name>/ is rotated. A continue of a job done does only what changed: -Cmd 4 on the tilt series whose
rotation is not the one wanted (no alignment or CTF estimation again; a second -Cmd 4 turns the axis back).
With "Use the alignment of the input" the job runs -Cmd 4 instead of -Cmd 2 for those tilt series (e.g. on
the aligned_tilt_series.star of an earlier AreTomo3 job), and also writes aligned_tilt_series.star. The
rotated alignment goes into the tilt series' STAR files (rlnTomoZRot) and, with "Also flip rlnTomoHand?",
their rlnTomoHand is multiplied by -1. aretomo3.star says which tilt series are rotated.

Like every External job it writes RELION_JOB_EXIT_SUCCESS / _FAILURE / _ABORTED and, before success,
RELION_OUTPUT_NODES.star. RELION_JOB_ABORT_NOW and SIGTERM/SIGINT/SIGHUP (scancel) stop AreTomo3.
"""

import array
import json
import os
import shutil
import statistics
import struct
import sys
import time

if __package__:  # imported from cryo-savanna
    from cryo_savanna import runner_common as C
else:  # run in a project: the copy of runner_common.py beside this one
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import runner_common as C  # type: ignore[no-redef]

Usage, Aborted = C.Usage, C.Aborted
yes, text, number, words, num = C.yes, C.text, C.number, C.words, C.num
_f, _rel, _touch = C._f, C._rel, C._touch

ALIGN, STACK = "align", "_stack"  # _stack: internal, builds the stacks of one tilt series
MODES = (ALIGN,)

SUMMARY = "aretomo3.star"  # one row per tilt series
ALIGNED = "aligned_tilt_series.star"
TOMOGRAMS = "tomograms.star"
INPUTS_DIR, OUT_DIR, TS_DIR, LOG_DIR = "inputs", "aretomo", "tilt_series", "logs"

NODE_SUMMARY = "ProcessData.star.aretomo3.summary"
NODE_ALIGNED = "TomogramGroupMetadata.star.relion.tomo.aretomo3.aligned"
NODE_TOMOGRAMS = "TomogramGroupMetadata.star.relion.tomo.aretomo3.tomograms"

# columns cryo-savanna adds (RELION keeps labels it does not know)
P = "savannaAreTomo"
COL_STATUS, COL_SECONDS, COL_LOG = P + "Status", P + "Seconds", P + "Log"
COL_ALN, COL_TOMOGRAM, COL_TILTS, COL_DARK = P + "Alignment", P + "Tomogram", P + "Tilts", P + "DarkTilts"
COL_AXIS, COL_THICKNESS, COL_ALPHA, COL_BETA = P + "TiltAxis", P + "ThicknessAngst", P + "AlphaOffset", P + "BetaOffset"
COL_CTF_RES = P + "CtfMaxResolution"
COL_ALIGN_Z = P + "AlignZ"  # the -AlignZ a tilt series was aligned with (0: none, AreTomo3 measured it)
COL_ROTATED = P + "TiltAxisRotated"  # 1: the tilt axis of the alignment turned by 180° (-Cmd 4), 0: not
HAND = "rlnTomoHand"
GEN_TS_FILE, GEN_ALN_MODE = P + "TiltSeriesFile", P + "AlignmentMode"  # data_general of aretomo3.star
TOMO_NAME, TS_STAR = "rlnTomoName", "rlnTomoTiltSeriesStarFile"
ALIGN_COLS = ("rlnTomoXTilt", "rlnTomoYTilt", "rlnTomoZRot", "rlnTomoXShiftAngst", "rlnTomoYShiftAngst")
CTF_COLS = ("rlnDefocusU", "rlnDefocusV", "rlnDefocusAngle", "rlnCtfMaxResolution", "rlnCtfFigureOfMerit")
TOMOGRAM_COLS = ("rlnTomoReconstructedTomogram", "rlnTomoReconstructedTomogramDenoised",
                 "rlnTomoReconstructedTomogramHalf1", "rlnTomoReconstructedTomogramHalf2", "rlnTomoSizeX",
                 "rlnTomoSizeY", "rlnTomoSizeZ", "rlnTomoTomogramBinning", "rlnTomoReconstructedTomogramFile")
EVEN, ODD = "rlnMicrographNameEven", "rlnMicrographNameOdd"

# choices of the form (jobdefs/aretomo_jobs.py)
ALIGN_ARETOMO, ALIGN_INPUT = "Align with AreTomo3", "Use the alignment of the input"
AXIS_REFINE, AXIS_FIXED, AXIS_SEARCH = "Refine the nominal angle", "Keep the nominal angle", "Search the full range"
TILTCOR = {"Measure, use it for the alignment only (0)": "0", "Measure, also level the tomogram (1)": "1",
           "Off (-1)": "-1"}
CTF_IF_NONE, CTF_ALWAYS, CTF_NEVER = "When the input has none", "Always (replace the input values)", "Never"
CORR_CTF = {"Local CTF correction (1)": "1", "Phase flip (2)": "2", "None (0)": "0",
            "CTF multiplication, for template matching (3)": "3"}
RECON_SART, RECON_WBP = "SART", "WBP"
FLIP_VOL = {"xyz, flipped (-FlipVol 1)": "1", "xyz, rotated (-FlipVol 2)": "2"}

MRC_MODES = {0: "b", 1: "h", 2: "f", 6: "H", 12: "e"}  # MRC mode -> struct/array type code
_ITEM = {"b": 1, "h": 2, "f": 4, "H": 2, "e": 2}


WHO = "AreTomo3"  # say(): " ++++ AreTomo3: ..."
say = C.say


# ---------------------------------------------------------------------------- tilt series from RELION

def tilt_series_rows(opts):
    """The rows of the input tilt-series set to process (filtered by tomo_names)."""
    star = text(opts, "in_tiltseries")
    if not star or not os.path.isfile(star):
        raise Usage("input tilt-series STAR file not found: %r" % star)
    b = C.loop_block(star, "global")
    for col in (TOMO_NAME, TS_STAR):
        if col not in b.columns:
            raise Usage("%s: no %s (not a RELION 5 tilt-series set)" % (star, col))
    rows = b.dicts()
    names = set(words(opts, "tomo_names"))
    if names:
        missing = names - set(r[TOMO_NAME] for r in rows)
        if missing:
            raise Usage("not in %s: %s" % (star, " ".join(sorted(missing))))
        rows = [r for r in rows if r[TOMO_NAME] in names]
    if not rows:
        raise Usage("%s: no tilt series" % star)
    return star, b.columns, rows


def _image(path):
    """A file name from a STAR file (RELION's ``name:mrc`` suffix dropped)."""
    return path[:-4] if path.endswith(":mrc") else path


def per_tilt(row, sort_col):
    """(columns, tilt rows sorted by ``sort_col``) of a tilt series' own STAR file."""
    star = row[TS_STAR]
    if not os.path.isfile(star):
        raise Usage("%s: tilt-series STAR file not found: %s" % (row[TOMO_NAME], star))
    b = C.loop_block(star, row[TOMO_NAME])
    if "rlnMicrographName" not in b.columns:
        raise Usage("%s: no rlnMicrographName in %s (a tilt series before motion correction? Use the "
                    "output of MotionCorr, CtfFind or Exclude tilt images)" % (row[TOMO_NAME], star))
    if sort_col not in b.columns:
        raise Usage("%s: no %s in %s" % (row[TOMO_NAME], sort_col, star))
    tilts = b.dicts()
    for t in tilts:
        if _f(t, sort_col) is None:
            raise Usage("%s: a tilt without a %s in %s" % (row[TOMO_NAME], sort_col, star))
    tilts.sort(key=lambda t: _f(t, sort_col))
    return b.columns, tilts


def doses(tilts):
    """(acquisition order from 1, dose of each image in e/Å²) from rlnMicrographPreExposure: the
    exposure until the next image (the last one gets the median of the others); 0 without it."""
    pre = [_f(t, "rlnMicrographPreExposure") for t in tilts]
    n = len(tilts)
    if any(p is None for p in pre):
        return list(range(1, n + 1)), [0.0] * n
    order = sorted(range(n), key=lambda i: (pre[i], i))
    acq, dose = [0] * n, [0.0] * n
    steps = [pre[order[k + 1]] - pre[order[k]] for k in range(n - 1)]
    last = statistics.median(steps) if steps else 0.0
    for k, i in enumerate(order):
        acq[i] = k + 1
        dose[i] = max(0.0, steps[k] if k < len(steps) else last)
    return acq, dose


def pixel_size(row, opts, first_image):
    v = number(opts, "angpix", what="Tilt-series pixel size")
    if v:
        return v
    v = _f(row, "rlnTomoTiltSeriesPixelSize")
    if v:
        return v
    v = mrc_info(first_image)["angpix"]
    if v > 0:
        return v
    raise Usage("%s: no pixel size (rlnTomoTiltSeriesPixelSize, MRC header): give it in the job" % row[TOMO_NAME])


def optics(row, tilts):
    """(voltage kV, Cs mm, amplitude contrast) of a tilt series, from its row or its first tilt."""
    out = []
    for label, default in (("rlnVoltage", None), ("rlnSphericalAberration", None), ("rlnAmplitudeContrast", 0.07)):
        v = _f(row, label)
        if v is None and tilts:
            v = _f(tilts[0], label)
        if v is None:
            v = default
        if v is None:
            raise Usage("%s: no %s in the tilt-series set" % (row[TOMO_NAME], label))
        out.append(v)
    return out


# ---------------------------------------------------------------------------- MRC stacks

def mrc_info(path):
    """nx, ny, nz, mode, data offset, voxel size of a little-endian MRC file."""
    with open(path, "rb") as fh:
        h = fh.read(1024)
    if len(h) < 1024:
        raise Usage("%s: not an MRC file" % path)
    nx, ny, nz, mode = struct.unpack("<4i", h[:16])
    if not (0 < nx < 1 << 20 and 0 < ny < 1 << 20 and 0 < nz < 1 << 20):
        raise Usage("%s: not a little-endian MRC file" % path)
    mx = struct.unpack("<i", h[28:32])[0]
    cx = struct.unpack("<f", h[40:44])[0]
    nsymbt = struct.unpack("<i", h[92:96])[0]
    return {"nx": nx, "ny": ny, "nz": nz, "mode": mode, "offset": 1024 + max(0, nsymbt),
            "angpix": cx / mx if mx else 0.0}


def _header(nx, ny, nz, mode, angpix):
    h = bytearray(1024)
    struct.pack_into("<10i", h, 0, nx, ny, nz, mode, 0, 0, 0, nx, ny, nz)
    struct.pack_into("<3f", h, 40, nx * angpix, ny * angpix, nz * angpix)
    struct.pack_into("<3f", h, 52, 90.0, 90.0, 90.0)
    struct.pack_into("<3i", h, 64, 1, 2, 3)
    struct.pack_into("<i", h, 108, 20140)  # NVERSION (word 28; word 27, at 104, is EXTTYP)
    h[208:212] = b"MAP "
    h[212:216] = b"\x44\x44\x00\x00"  # little-endian machine stamp
    return bytes(h)


def _convert(data, code, out_code):
    """Raw image bytes of one MRC mode as those of another (float32 for float16 / int8 input)."""
    if code == out_code:
        return data
    try:
        import numpy as np  # fast, when the python running the job has it
        dt = {"b": "<i1", "h": "<i2", "f": "<f4", "H": "<u2", "e": "<f2"}
        return np.frombuffer(data, dtype=dt[code]).astype(dt[out_code]).tobytes()
    except ImportError:
        pass
    out = array.array(out_code)
    step = 1 << 20
    size = _ITEM[code]
    for start in range(0, len(data), step * size):
        chunk = data[start:start + step * size]
        out.extend(struct.unpack("<%d%s" % (len(chunk) // size, code), chunk))
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def build_stack(images, out, angpix):
    """One MRC stack of 2D images (in this order), float32 unless all of them are int16 / uint16 /
    float32 (the modes AreTomo3 reads)."""
    infos = [mrc_info(p) for p in images]
    nx, ny = infos[0]["nx"], infos[0]["ny"]
    for p, i in zip(images, infos):
        if i["nz"] != 1 or (i["nx"], i["ny"]) != (nx, ny):
            raise Usage("%s: %d×%d×%d, not a %d×%d image like the first of the tilt series"
                        % (p, i["nx"], i["ny"], i["nz"], nx, ny))
        if i["mode"] not in MRC_MODES:
            raise Usage("%s: MRC mode %d cannot be read" % (p, i["mode"]))
    modes = set(i["mode"] for i in infos)
    mode = infos[0]["mode"] if len(modes) == 1 and infos[0]["mode"] in (1, 2, 6) else 2
    tmp = "%s.%d.tmp" % (out, os.getpid())
    with open(tmp, "wb") as fh:
        fh.write(_header(nx, ny, len(images), mode, angpix))
        for p, i in zip(images, infos):
            code = MRC_MODES[i["mode"]]
            with open(p, "rb") as src:
                src.seek(i["offset"])
                data = src.read(nx * ny * _ITEM[code])
            if len(data) < nx * ny * _ITEM[code]:
                raise Usage("%s: the file is shorter than its header says" % p)
            fh.write(_convert(data, code, MRC_MODES[mode]))
    os.replace(tmp, out)


def run_stack(spec_file):
    """The internal _stack command: the stacks of one tilt series, from a JSON spec."""
    with open(spec_file) as fh:
        spec = json.load(fh)
    for s in spec["stacks"]:
        t0 = time.time()
        build_stack(s["images"], s["out"], spec["angpix"])
        say("%s: %d images in %.0f s" % (s["out"], len(s["images"]), time.time() - t0))
    return 0


# ---------------------------------------------------------------------------- AreTomo3's files

def read_aln(path):
    """AreTomo3's .aln: {"header": {key: value}, "dark": [(index, section, tilt)], "rows": [{sec, rot,
    tx, ty, tilt}], "local": [lines], "patches": n}. Section indices are made 1-based (older files
    have 0-based ones)."""
    header, dark, rows, local, in_local = {}, [], [], [], False
    with open(path, "r", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                body = line[1:].strip()
                if body.startswith("Local Alignment"):
                    in_local = True
                elif "=" in body:
                    k, v = body.split("=", 1)
                    k, v = k.strip(), v.strip()
                    if k == "DarkFrame":
                        w = v.split()
                        dark.append((int(w[0]), int(w[1]), float(w[2])))
                    else:
                        header[k] = v
                continue
            w = line.split()
            if in_local:
                local.append(raw.rstrip("\n"))
            elif len(w) >= 10:
                rows.append({"sec": int(w[0]), "rot": float(w[1]), "tx": float(w[3]), "ty": float(w[4]),
                             "tilt": float(w[9])})
    if rows and min(r["sec"] for r in rows) == 0 or dark and min(d[1] for d in dark) == 0:
        for r in rows:
            r["sec"] += 1
        dark = [(i, s + 1, t) for i, s, t in dark]
    try:
        patches = int(header.get("NumPatches", "0").split()[0])
    except (ValueError, IndexError):
        patches = 0
    return {"header": header, "dark": dark, "rows": rows, "local": local, "patches": patches}


def _header_number(aln, key):
    try:
        return float(aln["header"].get(key, "").split()[0])
    except (ValueError, IndexError):
        return None


def write_aln(path, size, rows, patches=0, local=(), thickness=0, alpha=0.0, beta=0.0):
    """An .aln for AreTomo3 -Cmd 2. rows: (section, tilt axis, x shift px, y shift px, tilt)."""
    out = ["# AreTomo Alignment / Priims bprmMn", "# RawSize = %d %d %d" % tuple(size),
           "# NumPatches = %d" % patches, "# AlphaOffset = %8.2f" % alpha, "# BetaOffset = %8.2f" % beta,
           "# Thickness = %d" % thickness,
           "# SEC     ROT         GMAG       TX          TY      SMEAN     SFIT    SCALE     BASE     TILT"]
    for sec, rot, tx, ty, tilt in rows:
        out.append("%5d  %9.4f  %9.5f  %9.3f  %9.3f  %7.2f  %7.2f  %7.2f  %7.2f  %8.2f"
                   % (sec, rot, 1.0, tx, ty, 1.0, 1.0, 1.0, 0.0, tilt))
    if patches:
        out.append("# Local Alignment")
        out += list(local)
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")


def read_ctf(path):
    """AreTomo3's _CTF.txt: [(defocus 1 Å, defocus 2 Å, azimuth °, phase shift rad, score, resolution Å)]."""
    out = []
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            w = line.split()
            if not w or w[0].startswith("#") or len(w) < 7:
                continue
            try:
                out.append(tuple(float(x) for x in w[1:7]))
            except ValueError:
                continue
    return out


def write_ctf(path, tilts):
    """A _CTF.txt for AreTomo3 -Cmd 2 from RELION's per-tilt CTF (None when a tilt has none)."""
    lines = ["# Columns: #1 micrograph number; #2 - defocus 1 [A]; #3 - defocus 2; #4 - azimuth of "
             "astigmatism; #5 - additional phase shift [radian]; #6 - cross correlation; #7 - spacing (in "
             "Angstroms) up to which CTF rings were fit successfully; #8 - dfHand"]
    for i, t in enumerate(tilts):
        u, v, a = _f(t, "rlnDefocusU"), _f(t, "rlnDefocusV"), _f(t, "rlnDefocusAngle")
        if u is None:
            return False
        phase = (_f(t, "rlnPhaseShift") or 0.0) * 0.017453293
        lines.append("%4d   %8.2f  %8.2f  %8.2f  %9.4f  %8.4f  %8.4f  %3d"
                     % (i + 1, u, v if v is not None else u, a or 0.0, phase, _f(t, "rlnCtfFigureOfMerit") or 0.0,
                        _f(t, "rlnCtfMaxResolution") or 0.0, 1))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return True


def write_tlt(path, angles, acq, dose):
    with open(path, "w") as fh:
        fh.write("".join("%8.2f  %4d  %8.2f\n" % (a, q, d) for a, q, d in zip(angles, acq, dose)))


# ---------------------------------------------------------------------------- one tilt series

def reconstruct(opts):
    """Whether AreTomo3 reconstructs tomograms ("Reconstruct tomograms?"; jobs from before the option: yes)."""
    return opts.get("do_recon", "Yes") != "No"


def _paths(job_dir, name):
    inp, out = os.path.join(job_dir, INPUTS_DIR, name), os.path.join(job_dir, OUT_DIR, name)
    return {"in": inp, "out": out, "stack": os.path.join(inp, name + ".mrc"),
            "even": os.path.join(inp, name + "_EVN.mrc"), "odd": os.path.join(inp, name + "_ODD.mrc"),
            "tlt": os.path.join(inp, name + "_TLT.txt"), "in_aln": os.path.join(inp, name + ".aln"),
            "in_ctf": os.path.join(inp, name + "_CTF.txt"), "aln": os.path.join(out, name + ".aln"),
            "ref_aln": os.path.join(inp, name + "_Cmd1.aln"), "ref_ctf": os.path.join(inp, name + "_Cmd1_CTF.txt"),
            "ctf": os.path.join(out, name + "_CTF.txt"), "vol": os.path.join(out, name + "_Vol.mrc"),
            "vol_even": os.path.join(out, name + "_EVN_Vol.mrc"), "vol_odd": os.path.join(out, name + "_ODD_Vol.mrc"),
            "star": os.path.join(job_dir, TS_DIR, name + ".star"), "spec": os.path.join(inp, "stacks.json"),
            "log": os.path.join(job_dir, LOG_DIR, name + ".log")}


def prepare(row, opts, job_dir):
    """What one tilt series needs: its tilts (sorted), pixel size, optics, halves; checks the inputs."""
    name = row[TOMO_NAME]
    use_input = text(opts, "alignment") == ALIGN_INPUT
    columns, tilts = per_tilt(row, "rlnTomoYTilt" if use_input else "rlnTomoNominalStageTiltAngle")
    if len(tilts) < 7:
        raise Usage("%s: %d tilts; AreTomo3 needs at least 7" % (name, len(tilts)))
    if use_input:
        missing = [c for c in ALIGN_COLS if c not in columns]
        if missing:
            raise Usage("%s: the input has no alignment (%s): use 'Align with AreTomo3', or a tilt-series set "
                        "of an alignment job" % (name, ", ".join(missing)))
    images = [_image(t["rlnMicrographName"]) for t in tilts]
    for p in images:
        if not os.path.isfile(p):
            raise Usage("%s: tilt image not found: %s" % (name, p))
    halves = None
    if yes(opts, "do_halves") and reconstruct(opts):
        if EVEN not in columns or ODD not in columns:
            raise Usage("%s: no %s / %s in its STAR file (MotionCorr's 'Save images for denoising?'), or "
                        "switch off 'Odd/even tomograms'" % (name, EVEN, ODD))
        halves = ([_image(t[EVEN]) for t in tilts], [_image(t[ODD]) for t in tilts])
        for p in halves[0] + halves[1]:
            if not os.path.isfile(p):
                raise Usage("%s: half image not found: %s" % (name, p))
    px = pixel_size(row, opts, images[0])
    kv, cs, ac = optics(row, tilts)
    axis = number(opts, "tilt_axis", what="Tilt axis angle")
    if axis is None:
        axis = _f(tilts[0], "rlnTomoNominalTiltAxisAngle")
    if axis is None:
        axis = _f(row, "rlnTomoNominalTiltAxisAngle")
    return {"name": name, "row": row, "columns": columns, "tilts": tilts, "images": images, "halves": halves,
            "angpix": px, "kv": kv, "cs": cs, "ac": ac, "axis": axis, "paths": _paths(job_dir, name)}


def stack_spec(ts):
    """The JSON spec of the _stack command for a tilt series (written next to its stacks)."""
    p = ts["paths"]
    stacks = [{"images": ts["images"], "out": p["stack"]}]
    if ts["halves"]:
        stacks += [{"images": ts["halves"][0], "out": p["even"]}, {"images": ts["halves"][1], "out": p["odd"]}]
    return {"angpix": ts["angpix"], "stacks": stacks}


def write_inputs(ts, opts):
    """inputs/<name>/: the _TLT.txt, the stacks' spec, and for -Cmd 2 the .aln and _CTF.txt."""
    p = ts["paths"]
    for d in (p["in"], p["out"]):
        if not os.path.isdir(d):
            os.makedirs(d)
    tilts = ts["tilts"]
    acq, dose = doses(tilts)
    use_input = text(opts, "alignment") == ALIGN_INPUT
    angles = [_f(t, "rlnTomoYTilt" if use_input else "rlnTomoNominalStageTiltAngle") for t in tilts]
    write_tlt(p["tlt"], angles, acq, dose)
    with open(p["spec"], "w") as fh:
        json.dump(stack_spec(ts), fh, indent=1)
    ts["notes"] = []
    if not use_input:
        return
    # the input's alignment as an .aln (the local alignment of the AreTomo3 job it came from, if the
    # tilts are still those it aligned)
    info = mrc_info(ts["images"][0])
    px = ts["angpix"]
    rows = [(i + 1, _f(t, "rlnTomoZRot"), _f(t, "rlnTomoXShiftAngst") / px, _f(t, "rlnTomoYShiftAngst") / px,
             _f(t, "rlnTomoYTilt")) for i, t in enumerate(tilts)]
    if any(abs(_f(t, "rlnTomoXTilt") or 0.0) > 0.5 for t in tilts):
        ts["notes"].append("rlnTomoXTilt is not 0: AreTomo3 has no x tilt, it is left out")
    patches, local, thickness, alpha, beta = 0, [], 0, 0.0, 0.0
    old = ts["row"].get(COL_ALN, "")
    if old and os.path.isfile(old):
        aln = read_aln(old)
        same = len(aln["rows"]) == len(rows) and all(abs(a["tilt"] - r[4]) < 0.05 for a, r in zip(aln["rows"], rows))
        thickness = int(_header_number(aln, "Thickness") or 0)
        alpha, beta = _header_number(aln, "AlphaOffset") or 0.0, _header_number(aln, "BetaOffset") or 0.0
        if same and aln["patches"]:
            patches, local = aln["patches"], aln["local"]
            ts["notes"].append("local alignment (%d patches) from %s" % (patches, old))
        elif aln["patches"]:
            ts["notes"].append("the tilts differ from those of %s: its local alignment is not used" % old)
    if not thickness and number(opts, "vol_z", int) is None:
        raise Usage("%s: no sample thickness from an AreTomo3 alignment: give the tomogram thickness" % ts["name"])
    write_aln(p["in_aln"], (info["nx"], info["ny"], len(tilts)), rows, patches, local, thickness, alpha, beta)
    if not write_ctf(p["in_ctf"], tilts):
        if os.path.exists(p["in_ctf"]):
            os.remove(p["in_ctf"])
        ts["notes"].append("no CTF values (rlnDefocusU) in the input: the tomogram is not CTF-corrected")


def per_series(opts, key, what=""):
    """{tilt series: whole number >= 0} of an option written as "name=value name=value ..."."""
    out = {}
    for w in words(opts, key):
        name, sep, v = w.rpartition("=")
        try:
            val = int(v)
        except ValueError:
            val = None
        if not sep or not name or val is None or val < 0:
            raise Usage("%s: %r is not <rlnTomoName>=<whole number>" % (what or key, w))
        out[name] = val
    return out


def align_z(opts, name=None):
    """The -AlignZ of a tilt series (px): its own (tomo_align_z), else the job's; 0: none (measured)."""
    own = per_series(opts, "tomo_align_z", "Alignment thickness of some tilt series")
    if name in own:
        return own[name]
    return number(opts, "align_z", int, what="Alignment thickness") or 0


def previous_align_z(job_dir):
    """{tilt series: the -AlignZ it was aligned with (None: not known)} from the aretomo3.star of an
    earlier run of the job; None if that has no such column (none yet, or an older cryo-savanna's)."""
    path = os.path.join(job_dir, SUMMARY)
    if not os.path.isfile(path):
        return None
    try:
        b = C.loop_block(path, "global")
    except (OSError, ValueError, KeyError, Usage):
        return None
    if COL_ALIGN_Z not in b.columns or TOMO_NAME not in b.columns:
        return None
    out = {}  # type: dict
    for r in b.dicts():
        try:
            out[r[TOMO_NAME]] = int(float(r[COL_ALIGN_Z]))
        except (ValueError, TypeError):
            out[r[TOMO_NAME]] = None
    return out


def rotate_axis(opts, name=None):
    """Whether the tilt axis of a tilt series is to be turned by 180° (-Cmd 4): its own setting
    (tomo_rotate_axis), else the job's (rotate_axis)."""
    own = per_series(opts, "tomo_rotate_axis", "Rotate the tilt axis of some tilt series")
    for k, v in own.items():
        if v > 1:
            raise Usage("Rotate the tilt axis of some tilt series: %s=%d, not 1 (rotate) or 0 (not)" % (k, v))
    if name in own:
        return own[name] == 1
    return yes(opts, "rotate_axis")


def _axis_turned(aln, ref):
    """Whether the tilt axis of the .aln ``aln`` is that of the .aln ``ref`` turned by 180° (False when
    either is missing)."""
    if not (os.path.isfile(aln) and os.path.isfile(ref)):
        return False
    ref_rot = dict((r["sec"], r["rot"]) for r in read_aln(ref)["rows"])
    diffs = [abs((r["rot"] - ref_rot[r["sec"]] + 180.0) % 360.0 - 180.0)
             for r in read_aln(aln)["rows"] if r["sec"] in ref_rot]
    return bool(diffs) and statistics.mean(diffs) > 90.0


def axis_rotated(ts, opts):
    """Whether the alignment in aretomo/<name>/ is rotated by -Cmd 4: against the input's alignment
    (inputs/<name>/<name>.aln) when the job reconstructs with it, else against AreTomo3's own (-Cmd 1,
    kept as inputs/<name>/<name>_Cmd1.aln)."""
    p = ts["paths"]
    return _axis_turned(p["aln"], p["in_aln"] if text(opts, "alignment") == ALIGN_INPUT else p["ref_aln"])


def _copy(src, dst, what=None):
    """src to dst (atomically); a missing src: an error, or nothing when ``what`` is None."""
    if not os.path.isfile(src):
        if what is None:
            return
        raise Usage("%s not found: %s" % (what, src))
    tmp = "%s.%d.tmp" % (dst, os.getpid())
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _remove(*paths):
    for f in paths:
        if os.path.exists(f):
            os.remove(f)


def _pair_words(opts, key, what, count=2, kind=float):
    w = words(opts, key)
    if not w:
        return []
    if len(w) > count:
        raise Usage("%s: at most %d numbers (got %r)" % (what, count, text(opts, key)))
    try:
        return [num(kind(x)) for x in w]
    except ValueError:
        raise Usage("%s: numbers, e.g. %s (got %r)" % (what, " ".join(["4"] * count), text(opts, key)))


def binnings(opts):
    b = _pair_words(opts, "at_bin", "Binning", 3) or ["4"]
    if float(b[0]) < 1:
        raise Usage("Binning: 1 or more (got %s)" % b[0])
    return b


def aretomo_command(opts, ts, gpu, step=None):
    """The AreTomo3 command line for one tilt series. ``step``: "1" (align; and reconstruct, unless the tilt
    axis is rotated afterwards), "2" (reconstruct with the input's alignment) or "4" (turn the tilt axis of
    the .aln beside the stack by 180° and reconstruct); default: 2 when the job uses the input's alignment,
    else 1."""
    p = ts["paths"]
    use_input = text(opts, "alignment") == ALIGN_INPUT
    step = step or ("2" if use_input else "1")
    cmd = words(opts, "aretomo_exe") or ["AreTomo3"]
    cmd += ["-InPrefix", p["stack"], "-InSuffix", ".mrc", "-OutDir", p["out"] + "/", "-Cmd", step,
            "-Gpu", str(gpu), "-PixSize", num(round(ts["angpix"], 5)), "-kV", str(int(round(ts["kv"]))),
            "-Cs", num(ts["cs"]), "-AmpContrast", num(ts["ac"]), "-SplitSum", "1" if ts["halves"] else "0"]
    if step == "4" and not use_input:  # the tilt-angle offset, for the levelling of the tomogram (-TiltCor 1)
        tc = TILTCOR.get(text(opts, "tilt_cor"), "0")
        offset = number(opts, "tilt_offset", what="Tilt angle offset")
        cmd += ["-TiltCor", tc] + ([num(offset)] if offset is not None and tc != "-1" else [])
    if step == "1":
        mode = text(opts, "tilt_axis_mode") or AXIS_REFINE
        if mode != AXIS_SEARCH:
            if ts["axis"] is None:
                raise Usage("%s: no rlnTomoNominalTiltAxisAngle: give the tilt axis angle, or search the full "
                            "range" % ts["name"])
            cmd += ["-TiltAxis", num(round(ts["axis"], 3))] + (["-1"] if mode == AXIS_FIXED else [])
        z = align_z(opts, ts["name"])
        if z:
            cmd += ["-AlignZ", str(z)]
        patch = _pair_words(opts, "at_patch", "Local alignment patches", 2, int)
        if patch and patch != ["0", "0"] and patch != ["0"]:
            if len(patch) != 2:
                raise Usage("Local alignment patches: two numbers (x y), e.g. 4 4")
            cmd += ["-AtPatch"] + patch
        tc = TILTCOR.get(text(opts, "tilt_cor"), "0")
        offset = number(opts, "tilt_offset", what="Tilt angle offset")
        cmd += ["-TiltCor", tc] + ([num(offset)] if offset is not None and tc != "-1" else [])
        dark = number(opts, "dark_tol", what="Dark image tolerance")
        if dark is not None:
            cmd += ["-DarkTol", num(dark)]
        phase = _pair_words(opts, "ext_phase", "Phase shift and search range", 2)
        if phase:
            cmd += ["-ExtPhase"] + phase
    if not reconstruct(opts) or (step == "1" and rotate_axis(opts, ts["name"])):
        # alignment only: -VolZ 0, no tomogram (the rotation, -Cmd 4, reconstructs it)
        cmd += ["-VolZ", "0", "-AtBin"] + binnings(opts)
        _check_lengths(ts)
        return cmd + words(opts, "aretomo_args")
    vol_z = number(opts, "vol_z", int, what="Tomogram thickness")
    cmd += ["-VolZ", str(vol_z if vol_z else -1)]
    ext = number(opts, "ext_z", int, what="Extra thickness")
    if not vol_z and ext is not None:
        cmd += ["-ExtZ", str(ext)]
    cmd += ["-AtBin"] + binnings(opts)
    cmd += ["-CorrCTF", CORR_CTF.get(text(opts, "corr_ctf"), "1")]
    if text(opts, "recon_method") == RECON_WBP:
        cmd += ["-Wbp", "1"]
    else:
        sart = _pair_words(opts, "sart", "SART iterations and projections per subset", 2, int)
        if sart:
            cmd += ["-Sart"] + sart
    rng = _pair_words(opts, "recon_range", "Tilt range for the reconstruction", 2)
    if rng:
        if len(rng) != 2:
            raise Usage("Tilt range for the reconstruction: two angles, e.g. -60 60")
        cmd += ["-ReconRange"] + rng
    cmd += ["-FlipVol", FLIP_VOL.get(text(opts, "flip_vol"), "1")]
    if yes(opts, "flip_int"):
        cmd += ["-FlipInt", "1"]
    _check_lengths(ts)
    return cmd + words(opts, "aretomo_args")


def _check_lengths(ts):
    for path in (ts["paths"]["stack"], ts["paths"]["out"]):
        if len(path) > 200:
            raise Usage("%s: AreTomo3 keeps file names in 256 characters: %s is too long" % (ts["name"], path))


def collect(ts, opts):
    """After AreTomo3: the tilt series' STAR file with the alignment (and CTF), and its row values."""
    p, tilts, px = ts["paths"], ts["tilts"], ts["angpix"]
    use_input = text(opts, "alignment") == ALIGN_INPUT
    cols = list(ts["columns"])
    info = {}
    if use_input and not ts.get("rotated"):
        kept = [dict(t) for t in tilts]
        info.update({"aln": _rel(p["in_aln"]), "dark": 0})
        aln = read_aln(p["in_aln"])
    else:
        if not os.path.isfile(p["aln"]):
            raise Usage("%s: AreTomo3 wrote no alignment (%s)" % (ts["name"], p["aln"]))
        aln = read_aln(p["aln"])
        by_sec = dict((r["sec"], r) for r in aln["rows"])
        for c in ALIGN_COLS:
            if c not in cols:
                cols.append(c)
        kept, sections = [], []
        for i, t in enumerate(tilts):
            r = by_sec.get(i + 1)
            if r is None:
                continue  # dark: AreTomo3 left it out
            t = dict(t)
            t.update({"rlnTomoXTilt": 0.0, "rlnTomoYTilt": r["tilt"], "rlnTomoZRot": r["rot"],
                      "rlnTomoXShiftAngst": r["tx"] * px, "rlnTomoYShiftAngst": r["ty"] * px})
            kept.append(t)
            sections.append(i)
        if not kept:
            raise Usage("%s: no tilt in AreTomo3's alignment %s" % (ts["name"], p["aln"]))
        info.update({"aln": _rel(p["aln"]), "dark": len(tilts) - len(kept)})
        if info["dark"]:
            say("%s: %d dark tilt(s) left out: %s" % (ts["name"], info["dark"], " ".join(
                "%.1f" % (_f(t, "rlnTomoNominalStageTiltAngle") or _f(t, "rlnTomoYTilt") or 0.0)
                for i, t in enumerate(tilts) if i not in sections)))
        if not use_input:  # with the input's alignment, its CTF values stay
            _ctf_into(ts, opts, kept, sections, cols, aln, info)
    info["axis"] = statistics.mean(r["rot"] for r in aln["rows"]) if aln["rows"] else None
    thick = _header_number(aln, "Thickness")
    info["thickness"] = thick * px if thick else None
    info["alpha"], info["beta"] = _header_number(aln, "AlphaOffset"), _header_number(aln, "BetaOffset")
    info["tilts"] = len(kept)
    d = os.path.dirname(p["star"])
    if not os.path.isdir(d):
        os.makedirs(d)
    C.write_star(p["star"], [(ts["name"], None, cols, [[t.get(c, "") for c in cols] for t in kept])])
    return info


def _ctf_into(ts, opts, kept, sections, cols, aln, info):
    """AreTomo3's CTF fit in the kept tilts, as the form asks (When the input has none / Always / Never)."""
    policy = text(opts, "ctf_to_star") or CTF_IF_NONE
    p = ts["paths"]
    if not os.path.isfile(p["ctf"]):
        return
    fits = read_ctf(p["ctf"])
    if len(fits) == len(ts["tilts"]):  # one per input image
        mine = [fits[i] for i in sections]
    elif len(fits) == len(aln["rows"]) == len(kept):  # one per image after dark ones went
        mine = fits
    else:
        say("%s: %d CTF fits for %d tilts: AreTomo3's CTF is not used" % (ts["name"], len(fits), len(ts["tilts"])))
        return
    res = sorted(f[5] for f in mine if f[5] > 0)
    info["ctf_res"] = res[len(res) // 2] if res else None
    has = "rlnDefocusU" in ts["columns"] and all(_f(t, "rlnDefocusU") for t in kept)
    if policy == CTF_NEVER or (policy == CTF_IF_NONE and has):
        return
    phase = any(abs(f[3]) > 1e-6 for f in mine)
    for c in CTF_COLS + (("rlnPhaseShift",) if phase else ()):
        if c not in cols:
            cols.append(c)
    for t, (d1, d2, az, ph, score, r) in zip(kept, mine):
        t.update({"rlnDefocusU": d1, "rlnDefocusV": d2, "rlnDefocusAngle": az, "rlnCtfMaxResolution": r,
                  "rlnCtfFigureOfMerit": score})
        if phase:
            t["rlnPhaseShift"] = ph / 0.017453293


def tomogram_values(ts, opts):
    """The tomograms.star values of a tilt series: tomograms, sizes in tilt-series pixels, binning."""
    p = ts["paths"]
    if not os.path.isfile(p["vol"]):
        raise Usage("%s: AreTomo3 wrote no tomogram (%s)" % (ts["name"], p["vol"]))
    v = mrc_info(p["vol"])
    binning = float(binnings(opts)[0])
    if v["angpix"] > 0 and ts["angpix"]:
        binning = round(v["angpix"] / ts["angpix"], 3) or binning
    out = {"rlnTomoReconstructedTomogram": _rel(p["vol"]), "rlnTomoTomogramBinning": num(binning),
           "rlnTomoSizeX": str(int(round(v["nx"] * binning))), "rlnTomoSizeY": str(int(round(v["ny"] * binning))),
           "rlnTomoSizeZ": str(int(round(v["nz"] * binning))), "rlnTomoTiltSeriesPixelSize": num(round(ts["angpix"], 5))}
    if ts["halves"] and os.path.isfile(p["vol_even"]) and os.path.isfile(p["vol_odd"]):
        out["rlnTomoReconstructedTomogramHalf1"] = _rel(p["vol_even"])
        out["rlnTomoReconstructedTomogramHalf2"] = _rel(p["vol_odd"])
    return out


def remove_stacks(ts):
    for k in ("stack", "even", "odd"):
        f = ts["paths"][k]
        if os.path.exists(f):
            os.remove(f)


# ---------------------------------------------------------------------------- the job's tables

def writes_aligned(job_dir, opts, rows):
    """Whether the job writes aligned_tilt_series.star: when AreTomo3 aligns, or the job rotates the tilt
    axis of the input's alignment (or did so before: the file is kept up to date)."""
    if text(opts, "alignment") != ALIGN_INPUT:
        return True
    return any(rotate_axis(opts, r[TOMO_NAME]) for r in rows) or os.path.isfile(os.path.join(job_dir, ALIGNED))


def write_tables(job_dir, opts, columns, rows, state):
    """aretomo3.star (every tilt series), aligned_tilt_series.star and tomograms.star (those done)."""
    extra = [COL_STATUS, COL_SECONDS, COL_LOG, COL_ALN, COL_TOMOGRAM, COL_TILTS, COL_DARK, COL_AXIS,
             COL_THICKNESS, COL_ALPHA, COL_BETA, COL_CTF_RES, COL_ALIGN_Z, COL_ROTATED]
    summary_cols = [TOMO_NAME] + extra
    table = []
    for r in rows:
        s = state[r[TOMO_NAME]]
        i = s.get("info", {})

        def v(x, fmt="%.2f"):
            return "" if x is None else fmt % x
        table.append([r[TOMO_NAME], s["status"], "%.0f" % s.get("seconds", 0), s["log"], i.get("aln", ""),
                      s.get("tomo", {}).get("rlnTomoReconstructedTomogram", ""), i.get("tilts", ""), i.get("dark", ""),
                      v(i.get("axis")), v(i.get("thickness"), "%.1f"), v(i.get("alpha")), v(i.get("beta")),
                      v(i.get("ctf_res")), v(s.get("align_z"), "%d"),
                      "" if s.get("rotated") is None else ("1" if s["rotated"] else "0")])
    general = {GEN_TS_FILE: text(opts, "in_tiltseries"), GEN_ALN_MODE: text(opts, "alignment") or ALIGN_ARETOMO}
    C.write_star(os.path.join(job_dir, SUMMARY), [("general", general, None, None), ("global", None, summary_cols, table)])

    done = [r for r in rows if state[r[TOMO_NAME]]["status"] == "done"]
    base = [c for c in columns if c not in TOMOGRAM_COLS and not c.startswith("savannaPytom") and c != COL_ALN]
    for c in ("rlnTomoTiltSeriesPixelSize",):
        if c not in base:
            base.append(c)
    flip_hand = yes(opts, "flip_hand")

    def rows_of(cols, add):
        out = []
        for r in done:
            s = state[r[TOMO_NAME]]
            vals = dict(r)
            vals[TS_STAR] = _rel(s["star"])
            vals["rlnTomoTiltSeriesPixelSize"] = s.get("tomo", {}).get("rlnTomoTiltSeriesPixelSize",
                                                                       vals.get("rlnTomoTiltSeriesPixelSize", ""))
            vals[COL_ALN] = s.get("info", {}).get("aln", "")
            if flip_hand and s.get("rotated") and _f(vals, HAND) is not None:
                vals[HAND] = num(-_f(vals, HAND))
            if add:
                vals.update(s.get("tomo", {}))
            out.append([vals.get(c, "") for c in cols])
        return out
    if writes_aligned(job_dir, opts, rows):
        cols = base + [COL_ALN]
        C.write_star(os.path.join(job_dir, ALIGNED), [("global", None, cols, rows_of(cols, False))])
    if not reconstruct(opts):
        return
    halves = any("rlnTomoReconstructedTomogramHalf1" in state[r[TOMO_NAME]].get("tomo", {}) for r in done)
    cols = base + [COL_ALN, "rlnTomoReconstructedTomogram", "rlnTomoSizeX", "rlnTomoSizeY", "rlnTomoSizeZ",
                   "rlnTomoTomogramBinning"]
    if halves:
        cols += ["rlnTomoReconstructedTomogramHalf1", "rlnTomoReconstructedTomogramHalf2"]
    C.write_star(os.path.join(job_dir, TOMOGRAMS), [("global", None, cols, rows_of(cols, True))])


# ---------------------------------------------------------------------------- the job

def check_executable(opts):
    exe = (words(opts, "aretomo_exe") or ["AreTomo3"])[0]
    if os.sep in exe:
        ok = os.path.isfile(exe) and os.access(exe, os.X_OK)
    else:
        ok = shutil.which(exe) is not None
    if not ok:
        raise Usage("AreTomo3 not found: %r (set 'AreTomo3 executable' on the Compute tab, or load its module "
                    "in 'Modules')" % exe)


def picking_warnings(opts):
    """Settings whose tomograms are not in RELION's frame: particles picked in them (e.g. by template
    matching) may land in the wrong place when RELION extracts subtomograms from the aligned tilt series."""
    out = []  # type: list[str]
    if not reconstruct(opts):
        return out
    if FLIP_VOL.get(text(opts, "flip_vol"), "1") == "2":
        out.append("-FlipVol 2: the tomograms are flipped in z relative to RELION's reconstructions of the "
                   "aligned tilt series; do not pick particles in them for RELION (use -FlipVol 1)")
    if text(opts, "alignment") != ALIGN_INPUT and TILTCOR.get(text(opts, "tilt_cor"), "0") == "1":
        out.append("-TiltCor 1: the tomograms are levelled, which the alignment written for RELION does not "
                   "include, so z is off in RELION (more so away from the tilt axis); do not pick particles "
                   "in them for RELION (use -TiltCor 0)")
    return out


def run_align(sup, job_dir, threads, opts):
    star, columns, rows = tilt_series_rows(opts)
    for d in (INPUTS_DIR, OUT_DIR, TS_DIR, LOG_DIR):
        p = os.path.join(job_dir, d)
        if not os.path.isdir(p):
            os.makedirs(p)
    check_executable(opts)
    for w in picking_warnings(opts):
        say("WARNING: " + w)
    use_input = text(opts, "alignment") == ALIGN_INPUT
    recon = reconstruct(opts)
    if use_input and not recon:
        raise Usage("'Use the alignment of the input' only reconstructs: set 'Reconstruct tomograms?' to Yes, or "
                    "align with AreTomo3")
    rotated = [r[TOMO_NAME] for r in rows if rotate_axis(opts, r[TOMO_NAME])]
    if rotated and not recon:
        raise Usage("rotating the tilt axis (-Cmd 4) reconstructs the tomograms: set 'Reconstruct tomograms?' to "
                    "Yes (tilt series to rotate: %s)" % " ".join(rotated))
    if rotated:
        say("tilt axis rotated by 180° (-Cmd 4, AreTomo3 2.0.10 or later): %s" % " ".join(rotated))
        if yes(opts, "flip_hand") and HAND not in columns:
            say("WARNING: no %s in %s: there is no defocus handedness to flip" % (HAND, star))
    # the -AlignZ each tilt series was aligned with; for a job of an older cryo-savanna (no such column),
    # the job's own: only those given another one since are aligned again
    before = previous_align_z(job_dir)
    series, state = {}, {}
    for r in rows:  # every tilt series' inputs first: a wrong setting shows before hours of processing
        ts = prepare(r, opts, job_dir)
        name = ts["name"]
        series[name] = ts
        p = ts["paths"]
        rotate = rotate_axis(opts, name)
        aretomo_command(opts, ts, 0)  # checks the options
        if rotate:
            aretomo_command(opts, ts, 0, "4")
        used = before.get(name) if before is not None else align_z(opts)
        # step "all": everything the job does for a tilt series; "rotate": only -Cmd 4 on its alignment
        state[name] = {"status": "pending", "log": _rel(p["log"]), "star": p["star"], "align_z": used,
                       "step": "all"}
        has_vol = os.path.isfile(p["vol"]) or not recon
        # aligned by -Cmd 1 but not rotated yet (-Cmd 4 failed or was stopped): only -Cmd 4 again
        to_rotate = not use_input and rotate and os.path.isfile(p["ref_aln"])
        if yes(opts, "skip_done") and (has_vol or to_rotate) and (use_input or os.path.isfile(p["aln"])):
            want = align_z(opts, name)
            if not use_input and used != want:
                say("%s: alignment thickness %s, aligned with %s: aligning it again"
                    % (name, want or "measured", "unknown" if used is None else used or "measured"))
                continue
            try:
                turned = axis_rotated(ts, opts)
            except (OSError, ValueError, IndexError) as e:
                say("%s: done before, but its alignment cannot be read (%s): running it again" % (name, e))
                continue
            state[name]["rotated"] = ts["rotated"] = turned
            if not has_vol:
                say("%s: aligned, but not rotated and reconstructed: rotating it (-Cmd 4) and reconstructing it, "
                    "without aligning it again" % name)
                state[name]["step"] = "rotate"
                continue
            if turned != rotate:
                say("%s: tilt axis %s, wanted %s: %s" % (
                    name, "rotated by 180°" if turned else "as aligned", "rotated" if rotate else "as aligned",
                    "reconstructing it again" if use_input else "rotating it (-Cmd 4) and reconstructing it, "
                    "without aligning it again"))
                if not use_input:
                    state[name]["step"] = "rotate"
                continue
            try:
                state[name].update({"info": collect(ts, opts), "tomo": tomogram_values(ts, opts) if recon else {},
                                    "status": "done"})
                say("%s: already done, skipped" % name)
            except Usage as e:
                say("%s: done before, but %s: running it again" % (name, e))
    write_tables(job_dir, opts, columns, rows, state)

    ids = C.gpu_ids(opts)
    per_gpu = max(1, number(opts, "per_gpu", int, what="Tilt series per GPU") or 1)
    slots = [g for g in ids for _ in range(per_gpu)]
    todo = [r[TOMO_NAME] for r in rows if state[r[TOMO_NAME]]["status"] != "done"]
    say("%d tilt series to process, GPU(s) %s, %d at a time" % (len(todo), " ".join(map(str, ids)), len(slots)))

    def task(name):
        def factory(gpu):
            def gen():
                ts, s = series[name], state[name]
                p, rotate, step = ts["paths"], rotate_axis(opts, name), s["step"]
                s["status"], s["rotated"], t0 = "running", None, time.time()
                if step == "all":
                    s["align_z"] = None
                write_tables(job_dir, opts, columns, rows, state)
                write_inputs(ts, opts)
                for note in ts["notes"]:
                    say("%s: %s" % (name, note))
                rc = yield [sys.executable, os.path.abspath(__file__), STACK, p["spec"]], s["log"]
                if rc != 0:
                    C._show_tail(s["log"])
                    raise Usage("%s: making the tilt-series stack failed (log: %s)" % (name, s["log"]))

                def aretomo(what, cmd_step=None):
                    say("%s: AreTomo3 on GPU %s%s" % (name, gpu, what))
                    rc = yield aretomo_command(opts, ts, gpu, cmd_step), s["log"]
                    if rc != 0:
                        C._show_tail(s["log"])
                        raise Usage("%s: AreTomo3 exited with %s (log: %s)" % (name, rc, s["log"]))

                # an earlier tomogram goes first: one left beside a new alignment (AreTomo3 stopped in between)
                # would count as done
                _remove(p["vol"], p["vol_even"], p["vol_odd"])
                if use_input:
                    _remove(p["aln"])  # a rotated alignment of an earlier run
                    yield from aretomo(", rotating the tilt axis (-Cmd 4)" if rotate else "",
                                       "4" if rotate else "2")
                else:
                    if step == "all":
                        _remove(p["in_aln"], p["in_ctf"], p["ref_aln"], p["ref_ctf"])
                        yield from aretomo(", aligning (-Cmd 1)" if rotate else "", "1")
                        s["align_z"] = align_z(opts, name)
                    if step == "all" or not os.path.isfile(p["ref_aln"]):
                        # AreTomo3's own alignment and CTF, for -Cmd 4 and to tell a rotated alignment (a tilt
                        # series done before this cryo-savanna kept them is not rotated)
                        _copy(p["aln"], p["ref_aln"])
                        _copy(p["ctf"], p["ref_ctf"])
                    if step == "rotate" or rotate:
                        # -Cmd 4 reads the .aln and _CTF.txt beside the stack: AreTomo3's own to rotate the axis,
                        # the rotated ones to turn it back
                        src = ("ref_aln", "ref_ctf") if rotate else ("aln", "ctf")
                        _copy(p[src[0]], p["in_aln"], "AreTomo3's alignment, to rotate,")
                        _copy(p[src[1]], p["in_ctf"], "AreTomo3's CTF (_CTF.txt), which -Cmd 4 needs,")
                        yield from aretomo(", rotating the tilt axis (-Cmd 4)" if rotate else
                                           ", turning the tilt axis back (-Cmd 4)", "4")
                        _remove(p["in_aln"], p["in_ctf"])
                s["seconds"] = time.time() - t0
                try:
                    turned = axis_rotated(ts, opts)
                except (OSError, ValueError, IndexError) as e:
                    raise Usage("%s: AreTomo3's alignment cannot be read: %s" % (name, e))
                if turned != rotate:
                    C._show_tail(s["log"])
                    raise Usage("%s: AreTomo3 -Cmd 4 did not %s the tilt axis of %s by 180° (AreTomo3 2.0.10 or "
                                "later is needed; log: %s)" % (name, "rotate" if rotate else "turn back",
                                                               p["aln"], s["log"]))
                s["rotated"] = ts["rotated"] = turned
                try:
                    s["info"] = collect(ts, opts)
                    s["tomo"] = tomogram_values(ts, opts) if recon else {}
                except Usage:
                    C._show_tail(s["log"])
                    raise
                if not yes(opts, "keep_stacks"):
                    remove_stacks(ts)
                return True
            return gen()
        return name, factory

    def changed(name, result):
        s = state[name]
        s["status"] = "done" if result else "failed"
        say("%s: %s in %.1f min" % (name, s["status"], s.get("seconds", 0) / 60))
        write_tables(job_dir, opts, columns, rows, state)

    try:
        C.run_parallel(sup, [task(n) for n in todo], slots, changed)
    except Aborted:
        for s in state.values():
            if s["status"] == "running":
                s["status"] = "aborted"
        write_tables(job_dir, opts, columns, rows, state)
        raise
    failed = [n for n, s in state.items() if s["status"] != "done"]
    if failed:
        raise Usage("%d tilt series failed: %s. Continue the job to run only those again."
                    % (len(failed), " ".join(failed)))
    nodes = [(os.path.join(job_dir, SUMMARY), NODE_SUMMARY)]
    if recon:
        nodes.insert(0, (os.path.join(job_dir, TOMOGRAMS), NODE_TOMOGRAMS))
    if writes_aligned(job_dir, opts, rows):
        nodes.insert(0, (os.path.join(job_dir, ALIGNED), NODE_ALIGNED))
    return nodes


def run(argv):
    mode, job_dir, threads, opts = C.parse(argv, MODES)
    C.WHO = WHO  # the helpers' messages too (running: ..., module load ...)
    for f in (C.SUCCESS, C.FAILURE, C.ABORTED):
        if os.path.exists(os.path.join(job_dir, f)):
            os.remove(os.path.join(job_dir, f))
    sup = C.Supervisor(job_dir, hint=" (is the AreTomo3 executable right?)")
    say("cryo-savanna AreTomo3 %s, job %s" % (mode, job_dir))
    try:
        C.load_modules(opts)
        nodes = run_align(sup, job_dir, threads, opts)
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
    argv = sys.argv[1:]
    if argv[:1] == [STACK]:
        try:
            sys.exit(run_stack(argv[1]))
        except (Usage, OSError, ValueError, KeyError, IndexError) as e:
            print("ERROR: %s" % e, file=sys.stderr, flush=True)
            sys.exit(1)
    C.main(run)


if __name__ == "__main__":
    main()
