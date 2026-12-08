#!/usr/bin/env python3
# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
#
# Part of cryo-savanna; a copy of it goes into every project that runs its defocus handedness jobs, and
# travels with it (with runner_common.py, whose helpers it uses).
#
# This program is free software; you can redistribute it and/or modify it under the terms of the GNU
# General Public License as published by the Free Software Foundation; either version 2 of the License,
# or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
# the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public
# License for more details. You should have received a copy of the GNU General Public License along with
# this program; if not, see <https://www.gnu.org/licenses/old-licenses/gpl-2.0.html>.
"""The defocus handedness (rlnTomoHand) of aligned RELION 5 tilt series, from CTFFIND fits of image patches.

cryo-savanna's "Additional external jobs" menu makes External jobs whose executable is

    python3 .cryo-savanna/hand_runner.py hand

(a copy of this file in the project, beside a copy of runner_common.py). RELION runs it as
``... --o <job dir> [--in_* F]... --j <threads> --<option> <value> ...``. Standard library only (Python
3.6+: RELION may start it on a compute node with the system python3); the CTF fits are CTFFIND's.

What is measured. RELION 5 gives a particle at 3D position p, in tilt f, the defocus of the tilt plus
``rlnTomoHand · pixel size · rlnTomoDefocusSlope · depth``, with depth the z of R_f·(p − centre), R_f the
rotation of the tilt's projection (Rz(rlnTomoZRot)·Ry(rlnTomoYTilt)·Rx(rlnTomoXTilt), right-handed, degrees:
RELION's Tomogram::setProjectionMatrix, getDepthOffset and getCtf). This is the *defocus* handedness: the
sign that links depth in the alignment's geometry to defocus. It is measured given the alignment; it is
not whether the tilt axis is 180° off (which mirrors the tomogram: AreTomo3's -Cmd 4).

How. Each tilted image is cut into a grid of patches (patch_layout: the shorter side into patch_grid, the
longer side into as many of that size as fit); CTFFIND (driven with the answers RELION's CtfFind gives it)
fits the defocus of each. The specimen is a plane through the tomogram's centre, so the depth of
a patch's centre follows from the alignment alone: with q the patch centre minus the projection of the
centre (image centre + shift) and n = R_f·m (m the plane's normal, (0, 0, 1) for a flat specimen),
depth = −(n_x·q_x + n_y·q_y) / n_z (tilt-series pixels). Per tilt series, the patch defocus is fitted as
an offset per tilt plus g · depth (least squares within each tilt, outliers dropped); with "Fit the specimen
slant" the plane's normal is fitted too (a lamella not levelled in the tomogram). g / (pixel size ·
rlnTomoDefocusSlope) is rlnTomoHand: about +1 or −1. The sign is taken when it is clear (|t| of g at least
MIN_T, |g / pixel size| between RATIO_LO and RATIO_HI, enough patches and tilts); otherwise the tilt series
is "unclear". Only n_fit tilt series are measured (DEFAULT_N_FIT, spread over the set; 0: all), and every
tilt series of the output gets the hand most of them have with a clear estimate: one microscope and one
alignment program give one hand, so there is no hand per tilt series. Without a majority (MIN_SAME of one
sign at least, and more than of the other: not when none are clear, one is, or a tie) the output keeps the
input's hands, and the job says to measure more tilt series when there are more to measure; a
larger n_fit takes the tilt series of a smaller one and more, so a continue fits only the new ones.

Outputs:
- defocus_handedness.star: data_general, whether the job is done and the common hand; data_global,
  a row per measured tilt series (the estimate, the fitted slope as a multiple of the expected one, its t,
  patches and tilts used, how many tilts agree on the sign, patches fitted so far, the specimen slant);
  data_<rlnTomoName>, a row per patch (tilt, centre, depth, defocus, its change from the tilt's offset, fit
  resolution, used or not). Rewritten while CTFFIND runs (every LIVE_EVERY seconds at most), for the
  results view (viewers/hand_view.py).
- <name of the input>.star: the input tilt-series set with rlnTomoHand set (the majority's for all;
  without a majority, the input's), the job's output node. Its rlnTomoTiltSeriesStarFile stay the input's
  (RELION 5 keeps rlnTomoHand only in the set's table). The other tilt-series sets of the input's job
  directory with the same tilt series (an AreTomo3 job's tomograms.star beside its aligned_tilt_series.star)
  are written the same way, under their own names, as output nodes too. The input's files are not changed.
- patches/<rlnTomoName>/: CTFFIND's results per patch (<name>_<tilt>_<patch>.txt); the patches themselves
  and CTFFIND's diagnostic images are deleted. A continue fits only the patches without a result, unless
  the patch or CTFFIND settings changed (fit_settings.json), then all of that tilt series again.
"""

import json
import math
import os
import shutil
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

HAND = "hand"
MODES = (HAND,)

SUMMARY = "defocus_handedness.star"
PATCH_DIR = "patches"
SETTINGS = "fit_settings.json"
NODE_SUMMARY = "ProcessData.star.cryosavanna.defocus_handedness"
NODE_TILT_SERIES = "TomogramGroupMetadata.star.relion.tomo.handedness"

TOMO_NAME, TS_STAR, HAND_COL = "rlnTomoName", "rlnTomoTiltSeriesStarFile", "rlnTomoHand"
SLOPE_COL = "rlnTomoDefocusSlope"
ALIGN_NEEDED = ("rlnTomoYTilt", "rlnTomoZRot", "rlnTomoXShiftAngst", "rlnTomoYShiftAngst")

# columns cryo-savanna adds (RELION keeps labels it does not know)
P = "savannaHand"
COL_ESTIMATE, COL_STATUS, COL_RATIO, COL_T = P + "Estimate", P + "Status", P + "SlopeRatio", P + "T"
COL_PATCHES, COL_TILTS, COL_AGREE = P + "Patches", P + "Tilts", P + "TiltsAgreeing"
COL_SLANT_X, COL_SLANT_Y, COL_INPUT, COL_NOTE = P + "SlantX", P + "SlantY", P + "InputHand", P + "Note"
COL_TILT, COL_PX, COL_PY, COL_DEPTH = P + "Tilt", P + "PatchX", P + "PatchY", P + "DepthAngst"
COL_DEFOCUS, COL_RES, COL_USED, COL_RESID = P + "Defocus", P + "FitResolution", P + "Used", P + "ResidualAngst"
COL_WRITTEN = P + "Written"  # the rlnTomoHand the output tilt-series set got
COL_FITTED, COL_TOTAL = P + "PatchesFitted", P + "PatchesTotal"  # with a CTFFIND result, of all
COL_CHANGE = P + "DefocusChangeAngst"  # a patch's defocus minus its tilt's fitted offset
COL_FINAL, COL_COMMON = P + "Final", P + "CommonHand"  # data_general


SAME, DIFFERS, SET, UNCLEAR, FAILED = "same as input", "differs from input", "set", "unclear", "failed"
WAITING, FITTING = "waiting", "fitting"  # while the job runs: no patch fitted yet; none fitted well yet

MIN_T = 5.0  # |g| / its standard error
RATIO_LO, RATIO_HI = 0.5, 2.0  # |g| / (pixel size · defocus slope): RELION's model says 1
MIN_PATCHES, MIN_TILTS = 12, 4
OUTLIER_SIGMAS = 4.0
DEFAULT_GRID = 4  # patches across the shorter side of an image
MIN_PATCH = 128  # px
MIN_SAME = 2  # tilt series with a clear estimate of one sign that make a majority
SLANT_F = 10.0  # the slant is kept only when it lowers the residual this clearly (F of its 2 parameters)
DEFAULT_HAND = "-1"  # what a tilt series gets when it has none and its estimate is unclear (RELION's import)
DEFAULT_N_FIT = 5  # tilt series measured for one hand for all
LIVE_EVERY = 10.0  # seconds between updates of defocus_handedness.star while CTFFIND runs

# CTFFIND on the patches of one tilt, one after another: sh -c RUN_PATCHES <ctffind> <list of patches> (each
# patch's answers in <patch>.in, its output in <patch>.log)
RUN_PATCHES = 'exe="$0"; while IFS= read -r b; do LC_ALL=C "$exe" < "$b.in" > "$b.log" 2>&1; done < "$1"'

MRC_MODES = {0: "b", 1: "h", 2: "f", 6: "H", 12: "e"}
_ITEM = {"b": 1, "h": 2, "f": 4, "H": 2, "e": 2}


WHO = "defocus handedness"  # say(): " ++++ defocus handedness: ..."
say = C.say


# ---------------------------------------------------------------------------- RELION's geometry

def rotation(xtilt, ytilt, zrot):
    """R = Rz(zrot)·Ry(ytilt)·Rx(xtilt) (degrees, right-handed, column vectors), as RELION's
    Tomogram::setProjectionMatrix builds it with t3Matrix::rotation(axis, angle)."""
    def rx(a):
        c, s = math.cos(a), math.sin(a)
        return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]

    def ry(a):
        c, s = math.cos(a), math.sin(a)
        return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]

    def rz(a):
        c, s = math.cos(a), math.sin(a)
        return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]

    def mul(a, b):
        return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    d = math.pi / 180.0
    return mul(rz(zrot * d), mul(ry(ytilt * d), rx(xtilt * d)))


def projected_centre(nx, ny, xshift_angst, yshift_angst, angpix):
    """Where the tomogram's centre lands in a tilt image (pixels): RELION's image centre (int(n/2)) plus
    the shift."""
    return nx // 2 + xshift_angst / angpix, ny // 2 + yshift_angst / angpix


def depth(R, qx, qy, a=0.0, b=0.0):
    """The depth (z of R·(p − centre), tilt-series pixels) of the specimen point seen at q = (qx, qy) from
    the projected centre, for the specimen plane through the centre with normal (a, b, 1) in the tomogram.
    None when the plane is seen edge-on."""
    n0 = a * R[0][0] + b * R[0][1] + R[0][2]
    n1 = a * R[1][0] + b * R[1][1] + R[1][2]
    n2 = a * R[2][0] + b * R[2][1] + R[2][2]
    if abs(n2) < 1e-6:
        return None
    return -(n0 * qx + n1 * qy) / n2


# ---------------------------------------------------------------------------- tilt series from RELION

def spread_order(m):
    """The indices 0 .. m-1 in the order tilt series are taken: the first, the last, then the middle of each
    gap, the widest first. Any first n of them are spread over the set, and those of a smaller n are among
    them (a continue with more tilt series to fit keeps the ones it fitted)."""
    if m <= 0:
        return []
    order = [0] + ([m - 1] if m > 1 else [])
    gaps = [(0, m - 1)]
    while gaps:
        gaps.sort(key=lambda g: (-(g[1] - g[0]), g[0]))
        a, b = gaps.pop(0)
        if b - a < 2:
            continue
        mid = (a + b) // 2
        order.append(mid)
        gaps += [(a, mid), (mid, b)]
    return order


def spread(rows, n):
    """``n`` of ``rows`` spread over them (the first ``n`` of spread_order), in their order; all of them when n
    is 0 or at least their number."""
    if n <= 0 or n >= len(rows):
        return list(rows)
    return [rows[i] for i in sorted(spread_order(len(rows))[:n])]


def n_fit(opts):
    """How many tilt series to measure (0: all of them)."""
    n = number(opts, "n_fit", kind=int, what="Tilt series to fit")
    n = DEFAULT_N_FIT if n is None else n
    if n < 0:
        raise Usage("Tilt series to fit: %d is negative (0: all of them)" % n)
    return n


def tilt_series_rows(opts):
    """(STAR file, its columns, all its rows, the rows to measure, the rows they are taken from): those named
    in tomo_names (else all), and of those only n_fit, spread over the set."""
    star = text(opts, "in_tiltseries")
    if not star or not os.path.isfile(star):
        raise Usage("input tilt-series STAR file not found: %r" % star)
    b = C.loop_block(star, "global")
    for col in (TOMO_NAME, TS_STAR):
        if col not in b.columns:
            raise Usage("%s: no %s (not a RELION 5 tilt-series set)" % (star, col))
    rows = b.dicts()
    names = C.selected_names(opts)
    chosen = rows
    if names:
        missing = names - set(r[TOMO_NAME] for r in rows)
        if missing:
            raise Usage("not in %s: %s" % (star, " ".join(sorted(missing))))
        chosen = [r for r in rows if r[TOMO_NAME] in names]
    if not chosen:
        raise Usage("%s: no tilt series" % star)
    return star, b.columns, rows, spread(chosen, n_fit(opts)), chosen


def _image(path):
    return path[:-4] if path.endswith(":mrc") else path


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


def prepare(row, opts, job_dir):
    """A tilt series to measure: its tilts (the ones beyond the minimum tilt), geometry, optics, patches."""
    name = row[TOMO_NAME]
    star = row[TS_STAR]
    if not os.path.isfile(star):
        raise Usage("%s: tilt-series STAR file not found: %s" % (name, star))
    b = C.loop_block(star, name)
    missing = [c for c in ("rlnMicrographName",) + ALIGN_NEEDED if c not in b.columns]
    if missing:
        raise Usage("%s: no %s in %s: the tilt series is not aligned (use the aligned_tilt_series.star or "
                    "tomograms.star of an alignment job: the defocus handedness belongs to an alignment)"
                    % (name, " ".join(missing), star))
    tilts = b.dicts()
    if not tilts:
        raise Usage("%s: no tilts in %s" % (name, star))
    first = _image(tilts[0]["rlnMicrographName"])
    if not os.path.isfile(first):
        raise Usage("%s: image not found: %s" % (name, first))
    info = mrc_info(first)
    angpix = _f(row, "rlnTomoTiltSeriesPixelSize") or info["angpix"]
    if not angpix or angpix <= 0:
        raise Usage("%s: no pixel size (rlnTomoTiltSeriesPixelSize, MRC header)" % name)
    kv, cs, q0 = optics(row, tilts)
    min_tilt = number(opts, "min_tilt", what="Minimum tilt") or 0.0
    nx, ny = info["nx"], info["ny"]
    size, counts = patch_layout(opts, nx, ny)
    if size < MIN_PATCH:
        raise Usage("%s: patches of %d px (the image is %d × %d px): at least %d are needed; use fewer patches "
                    "per row, or a patch size" % (name, size, nx, ny, MIN_PATCH))
    out = []
    for i, t in enumerate(tilts):
        nominal = _f(t, "rlnTomoNominalStageTiltAngle")
        if nominal is None:
            nominal = _f(t, "rlnTomoYTilt")
        if nominal is None or abs(nominal) < min_tilt:
            continue
        vals = [_f(t, c) for c in ALIGN_NEEDED]
        if any(v is None for v in vals):
            raise Usage("%s: tilt %d has no alignment (%s) in %s" % (name, i + 1, " ".join(ALIGN_NEEDED), star))
        ytilt, zrot, xs, ys = vals
        R = rotation(_f(t, "rlnTomoXTilt") or 0.0, ytilt, zrot)
        u0, v0 = projected_centre(nx, ny, xs, ys, angpix)
        du, dv = _f(t, "rlnDefocusU"), _f(t, "rlnDefocusV")
        defocus = (du + (dv if dv is not None else du)) / 2.0 if du else None
        patches = []
        for ky, y0 in enumerate(_starts(ny, size, counts[1])):
            for kx, x0 in enumerate(_starts(nx, size, counts[0])):
                cx, cy = x0 + (size - 1) / 2.0, y0 + (size - 1) / 2.0
                patches.append({"k": ky * counts[0] + kx, "x0": x0, "y0": y0, "x": cx, "y": cy,
                                "qx": cx - u0, "qy": cy - v0})
        out.append({"index": i, "image": _image(t["rlnMicrographName"]), "tilt": nominal, "R": R,
                    "defocus": defocus, "patches": patches})
    folder = os.path.join(job_dir, PATCH_DIR, name)
    slope = _f(row, SLOPE_COL) or 1.0
    return {"name": name, "row": row, "tilts": out, "angpix": angpix, "optics": (kv, cs, q0), "size": size,
            "counts": counts, "nx": nx, "ny": ny, "folder": folder, "slope": slope, "n_tilts": len(tilts)}


def patch_layout(opts, nx, ny):
    """(patch side in px, (patches across x, patches across y)) for an nx × ny image: the shorter side cut
    into patch_grid patches (side = shorter side // patch_grid, unless patch_size gives one, capped at the
    shorter side), the longer side into as many as fit without overlapping (at least patch_grid). The patches
    of each row are spread from one edge to the other; with the image's own size they tile it, any rest of the
    longer side left as even gaps between them."""
    grid = number(opts, "patch_grid", int, what="Patches per row") or DEFAULT_GRID
    if grid < 2:
        raise Usage("Patches per row: at least 2")
    short, long_ = min(nx, ny), max(nx, ny)
    size = number(opts, "patch_size", int, what="Patch size") or short // grid
    size = min(size, short)
    n_long = max(grid, long_ // size) if size else grid
    return size, ((n_long, grid) if nx >= ny else (grid, n_long))


def _starts(n, size, count):
    """The first pixels of ``count`` patches of ``size`` spread from 0 to n − size."""
    if count <= 1:
        return [max(0, (n - size) // 2)]
    return [int(round(k * (n - size) / float(count - 1))) for k in range(count)]


# ---------------------------------------------------------------------------- patches and CTFFIND

def patch_base(ts, tilt, patch):
    return os.path.join(ts["folder"], "%s_%03d_%02d" % (ts["name"], tilt["index"] + 1, patch["k"]))


def write_patch(image, out, x0, y0, size):
    """The size × size patch at (x0, y0) of a 2D MRC image as an MRC file of its own (float16 as float32);
    nxstart/nystart say where it came from."""
    info = mrc_info(image)
    if info["mode"] not in MRC_MODES:
        raise Usage("%s: MRC mode %d cannot be read" % (image, info["mode"]))
    code = MRC_MODES[info["mode"]]
    item = _ITEM[code]
    nx = info["nx"]
    rows = []
    with open(image, "rb") as fh:
        for y in range(y0, y0 + size):
            fh.seek(info["offset"] + (y * nx + x0) * item)
            data = fh.read(size * item)
            if len(data) != size * item:
                raise Usage("%s: shorter than its header says" % image)
            rows.append(data)
    data = b"".join(rows)
    mode = info["mode"]
    if code == "e":  # float16: not every CTFFIND reads it
        vals = struct.unpack("<%de" % (len(data) // 2), data)
        data = struct.pack("<%df" % len(vals), *vals)
        mode = 2
    h = bytearray(1024)
    struct.pack_into("<10i", h, 0, size, size, 1, mode, x0, y0, 0, size, size, 1)
    a = info["angpix"] or 1.0
    struct.pack_into("<3f", h, 40, size * a, size * a, a)
    struct.pack_into("<3f", h, 52, 90.0, 90.0, 90.0)
    struct.pack_into("<3i", h, 64, 1, 2, 3)
    struct.pack_into("<i", h, 108, 20140)  # NVERSION (word 28; word 27, at 104, is EXTTYP)
    h[208:212] = b"MAP "
    h[212:216] = b"\x44\x44\x00\x00"
    tmp = "%s.%d.tmp" % (out, os.getpid())
    with open(tmp, "wb") as fh:
        fh.write(bytes(h))
        fh.write(data)
    os.replace(tmp, out)


def fit_settings(opts, ts):
    """What a patch's fit depends on besides its tilt: a continue fits again when it changed."""
    kv, cs, q0 = ts["optics"]
    return {"patch_size": ts["size"], "grid": list(ts["counts"]), "angpix": ts["angpix"],
            "kv": kv, "cs": cs, "q0": q0, "box": box(opts, ts), "res": resolution_range(opts),
            "window": number(opts, "df_window") or 10000.0, "range": defocus_range(opts),
            "step": number(opts, "df_step") or 100.0, "dast": number(opts, "d_ast") or 500.0,
            "slow": yes(opts, "slow_search")}


def box(opts, ts=None):
    """CTFFIND's box: the form's, at most the patch side (an even number of pixels)."""
    b = number(opts, "box", int, what="Amplitude spectrum size") or 512
    if ts is not None:
        b = min(b, ts["size"])
    return b - b % 2


def resolution_range(opts):
    lo = number(opts, "res_min", what="Lowest resolution") or 30.0
    hi = number(opts, "res_max", what="Highest resolution") or 8.0
    if hi >= lo:
        raise Usage("the highest resolution fitted (%s Å) must be finer than the lowest (%s Å)" % (hi, lo))
    return lo, hi


def defocus_range(opts):
    w = [float(x) for x in words(opts, "df_range")] if text(opts, "df_range") else [5000.0, 50000.0]
    if len(w) != 2 or not 0 <= w[0] < w[1]:
        raise Usage("'Defocus range without a CTF' needs two numbers, the smaller first (Å)")
    return w


def search_range(opts, tilt):
    """(min, max) defocus (Å) CTFFIND searches for the patches of a tilt: around the tilt's own defocus
    when the input has it (CtfFind's), else the form's range."""
    if tilt["defocus"]:
        w = number(opts, "df_window") or 10000.0
        return max(0.0, tilt["defocus"] - w), tilt["defocus"] + w
    return tuple(defocus_range(opts))


def ctffind_answers(opts, ts, tilt, patch_file, diag):
    """What CTFFIND reads from its input, as RELION's CtfFind sends it (CTFFIND 4.1 and 5): unknown
    astigmatism with a restraint, no phase shift, no tilt, no thickness, no expert options (the extra "no"s
    are not read by the versions that do not ask)."""
    kv, cs, q0 = ts["optics"]
    lo, hi = resolution_range(opts)
    dmin, dmax = search_range(opts, tilt)
    lines = [patch_file, diag, num(round(ts["angpix"], 5)), num(kv), num(cs), num(q0), str(box(opts, ts)), num(lo),
             num(hi), num(round(dmin, 1)), num(round(dmax, 1)), num(number(opts, "df_step") or 100.0), "no",
             "yes" if yes(opts, "slow_search") else "no", "yes", num(number(opts, "d_ast") or 500.0), "no", "no",
             "no", "no"]
    return "\n".join(lines) + "\n"


def read_fit(path):
    """(defocus 1, defocus 2, cross-correlation, resolution Å) of CTFFIND's results file, else None."""
    try:
        with open(path, "r", errors="replace") as fh:
            for line in fh:
                w = line.split()
                if not w or w[0].startswith("#"):
                    continue
                if len(w) < 7:
                    return None
                vals = [float(x) for x in w[:7]]
                return vals[1], vals[2], vals[5], vals[6]
    except (OSError, ValueError):
        return None
    return None


def ctffind_exe(opts):
    return (words(opts, "ctffind_exe") or [os.environ.get("RELION_CTFFIND_EXECUTABLE", "ctffind")])[0]


def check_executable(opts):
    exe = ctffind_exe(opts)
    ok = (os.path.isfile(exe) and os.access(exe, os.X_OK)) if os.sep in exe else shutil.which(exe) is not None
    if not ok:
        raise Usage("CTFFIND not found: %r (set 'CTFFIND executable' on the Compute tab, or load its module in "
                    "'Modules')" % exe)


def _remove(*paths):
    for p in paths:
        if os.path.exists(p):
            os.remove(p)


# ---------------------------------------------------------------------------- the fit

def _pooled(points, depths):
    """Least squares of defocus = offset per tilt + g·depth: (g, sse, sxx, n)."""
    groups = {}  # type: dict
    for p, d in zip(points, depths):
        groups.setdefault(p["tilt"], []).append((d, p["defocus"]))
    sxy = sxx = syy = 0.0
    n = 0
    for vals in groups.values():
        md = sum(v[0] for v in vals) / len(vals)
        my = sum(v[1] for v in vals) / len(vals)
        for d, y in vals:
            sxy += (d - md) * (y - my)
            sxx += (d - md) ** 2
            syy += (y - my) ** 2
        n += len(vals)
    if sxx <= 0:
        return 0.0, float("inf"), 0.0, n
    g = sxy / sxx
    return g, max(0.0, syy - g * sxy), sxx, n


def _depths(points, a, b):
    out = []
    for p in points:
        d = depth(p["R"], p["qx"], p["qy"], a, b)
        if d is None:
            return None
        out.append(d)
    return out


def _best_plane(points, slant):
    """(a, b) of the specimen plane with the smallest residual: (0, 0) without slant, else a grid search
    (a coarse grid over ±31°, then a fine one around the best). The slant is kept only when it lowers the
    residual clearly (F of its two parameters at least SLANT_F): without a signal (the defocus not following
    depth) any slant fits the noise about as well, and the search would wander to the edge of its grid."""
    if not slant:
        return 0.0, 0.0
    flat = _depths(points, 0.0, 0.0)
    sse0 = _pooled(points, flat)[1] if flat is not None else float("inf")
    best = (sse0, 0.0, 0.0)
    for step, half, centre in ((0.05, 12, (0.0, 0.0)), (0.005, 10, None)):
        c = centre if centre is not None else (best[1], best[2])
        for i in range(-half, half + 1):
            for j in range(-half, half + 1):
                a, b = c[0] + i * step, c[1] + j * step
                ds = _depths(points, a, b)
                if ds is None:
                    continue
                sse = _pooled(points, ds)[1]
                if sse < best[0]:
                    best = (sse, a, b)
    dof = len(points) - len(set(p["tilt"] for p in points)) - 3
    if sse0 == float("inf") or dof <= 0:
        return best[1], best[2]
    if best[0] <= 0:
        return (best[1], best[2]) if sse0 > 0 else (0.0, 0.0)
    f = (sse0 - best[0]) / 2.0 / (best[0] / dof)
    return (best[1], best[2]) if f >= SLANT_F else (0.0, 0.0)


def fit_hand(points, angpix, defocus_slope, slant):
    """The handedness of a tilt series from its patches (dicts with tilt, R, qx, qy, defocus): fits the
    plane (with slant) and g, drops outliers (residual beyond OUTLIER_SIGMAS robust sigmas) and fits again.
    Returns a dict: estimate (+1, -1 or 0: unclear), ratio, t, used patches, tilts, tilts agreeing, slant
    angles (°), a note, and per patch its depth (Å), residual and whether it was used."""
    used = list(points)
    a = b = 0.0
    g = sse = sxx = 0.0
    n = 0
    for _ in range(4):
        if len(used) < 3:
            break
        a, b = _best_plane(used, slant)
        ds = _depths(used, a, b) or [0.0] * len(used)
        g, sse, sxx, n = _pooled(used, ds)
        resid = _residuals(used, ds, g)
        absr = sorted(abs(r) for r in resid)
        sigma = 1.4826 * absr[len(absr) // 2] if absr else 0.0
        if sigma <= 0:
            break
        keep = [p for p, r in zip(used, resid) if abs(r) <= OUTLIER_SIGMAS * sigma]
        if len(keep) == len(used):
            break
        used = keep
    tilts = sorted(set(p["tilt"] for p in used))
    dof = n - len(tilts) - 1 - (2 if slant else 0)
    se = math.sqrt(sse / dof / sxx) if dof > 0 and sxx > 0 else float("inf")
    if se == float("inf"):
        t = 0.0
    elif se == 0:
        t = float("inf") if g else 0.0
    else:
        t = g / se
    ratio = g / (angpix * defocus_slope) if angpix and defocus_slope else 0.0
    # per tilt: the sign of its own slope
    agree = 0
    for tl in tilts:
        sub = [p for p in used if p["tilt"] == tl]
        ds = _depths(sub, a, b) or []
        gi = _pooled(sub, ds)[0] if len(sub) > 1 else 0.0
        if gi * g > 0:
            agree += 1
    estimate, note = 0, ""
    if len(used) < MIN_PATCHES or len(tilts) < MIN_TILTS:
        note = "too few patches fitted (%d patches in %d tilts)" % (len(used), len(tilts))
    elif abs(t) < MIN_T:
        note = "the defocus does not follow depth clearly (|t| %.1f < %g)" % (abs(t), MIN_T)
    elif not RATIO_LO <= abs(ratio) <= RATIO_HI:
        note = "the defocus changes %.2f times as fast with depth as RELION's model says" % abs(ratio)
    else:
        estimate = 1 if g > 0 else -1
    all_ds = _depths(points, a, b) or [0.0] * len(points)
    used_ids = set(id(p) for p in used)
    resid_all = _residuals(points, all_ds, g)
    return {"estimate": estimate, "ratio": ratio, "t": t, "patches": len(used), "tilts": len(tilts),
            "agree": agree, "slant_x": math.degrees(math.atan(-a)), "slant_y": math.degrees(math.atan(-b)),
            "note": note, "depth": [d * angpix for d in all_ds], "resid": resid_all,
            "change": [r + g * d for r, d in zip(resid_all, all_ds)],
            "used": [id(p) in used_ids for p in points]}


def _residuals(points, ds, g):
    groups = {}  # type: dict
    for p, d in zip(points, ds):
        groups.setdefault(p["tilt"], []).append(p["defocus"] - g * d)
    means = dict((k, sum(v) / len(v)) for k, v in groups.items())
    return [p["defocus"] - g * d - means[p["tilt"]] for p, d in zip(points, ds)]


# ---------------------------------------------------------------------------- the job's tables

def _fmt_hand(v):
    return "%d" % v


def hands_to_write(rows, common):
    """{rlnTomoName: the rlnTomoHand of the output}: ``common`` for all when given (the majority's), else the
    hand each had in the input (DEFAULT_HAND when none)."""
    return dict((r[TOMO_NAME], _fmt_hand(common) if common else r.get(HAND_COL) or DEFAULT_HAND) for r in rows)


def majority(results):
    """(the hand most tilt series with a clear estimate have, or 0 for none: a tie, or fewer than MIN_SAME of
    that sign; +1 count, -1 count)."""
    plus = sum(1 for r in results.values() if r.get("estimate") == 1)
    minus = sum(1 for r in results.values() if r.get("estimate") == -1)
    if max(plus, minus) < MIN_SAME:
        return 0, plus, minus
    return (1 if plus > minus else -1 if minus > plus else 0), plus, minus


def no_majority(plus, minus):
    """Why majority() found none."""
    if plus == minus and plus:
        return "a tie, %d +1 and %d -1" % (plus, minus)
    if not plus and not minus:
        return "no clear estimate"
    return "%d +1 and %d -1: at least %d of one sign are needed" % (plus, minus, MIN_SAME)


SUMMARY_COLUMNS = [TOMO_NAME, COL_STATUS, COL_ESTIMATE, COL_WRITTEN, COL_INPUT, COL_RATIO, COL_T, COL_PATCHES,
                   COL_TILTS, COL_AGREE, COL_FITTED, COL_TOTAL, SLOPE_COL, COL_SLANT_X, COL_SLANT_Y, COL_NOTE]
PATCH_COLUMNS = [COL_TILT, "rlnTomoNominalStageTiltAngle", COL_PX, COL_PY, COL_DEPTH, COL_DEFOCUS, COL_CHANGE,
                 COL_RES, COL_RESID, COL_USED]


def write_summary(job_dir, rows, results, patch_rows, written, final, common):
    """defocus_handedness.star: data_general (whether the job is done, the common hand), a row per
    measured tilt series (data_global), and its patches (data_<rlnTomoName>). Rewritten while the job runs."""
    out = []
    blocks = []
    for r in rows:
        name = r[TOMO_NAME]
        res = results.get(name)
        if res is None:
            continue
        out.append([name, res["status"], _fmt_hand(res.get("estimate", 0)), written[name], r.get(HAND_COL, ""),
                    "%.3f" % res.get("ratio", 0.0), "%.2f" % _finite(res.get("t", 0.0)), str(res.get("patches", 0)),
                    str(res.get("tilts", 0)), str(res.get("agree", 0)), str(res.get("fitted", 0)),
                    str(res.get("total", 0)), num(res.get("slope", 1.0)), "%.2f" % res.get("slant_x", 0.0),
                    "%.2f" % res.get("slant_y", 0.0), res.get("note", "") or "-"])
        if patch_rows.get(name):
            blocks.append((name, None, PATCH_COLUMNS, patch_rows[name]))
    general = {COL_FINAL: "1" if final else "0", COL_COMMON: _fmt_hand(common)}
    C.write_star(os.path.join(job_dir, SUMMARY), [("general", general, None, None),
                                                  ("global", None, SUMMARY_COLUMNS, out)] + blocks)


def write_set(path, blocks, written):
    """A tilt-series set (``blocks`` of a STAR file read) to ``path``, with rlnTomoHand of its data_global rows
    as ``written`` says (a tilt series not in it keeps its own, or DEFAULT_HAND). The tilt series' own STAR
    files stay the input's (RELION 5 keeps rlnTomoHand only in the set's table); the other blocks as they
    were."""
    for b in blocks:
        if b.name == "global" and b.is_loop:
            if HAND_COL not in b.columns:
                b.columns.append(HAND_COL)
                for r in b.rows:
                    r.append("")
            k_hand = b.columns.index(HAND_COL)
            for r in b.rows:
                v = dict(zip(b.columns, r))
                r[k_hand] = written.get(v[TOMO_NAME]) or v.get(HAND_COL) or DEFAULT_HAND
    C.write_star(path, [(b.name, b.pairs or None, b.columns if b.is_loop else None, b.rows) for b in blocks])
    return path


def is_tilt_series_set(path):
    """Whether ``path`` is a RELION 5 tilt-series set (data_global with rlnTomoName and
    rlnTomoTiltSeriesStarFile). Only its first 64 KiB are looked at before it is read."""
    try:
        with open(path, "r", errors="replace") as fh:
            if TS_STAR not in fh.read(65536):
                return False
        b = C.read_star(path).get("global")
    except OSError:
        return False
    return b is not None and b.is_loop and TOMO_NAME in b.columns and TS_STAR in b.columns


def related_sets(star, names):
    """The other tilt-series sets in the input's job directory with any of the tilt series ``names`` (e.g. the
    tomograms.star an AreTomo3 job writes beside its aligned_tilt_series.star): they carry the same hand. None
    when the input is not in a job directory."""
    folder = os.path.dirname(_rel(star))
    if not folder or folder in (".", os.curdir):
        return []
    out = []
    for f in sorted(os.listdir(folder)):
        path = os.path.join(folder, f)
        if not f.endswith(".star") or f in (os.path.basename(star), SUMMARY) or not os.path.isfile(path):
            continue
        if is_tilt_series_set(path) and names & set(r[TOMO_NAME] for r in C.loop_block(path, "global").dicts()):
            out.append(path)
    return out


def write_outputs(job_dir, star, written):
    """The input set and the related ones (related_sets), each with rlnTomoHand as ``written`` says, under
    their own names in the job directory: [(path, node type)], the input's first."""
    nodes = [(write_set(output_star(job_dir, star), list(C.read_star(star).values()), written), NODE_TILT_SERIES)]
    taken = set([os.path.basename(nodes[0][0]), SUMMARY])
    for path in related_sets(star, set(written)):
        base = os.path.basename(path)
        if base in taken:
            continue
        taken.add(base)
        nodes.append((write_set(os.path.join(job_dir, base), list(C.read_star(path).values()), written),
                      NODE_TILT_SERIES))
        say("also %s: %s, with the same rlnTomoHand" % (base, _rel(path)))
    return nodes


def _finite(v):
    return v if v == v and abs(v) != float("inf") else 999.0


def output_star(job_dir, star):
    base = os.path.basename(star)
    if base == SUMMARY:
        base = "tilt_series.star"
    return os.path.join(job_dir, base)


# ---------------------------------------------------------------------------- the job

def run_hand(sup, job_dir, threads, opts):
    star, _, rows, chosen, candidates = tilt_series_rows(opts)
    if len(chosen) < len(rows):
        say("measuring %d of the %d tilt series: %s" % (len(chosen), len(rows),
                                                        " ".join(r[TOMO_NAME] for r in chosen)))
    check_executable(opts)
    resolution_range(opts)
    defocus_range(opts)
    series = {}
    for r in chosen:  # every tilt series' inputs first: a wrong setting shows before the fitting
        ts = prepare(r, opts, job_dir)
        if not ts["tilts"]:
            raise Usage("%s: no tilt beyond the minimum tilt (%s°)" % (ts["name"], text(opts, "min_tilt") or "0"))
        series[ts["name"]] = ts
        if not ts["tilts"][0]["defocus"]:
            say("%s: no rlnDefocusU in its tilts: CTFFIND searches %s Å" % (ts["name"], " to ".join(
                num(x) for x in defocus_range(opts))))
    skip = yes(opts, "skip_done")
    todo = []
    for name, ts in series.items():
        if not os.path.isdir(ts["folder"]):
            os.makedirs(ts["folder"])
        settings = fit_settings(opts, ts)
        spath = os.path.join(ts["folder"], SETTINGS)
        try:
            with open(spath) as fh:
                same = json.load(fh) == json.loads(json.dumps(settings))
        except (OSError, ValueError):
            same = False
        if not same:
            for f in os.listdir(ts["folder"]):
                if f.endswith(".txt"):
                    os.remove(os.path.join(ts["folder"], f))
            with open(spath, "w") as fh:
                json.dump(settings, fh, indent=1, sort_keys=True)
        n = 0
        for tilt in ts["tilts"]:
            missing = [p for p in tilt["patches"] if not (skip and read_fit(patch_base(ts, tilt, p) + ".txt"))]
            if missing:
                todo.append((ts, tilt, missing))
                n += len(missing)
        total = sum(len(t["patches"]) for t in ts["tilts"])
        say("%s: %d tilts beyond %s°, %d × %d patches of %d px each (CTFFIND box %d), %d in all; %d to fit" % (
            name, len(ts["tilts"]), text(opts, "min_tilt") or "0", ts["counts"][0], ts["counts"][1], ts["size"],
            box(opts, ts), total, n))
    exe = ctffind_exe(opts)
    failed_logs = []

    def task(ts, tilt, patches):
        def factory(_slot):
            def gen():
                bases = []
                for p in patches:  # the patches of a tilt, then CTFFIND on each in one shell
                    base = patch_base(ts, tilt, p)
                    _remove(base + ".txt", base + ".log")
                    write_patch(tilt["image"], base + ".mrc", p["x0"], p["y0"], ts["size"])
                    with open(base + ".in", "w") as fh:
                        fh.write(ctffind_answers(opts, ts, tilt, base + ".mrc", base + "_diag.mrc"))
                    bases.append(base)
                stem = os.path.join(ts["folder"], "%s_%03d" % (ts["name"], tilt["index"] + 1))
                log, listing = stem + ".log", stem + ".patches"
                with open(listing, "w") as fh:
                    fh.write("".join(b + "\n" for b in bases))
                yield ["/bin/sh", "-c", RUN_PATCHES, exe, listing], log
                bad = 0
                for base in bases:
                    fit = read_fit(base + "_diag.txt")
                    _remove(base + ".mrc", base + "_diag.mrc", base + ".in", base + "_diag_avrot.txt")
                    if fit is None:
                        _remove(base + "_diag.txt")
                        failed_logs.append(base + ".log")
                        bad += 1
                        continue
                    os.replace(base + "_diag.txt", base + ".txt")
                    _remove(base + ".log")
                _remove(listing)
                if not bad:
                    _remove(log)
                return True
            return gen()
        return "%s tilt %d" % (ts["name"], tilt["index"] + 1), factory

    results, patch_rows = {}, {}
    dirty = set(series)
    state = {"last": 0.0}

    def update(final):
        """Fit the tilt series with new patches and write defocus_handedness.star."""
        for name in [n for n in series if n in dirty]:
            results[name], patch_rows[name] = evaluate(series[name], opts)
        dirty.clear()
        if final:
            for res in results.values():
                if res["status"] in (WAITING, FITTING):
                    res["status"] = FAILED
        common = majority(results)[0]
        written = hands_to_write(rows, common)
        write_summary(job_dir, rows, results, patch_rows, written, final, common)
        state["last"] = time.time()
        return written

    def changed(key, _result):
        dirty.add(owner[key])
        if time.time() - state["last"] >= LIVE_EVERY:
            update(False)

    tasks = [task(*x) for x in todo]
    owner = dict((key, x[0]["name"]) for (key, _), x in zip(tasks, todo))
    update(False)  # the tilt series to measure (and what a continue already has) before CTFFIND starts
    t0 = time.time()
    C.run_parallel(sup, tasks, list(range(max(1, threads))), on_change=changed)
    if todo:
        say("CTFFIND done in %.1f min" % ((time.time() - t0) / 60))
    if failed_logs:
        say("WARNING: CTFFIND failed on %d patch(es); the first log:" % len(failed_logs))
        C._show_tail(failed_logs[0])
    for name in series:  # the final fit (with the patches CTFFIND failed on, now known)
        results[name], patch_rows[name] = evaluate(series[name], opts)
    dirty.clear()
    for name, res in results.items():
        report(name, res, series[name]["row"].get(HAND_COL, ""))
    counts = {}  # type: dict
    for res in results.values():
        st = FAILED if res["status"] in (WAITING, FITTING) else res["status"]
        counts[st] = counts.get(st, 0) + 1
    say("%s" % ", ".join("%d %s" % (v, k) for k, v in sorted(counts.items())))
    common, plus, minus = majority(results)
    odd = sorted(n for n, r in results.items() if r.get("estimate") and r["estimate"] != common) if common else []
    if plus and minus:
        say("WARNING: the tilt series do not all have the same hand (%d +1, %d -1): with one microscope and one "
            "alignment program they should; check the alignments of the odd ones out%s"
            % (plus, minus, ": " + " ".join(odd) if odd else ""))
    if common:
        say("rlnTomoHand %+d for all %d tilt series of the set: the hand of %d of the %d with a clear estimate"
            % (common, len(rows), max(plus, minus), plus + minus))
    else:
        why = no_majority(plus, minus)
        if len(chosen) < len(candidates):
            more = ("run the job again (continue) with more Tilt series to fit (now %d of %d; 0: all of them): "
                    "it fits only the new ones" % (len(chosen), len(candidates)))
        elif len(candidates) < len(rows):
            more = ("run it again with more tilt series in Only these tilt series (now %d of %d), or none"
                    % (len(candidates), len(rows)))
        else:
            more = "all %d tilt series were measured: check their alignments and the CTFFIND settings" % len(rows)
            if len(rows) < MIN_SAME:
                more = ("a set of %d tilt series cannot have a majority (%d of one sign are needed): its "
                        "rlnTomoHand cannot be set here" % (len(rows), MIN_SAME))
        say("WARNING: no hand most measured tilt series share (%s): rlnTomoHand left as in the input (%s when "
            "a tilt series had none); %s" % (why, DEFAULT_HAND, more))
    written = update(True)
    return write_outputs(job_dir, star, written) + [(os.path.join(job_dir, SUMMARY), NODE_SUMMARY)]


def evaluate(ts, opts):
    """(the fit of a tilt series from the patches CTFFIND has fitted so far, its patch table rows). The
    status is WAITING without any patch fitted, FITTING without one fitted well enough (FAILED once the job
    is done)."""
    accept = number(opts, "accept_res", what="Fit resolution of the patches used") or 15.0
    points = []
    total = 0
    for tilt in ts["tilts"]:
        dmin, dmax = search_range(opts, tilt)
        total += len(tilt["patches"])
        for p in tilt["patches"]:
            fit = read_fit(patch_base(ts, tilt, p) + ".txt")
            if fit is None:
                continue
            d1, d2, cc, res = fit
            d = (d1 + d2) / 2.0
            near_edge = min(d1, d2) <= dmin + 1.0 or max(d1, d2) >= dmax - 1.0
            points.append({"tilt": tilt["index"], "nominal": tilt["tilt"], "R": tilt["R"], "qx": p["qx"],
                           "qy": p["qy"], "x": p["x"], "y": p["y"], "defocus": d, "res": res,
                           "ok": res <= accept and cc > 0 and not near_edge})
    good = [p for p in points if p["ok"]]
    progress = {"fitted": len(points), "total": total, "slope": ts["slope"]}
    if not good:
        note = "no patch fitted yet" if not points else \
            "no patch fitted well enough (fit resolution %s Å or better)" % num(accept)
        res = {"status": WAITING if not points else FITTING, "note": note}
        res.update(progress)
        rows_out = [[str(p["tilt"] + 1), num(round(p["nominal"], 2)), num(round(p["x"], 1)), num(round(p["y"], 1)),
                     "0.0", "%.1f" % p["defocus"], "0.0", "%.2f" % _finite(p["res"]), "0.0", "0"] for p in points]
        return res, rows_out
    fit = fit_hand(good, ts["angpix"], ts["slope"], yes(opts, "fit_slant"))
    by_id = dict((id(p), i) for i, p in enumerate(good))
    rows_out = []
    for p in points:
        i = by_id.get(id(p))
        rows_out.append([str(p["tilt"] + 1), num(round(p["nominal"], 2)), num(round(p["x"], 1)),
                         num(round(p["y"], 1)), "%.1f" % (fit["depth"][i] if i is not None else 0.0),
                         "%.1f" % p["defocus"], "%.1f" % (fit["change"][i] if i is not None else 0.0),
                         "%.2f" % _finite(p["res"]), "%.1f" % (fit["resid"][i] if i is not None else 0.0),
                         "1" if i is not None and fit["used"][i] else "0"])
    est = fit["estimate"]
    old = ts["row"].get(HAND_COL, "")
    if not est:
        status = UNCLEAR
    elif not old:
        status = SET
    else:
        status = SAME if _f(ts["row"], HAND_COL) == est else DIFFERS
    fit["status"] = status
    fit.update(progress)
    for k in ("depth", "resid", "change", "used"):
        del fit[k]
    return fit, rows_out


def report(name, res, old):
    if res["status"] in (WAITING, FITTING, FAILED):
        note = res["note"] if res["status"] != WAITING else "no patch fitted"
        say("%s: %s" % (name, note))
        return
    est = res["estimate"]
    say("%s: rlnTomoHand %s (slope %.2f × the expected one, t %.1f, %d patches in %d tilts, %d tilts agree; "
        "specimen slant %.1f°, %.1f°)%s%s" % (
            name, "%+d" % est if est else "unclear", res["ratio"], _finite(res["t"]), res["patches"],
            res["tilts"], res["agree"], res["slant_x"], res["slant_y"],
            "; input had %s" % old if old else "", ": " + res["note"] if res["note"] else ""))


def run(argv):
    mode, job_dir, threads, opts = C.parse(argv, MODES)
    C.WHO = WHO  # the helpers' messages too (running: ..., module load ...)
    for f in (C.SUCCESS, C.FAILURE, C.ABORTED):
        if os.path.exists(os.path.join(job_dir, f)):
            os.remove(os.path.join(job_dir, f))
    sup = C.Supervisor(job_dir, hint=" (is the CTFFIND executable right?)")
    say("cryo-savanna defocus handedness, job %s" % job_dir)
    try:
        C.load_modules(opts)
        nodes = run_hand(sup, job_dir, threads, opts)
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
