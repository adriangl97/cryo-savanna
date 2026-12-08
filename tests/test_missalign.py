# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""miss-alignment jobs: the geometry between RELION 5 and Warp, the forms, the runner (with a fake miss-alignment on
the PATH), the views."""

import json
import os
import shutil
import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET

import mrcfile
import numpy as np
import pytest

from cryo_savanna import missalign_runner as M
from cryo_savanna import runner_common as C
from cryo_savanna.env.relion_env import RelionEnv
from cryo_savanna.jobdefs import external_jobs as X
from cryo_savanna.jobdefs.cli_tools import external_program
from cryo_savanna.jobdefs.missalign_jobs import (
    INFER,
    TRAIN,
    MissAlignCatalog,
    install_runner,
    last_settings,
    missalign_kind,
    missalign_kind_of,
    missalign_main_input,
    newest_inputs,
    runner_command,
)
from cryo_savanna.jobdefs.model import JobDefs
from cryo_savanna.jobdefs.pytom_jobs import decode
from cryo_savanna.project.jobstar import JobStar
from cryo_savanna.project.pipeline import Pipeline, Process
from cryo_savanna.project.star import read_star
from cryo_savanna.results import registry as R
from tests.relion_geometry import _rot

ENV = RelionEnv({})
CATALOG = MissAlignCatalog(JobDefs.load(), ENV)
NAMES = ["TS_01", "TS_02"]
TILTS = [-6.0, -3.0, 0.0, 3.0, 6.0]
PX = 1.5  # Å per pixel of the tilt images
NX, NY = 17, 12  # an odd width: RELION's image centre is int(NX / 2)


# ---------------------------------------------------------------------------- the geometry


def _t(x, y, z):
    m = np.eye(4)
    m[:3, 3] = [x, y, z]
    return m


def relion_project(row, points, size, image, px):
    """RELION 5 as its source has it (Tomogram::setProjectionMatrix, getDepthOffset): the image position (pixels)
    and depth (pixels) of points of the tomogram (pixels), size its rlnTomoSize*, image the tilt images' size."""
    v = dict((k, float(x)) for k, x in row.items())
    s0 = _t(-(int(size[0]) // 2), -(int(size[1]) // 2), -(int(size[2]) // 2))
    s1 = _t(v["rlnTomoXShiftAngst"] / px, v["rlnTomoYShiftAngst"] / px, 0)
    s2 = _t(int(image[0]) // 2, int(image[1]) // 2, 0)
    proj = s1 @ s2 @ _rot([0, 0, 1], v["rlnTomoZRot"]) @ _rot([0, 1, 0], v["rlnTomoYTilt"]) \
        @ _rot([1, 0, 0], v.get("rlnTomoXTilt", 0.0)) @ s0
    q = np.c_[points, np.ones(len(points))] @ proj.T
    centre = proj @ np.array([size[0] / 2.0, size[1] / 2.0, size[2] / 2.0, 1.0])
    return q[:, :2], q[:, 2] - centre[2]


def warp_euler(rot, tilt, psi):
    """warpylib's euler_to_matrix (C#'s Matrix3.Euler)."""
    ca, cb, cg, sa, sb, sg = np.cos(rot), np.cos(tilt), np.cos(psi), np.sin(rot), np.sin(tilt), np.sin(psi)
    cc, cs, sc, ss = cb * ca, cb * sa, sb * ca, sb * sa
    return np.array([[cg * cc - sg * sa, cg * cs + sg * ca, -cg * sb],
                     [-sg * cc - cg * sa, -sg * cs + cg * ca, sg * sb],
                     [sc, ss, cb]])


def warp_rotate_x(a):
    """warpylib's rotate_x (C#'s Matrix3.RotateX)."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


BASIS = np.array([[-1, 3, -3, 1], [3, -6, 0, 4], [-3, 3, 3, 1], [1, 0, 0, 0]]) / 6.0  # einspline's, as warpylib's


def _einspline_system(n):
    """warpylib's _build_1d_system_matrix: natural boundaries, then interpolation at the n nodes."""
    a = np.zeros((n + 2, n + 2))
    a[0, :3] = a[-1, -3:] = [1, -2, 1]
    for j in range(1, n + 1):
        a[j, j - 1:j + 2] = [1 / 6, 2 / 3, 1 / 6]
    return a


def einspline_1d(values):
    """warpylib's interpolating B-spline coefficients (natural boundaries) of nodes over [0, 1]."""
    return np.linalg.solve(_einspline_system(len(values)), np.r_[0.0, values, 0.0])


def _basis(n, u):
    """(first coefficient, the 4 B-spline weights) at positions u of a spline of n nodes over [0, 1]."""
    s = np.clip(np.asarray(u, float), 0, 1) * (n - 1)
    i = np.clip(np.floor(s).astype(int), 0, n - 2)
    t = s - i
    return i, BASIS @ np.vstack([t ** 3, t ** 2, t, np.ones_like(t)])


def einspline_eval(coefs, u):
    i, b = _basis(len(coefs) - 2, u)
    return sum(coefs[i + k] * b[k] for k in range(4))


def warp_grid(e, z):
    """Layer z (a tilt) of a Warp CubicGrid element as a function of image (u, v) in [0, 1]: warpylib's tensor
    B-spline (coefficients solved along X, then Y), in from its margins."""
    w, h = int(e.get("Width")), int(e.get("Height"))
    mx, my = float(e.get("MarginX", "0")), float(e.get("MarginY", "0"))
    vals = np.zeros((h, w))
    for node in e.findall("Node"):
        if int(node.get("Z")) == z:
            vals[int(node.get("Y")), int(node.get("X"))] = float(node.get("Value"))

    def f(u, v):
        u = np.atleast_1d(np.asarray(u, float)) * (1 - 2 * mx) + mx
        v = np.atleast_1d(np.asarray(v, float)) * (1 - 2 * my) + my
        if w == 1 and h == 1:
            return np.full(u.shape, vals[0, 0])
        if w == 1:
            return einspline_eval(einspline_1d(vals[:, 0]), v)
        if h == 1:
            return einspline_eval(einspline_1d(vals[0]), u)
        cx = np.linalg.solve(_einspline_system(w), np.c_[np.zeros(h), vals, np.zeros(h)].T).T  # (h, w + 2)
        c = np.linalg.solve(_einspline_system(h), np.r_[np.zeros((1, w + 2)), cx, np.zeros((1, w + 2))])
        ix, bx = _basis(w, u)
        iy, by = _basis(h, v)
        return sum(c[iy + b, ix + a] * by[b] * bx[a] for a in range(4) for b in range(4))
    return f


def warp_project(path, i, points_a):
    """warpylib's TiltSeries.get_positions_in_one_tilt, from the XML itself (read here, not by the runner): image
    positions (Å) and defocus (µm) of points of the volume (Å), the image warp grids included."""
    root = ET.parse(path).getroot()

    def per_tilt(tag):
        return [float(x) for x in root.find(tag).text.split()]
    angle, axis = per_tilt("Angles")[i], per_tilt("AxisAngle")[i]
    off = np.array([per_tilt("AxisOffsetX")[i], per_tilt("AxisOffsetY")[i]])
    lx, ly = float(root.get("LevelAngleX")), float(root.get("LevelAngleY"))
    vol = np.array([float(x) for x in root.get("VolumeDimensionsAngstrom").split(",")])
    img = np.array([float(x) for x in root.get("ImageDimensionsAngstrom").split(",")])
    d = [float(nd.get("Value")) for nd in root.findall("GridCTF/Node")][i]
    m = warp_euler(0.0, np.radians(angle + ly), -np.radians(axis)) @ warp_rotate_x(np.radians(lx))
    centered = points_a - vol / 2
    t = centered @ m.T
    t[:, :2] += off + img / 2
    grids = [root.find(tag) for tag in ("GridMovementX", "GridMovementY")]
    movement = [warp_grid(e, i)(t[:, 0] / img[0], t[:, 1] / img[1]) if e is not None else 0.0 for e in grids]
    t[:, 0] -= movement[0]  # both evaluated where the point is before either is taken off
    t[:, 1] -= movement[1]
    z = t[:, 2]
    if root.get("AreAnglesInverted") == "True":
        mf = warp_euler(0.0, -np.radians(angle + ly), -np.radians(axis)) @ warp_rotate_x(-np.radians(lx))
        z = (centered * [1, 1, -1]) @ mf.T[:, 2]
    return t[:, :2], d + 1e-4 * z


def mirror(points, size):
    """Warp's point (Å) of RELION's (pixels): mirrored in Z about RELION's centre of rotation (int(size / 2),
    setProjectionMatrix), Warp's at the volume's centre."""
    centre = np.array([int(v) // 2 for v in size], float)
    return (points - centre) * [1, 1, -1] * PX + np.array(size) * PX / 2


def _tilt_rows(rng, xtilt=0.0):
    return [{"rlnTomoXTilt": str(xtilt), "rlnTomoYTilt": str(t + rng.normal(0, 0.3)),
             "rlnTomoZRot": str(85 + rng.normal(0, 1)), "rlnTomoXShiftAngst": str(rng.normal(0, 40)),
             "rlnTomoYShiftAngst": str(rng.normal(0, 40)), "rlnDefocusU": str(30000 + 500 * i + 300),
             "rlnDefocusV": str(30000 + 500 * i - 300), "rlnDefocusAngle": str(20 + i),
             "rlnPhaseShift": "0"} for i, t in enumerate(np.arange(-60, 61, 15))]


def _ts(n, image=(NX, NY), px=PX, tilts=None):
    ts = {"volume": [600.0, 450.0, 120.0], "image": [image[0] * px, image[1] * px], "pixel": px,
          "dose": [3.0 * i for i in range(n)], "voltage": 300.0, "cs": 2.7, "amplitude": 0.07,
          "movies": ["m%d.mrc" % i for i in range(n)], "defocus": [(3.0 + 0.1 * i, 0.05, 30.0) for i in range(n)]}
    if tilts:
        u = [float(t["rlnDefocusU"]) for t in tilts]
        v = [float(t["rlnDefocusV"]) for t in tilts]
        ts["defocus"] = [((a + b) / 2e4, (a - b) / 1e4, float(t["rlnDefocusAngle"])) for a, b, t in zip(u, v, tilts)]
    return ts


def _xml_of(tmp_path, tilts, hand, image, size, px=PX):
    """A tilt series as the runner writes it (prepare_relion: to_warp, then write_xml), volume the tomogram's."""
    geo = M.to_warp(tilts, hand, {"nx": image[0], "ny": image[1], "pixel": px})
    ts = _ts(len(tilts), image, px, tilts)
    ts["volume"] = [v * px for v in size]
    path = str(tmp_path / "TS.xml")
    M.write_xml(path, geo, ts)
    return path


@pytest.mark.parametrize("xtilt, hand, image", [(0.0, -1.0, (320, 240)), (4.5, -1.0, (321, 239)),
                                                (-3.0, 1.0, (4096, 5760))])
def test_warp_projects_and_defocuses_as_relion(tmp_path, xtilt, hand, image):
    """Every point of RELION's tomogram is where Warp has its mirror (Z) at the same image position, with the
    same defocus (RELION's: the tilt's plus rlnTomoHand × pixel size × depth)."""
    rng = np.random.default_rng(3)
    tilts = _tilt_rows(rng, xtilt)
    size = (401, 300, 81)
    path = _xml_of(tmp_path, tilts, hand, image, size)
    points = rng.uniform(0, 1, (60, 3)) * size
    for i, t in enumerate(tilts):
        uv, depth = relion_project(t, points, size, image, PX)
        defocus = (float(t["rlnDefocusU"]) + float(t["rlnDefocusV"])) / 2 + hand * PX * depth  # Tomogram::getCtf
        uv_a, defocus_um = warp_project(path, i, mirror(points, size))
        assert np.allclose(uv * PX, uv_a, atol=1e-3)
        # RELION's depth is from w0 / 2, its projection turns about int(w0 / 2): within a pixel (1.5 Å) of depth
        assert np.allclose(defocus / 1e4, defocus_um, atol=1.1e-4 if any(v % 2 for v in size) else 1e-6)


def test_warps_own_hand_and_tilt_angles():
    """Warp's angles are RELION's tilt angles (both import AreTomo's TILT / IMOD's .tlt as they are), and
    AreAnglesInverted is rlnTomoHand +1 (Warp's RelionParticleSeriesExport.GetRelionHand)."""
    tilts = _tilt_rows(np.random.default_rng(0), 2.0)
    assert not M.to_warp(tilts, -1.0)["inverted"] and M.to_warp(tilts, 1.0)["inverted"]
    assert not M.to_warp(tilts)["inverted"]
    geo = M.to_warp(tilts)
    assert geo["angles"] == [float(t["rlnTomoYTilt"]) for t in tilts] and geo["level_x"] == pytest.approx(-2.0)


def test_xtilt_changing_over_tilts_is_refused():
    tilts = _tilt_rows(np.random.default_rng(0))
    tilts[2]["rlnTomoXTilt"] = "1.0"
    with pytest.raises(C.Usage, match="rlnTomoXTilt changes"):
        M.to_warp(tilts)


@pytest.mark.parametrize("hand, image", [(-1.0, (320, 240)), (1.0, (321, 239))])
def test_xml_round_trip(tmp_path, hand, image):
    rng = np.random.default_rng(5)
    tilts = _tilt_rows(rng, 1.5)
    path = _xml_of(tmp_path, tilts, hand, image, (400, 300, 80))
    root = ET.parse(path).getroot()
    assert root.tag == "TiltSeries" and root.get("AreAnglesInverted") == str(hand > 0)
    assert root.get("VolumeDimensionsAngstrom") == "600, 450, 120"
    assert len(root.find("MoviePath").text.split()) == len(tilts)
    # the CTF as Warp's: U = Defocus + DefocusDelta / 2 (µm), V = Defocus − DefocusDelta / 2
    d = [float(n.get("Value")) for n in root.findall("GridCTF/Node")]
    delta = [float(n.get("Value")) for n in root.findall("GridCTFDefocusDelta/Node")]
    angle = [float(n.get("Value")) for n in root.findall("GridCTFDefocusAngle/Node")]
    for t, a, b, c in zip(tilts, d, delta, angle):
        assert (a + b / 2) * 1e4 == pytest.approx(float(t["rlnDefocusU"]))
        assert (a - b / 2) * 1e4 == pytest.approx(float(t["rlnDefocusV"]))
        assert c == pytest.approx(float(t["rlnDefocusAngle"]))
    assert root.find("GridCTFPhase") is None  # no phase plate
    back = M.from_warp(M.read_xml(path), len(tilts))
    for t, b in zip(tilts, back):
        for c in M.GEOMETRY:
            assert b[c] == pytest.approx(float(t[c]), abs=1e-5), c
        assert b[M.COL_WARP_RMS] == 0


def test_phase_shift_in_pi():
    ts = _ts(3)
    ts["phase"] = [0.0, 90.0 / 180, 0.5]
    root_path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "phase_%d.xml" % os.getpid())
    try:
        M.write_xml(root_path, M.to_warp(_tilt_rows(np.random.default_rng(0))[:3]), ts)
        assert [n.get("Value") for n in ET.parse(root_path).getroot().findall("GridCTFPhase/Node")] == ["0", "0.5", "0.5"]
    finally:
        os.remove(root_path)


def _with_grid(path, tag, depth, values_of, size=(3, 3), margins=None):
    tree = ET.parse(path)
    g = ET.SubElement(tree.getroot(), tag, Width=str(size[0]), Height=str(size[1]), Depth=str(depth))
    for k, v in (margins or {}).items():
        g.set(k, str(v))
    for z in range(depth):
        for y in range(size[1]):
            for x in range(size[0]):
                ET.SubElement(g, "Node", X=str(x), Y=str(y), Z=str(z), Value=repr(float(values_of(z, x, y))))
    tree.write(path)


def _field_stats(path, tag, z, n=301):
    """Mean and RMS of a warp grid's layer over the image, from the independent einspline above."""
    u = (np.arange(n) + 0.5) / n
    uu, vv = np.meshgrid(u, u)
    f = warp_grid(ET.parse(path).getroot().find(tag), z)(uu.ravel(), vv.ravel())
    return f.mean(), f.std()


@pytest.mark.parametrize("size, margins", [((3, 3), None), ((4, 2), {"MarginX": 0.1})])
def test_image_warp_grid_goes_into_the_shifts(tmp_path, size, margins):
    """RELION gets one shift per tilt: the mean of Warp's image warp over the image (the best single shift), as
    Warp evaluates the grid (a natural cubic spline through its nodes); what is left is its RMS."""
    rng = np.random.default_rng(1)
    tilts = _tilt_rows(rng)
    n = len(tilts)
    path = _xml_of(tmp_path, tilts, -1.0, (320, 240), (400, 300, 80))
    table = rng.normal(0, 3, (n, size[1], size[0]))
    _with_grid(path, "GridMovementX", n, lambda z, x, y: z + table[z, y, x], size, margins)
    _with_grid(path, "GridMovementY", n, lambda z, x, y: -table[z, y, x] / 2, size, margins)
    geo = M.read_xml(path)
    back = M.from_warp(geo, n)
    for z, (t, b) in enumerate(zip(tilts, back)):
        mx, sx = _field_stats(path, "GridMovementX", z)
        my, sy = _field_stats(path, "GridMovementY", z)
        assert b["rlnTomoXShiftAngst"] == pytest.approx(float(t["rlnTomoXShiftAngst"]) - mx, abs=2e-3)
        assert b["rlnTomoYShiftAngst"] == pytest.approx(float(t["rlnTomoYShiftAngst"]) - my, abs=2e-3)
        assert b[M.COL_WARP_RMS] == pytest.approx(np.hypot(sx, sy), rel=2e-2)
    assert not geo["volume_warp"]
    # RELION's projection with those shifts against Warp's with the grid: apart by the warp less its mean
    size_px, image = (400, 300, 80), (320, 240)
    img = np.array(image) * PX
    pts = rng.uniform(0, 1, (300, 3)) * size_px
    root = ET.parse(path).getroot()
    for i in (0, n // 2, n - 1):
        row = dict(tilts[i], **dict((k, str(v)) for k, v in back[i].items() if k in M.GEOMETRY))
        uv, _ = relion_project(row, pts, size_px, image, PX)
        uv_a, _ = warp_project(path, i, mirror(pts, size_px))
        means = [_field_stats(path, tag, i)[0] for tag in ("GridMovementX", "GridMovementY")]
        before = uv * PX + means  # where Warp is before its warp
        inside = ((before > 0) & (before < img)).all(axis=1)  # (out of the image, the grid's edge goes on)
        assert inside.sum() > 50
        for k, tag in enumerate(("GridMovementX", "GridMovementY")):
            warp = warp_grid(root.find(tag), i)(before[inside, 0] / img[0], before[inside, 1] / img[1])
            assert np.abs(uv[inside, k] * PX - uv_a[inside, k] - (warp - means[k])).max() < 5e-3


def test_grids_of_another_depth(tmp_path):
    tilts = _tilt_rows(np.random.default_rng(1))
    n = len(tilts)
    path = str(tmp_path / "TS2.xml")
    M.write_xml(path, M.to_warp(tilts), _ts(n))
    _with_grid(path, "GridMovementY", 1, lambda z, x, y: 2.0)  # one layer: every tilt's
    assert all(b["rlnTomoYShiftAngst"] == pytest.approx(float(t["rlnTomoYShiftAngst"]) - 2, abs=1e-5)
               for t, b in zip(tilts, M.from_warp(M.read_xml(path), n)))
    _with_grid(path, "GridVolumeWarpX", 1, lambda z, x, y: 0.5)
    assert M.read_xml(path)["volume_warp"]


def test_spline_weights_interpolate_the_nodes():
    for n in (1, 2, 3, 5):
        for k in range(n):
            w = M.spline_weights(n, k / (n - 1) if n > 1 else 0.0)
            assert w == pytest.approx([1.0 if i == k else 0.0 for i in range(n)], abs=1e-12)
        for u in (0.0, 0.13, 0.5, 0.77, 1.0):
            vals = np.random.default_rng(n).normal(size=n)
            expect = einspline_eval(einspline_1d(vals), [u])[0] if n > 1 else vals[0]
            assert np.dot(M.spline_weights(n, u), vals) == pytest.approx(expect, abs=1e-9)


# ---------------------------------------------------------------------------- schedule and config


def test_schedule():
    s = M.parse_schedule(M.DEFAULT_SCHEDULE)
    assert s[0] == {"downsample": 3, "alignment": "anchoring"} and s[-1] == {"downsample": 1, "alignment": [3, 3]}
    assert len(s) == 8 and M.schedule_text(s) == M.DEFAULT_SCHEDULE
    assert M.parse_schedule("2:spline, 1:2x2x2x10")[1]["alignment"] == [2, 2, 2, 10]
    for bad in ("3", "0:global", "1:fancy", "1:3x", "x:global", "1:3x3x3"):
        with pytest.raises(C.Usage):
            M.parse_schedule(bad)


def test_yaml_of_the_config():
    config = M.train_config({"schedule": "2:anchoring 1:3x3", "lr_milestones": "5 15"}, "External/job020/warp_tiltseries")
    text = M.to_yaml(config)
    assert "  iteration_settings:\n    - {\"downsample\": 2, \"alignment\": \"anchoring\"}\n" \
           "    - {\"downsample\": 1, \"alignment\": [3, 3]}" in text
    assert "  model_checkpoint: null" in text and "    milestones: [5, 15]" in text
    assert "  training_directory: \"External/job020/warp_tiltseries\"" in text
    yaml = pytest.importorskip("yaml")
    assert yaml.safe_load(text) == config


def test_config_defaults_are_miss_alignments():
    c = M.train_config({}, "run")
    assert c["model_training"] == {"model_architecture": "default", "model_checkpoint": None, "loss_margin": 0.5,
                                   "learning_rate": 1e-3, "weight_decay": 1e-4, "max_epochs_per_iteration": 30,
                                   "warmup_steps": 500, "multistep_lr_scheduler": {"milestones": [], "gamma": 0.5}}
    assert c["data_loading"] == {"batch_size": 32, "patch_size": 96, "steps_per_epoch": 1000}
    assert c["tilt_series_alignment"] == {"patch_size": 96, "patch_overlap": 0.1, "batch_size": 32}
    assert c["general"]["seed"] == 45132 and c["general"]["apply_ctf"] is False
    # the form's defaults are the template's
    v = CATALOG.variant(TRAIN).default_values(ENV)
    own = dict((k, v[k]) for k in CATALOG.variant(TRAIN).own_keys)
    full = M.train_config(own, "run")
    assert full["model_training"]["multistep_lr_scheduler"]["milestones"] == [5, 15]
    assert full["shift_generation"] == {"trajectory_probability": 0.5, "trajectory_max_shift": 10.0,
                                        "jitter_probability": 0.5, "jitter_max_std": 2.0, "outlier_probability": 0.5,
                                        "outlier_max_shift": 20.0, "fracture_probability": 0.5,
                                        "fracture_max_shift": 20.0}
    assert {k: full[k] for k in ("data_loading", "tilt_series_alignment")} == \
        {k: c[k] for k in ("data_loading", "tilt_series_alignment")}


def test_devices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    visible, train, recon = M.device_lists({"gpu_ids": "1:3", "training_devices": "3",
                                            "reconstruction_devices": "1,1,3"}, TRAIN)
    assert visible == "5,7" and train == [1] and recon == [0, 0, 1]
    with pytest.raises(C.Usage, match="GPU 2 is not one of the job's GPUs"):
        M.device_lists({"gpu_ids": "1:3", "training_devices": "2"}, TRAIN)
    assert M.device_lists({"gpu_ids": "0:1"}, INFER) == ("4,5", [], [])


# ---------------------------------------------------------------------------- the forms


def test_forms():
    for kind, tabs in ((TRAIN, ["Input", "Iterations", "Training", "Shifts", "Alignment", "Compute", "Cluster",
                                "Running"]),
                       (INFER, ["Input", "Models", "Alignment", "Compute", "Cluster", "Running"])):
        v = CATALOG.variant(kind)
        assert v.label == "relion.external" and v.is_tomo and [t.label for t in v.tabs] == tabs
        for t in v.tabs:
            for r in t.rows:
                assert all(k in v.options for k in r.keys)
                assert r.group is None or r.group in v.groups
        js = v.new_jobstar(ENV)
        assert missalign_kind_of(js) == kind and js.options["fn_exe"] == runner_command(kind)
        assert v.values_from_jobstar(js, ENV)[0] == v.default_values(ENV)
        vals = v.default_values(ENV)
        vals.update(in_tiltseries="Align/job005/aligned_tilt_series.star", tomo_names="TS_01 TS_02",
                    more_args="--x 'a b'", do_queue="Yes", nr_threads="16")
        js = v.make_jobstar(vals, False, "External/job020/", None)
        assert js.options["nr_threads"] == "16" and '"' not in js.options["other_args"]
        back, ignored = v.values_from_jobstar(js, ENV)
        assert back == vals and not ignored
        own, other = decode(js.options["other_args"])
        assert not other and set(own) == set(v.own_keys)
        assert missalign_main_input(js) == "Align/job005/aligned_tilt_series.star"
    train = CATALOG.variant(TRAIN).options
    assert "training_devices" in train and "model_source" not in train
    infer = CATALOG.variant(INFER).options
    assert "model_source" in infer and "training_devices" not in infer and "loss_margin" not in infer
    assert train["schedule"].default == M.DEFAULT_SCHEDULE and infer["schedule"].default == ""


def test_groups_switch_rows():
    v = CATALOG.variant(INFER)
    vals = v.default_values(ENV)
    group_of = {r.keys[0]: r.group for t in v.tabs for r in t.rows}
    assert v.group_active(group_of["in_tiltseries"], vals) and not v.group_active(group_of["warp_dir"], vals)
    assert v.group_active(group_of["cache_dir"], vals) and not v.group_active(group_of["model_run"], vals)
    vals.update(input_kind=M.WARP_INPUT, model_source=M.TRAINED)
    assert not v.group_active(group_of["in_tiltseries"], vals) and v.group_active(group_of["warp_dir"], vals)
    assert not v.group_active(group_of["cache_dir"], vals) and v.group_active(group_of["model_run"], vals)


def test_defaults_from_the_environment(monkeypatch):
    monkeypatch.setenv("CRYO_SAVANNA_MISSALIGN_ENV", "ma")
    assert MissAlignCatalog(JobDefs.load(), ENV).variant(TRAIN).options["missalign_env"].default == "ma"
    monkeypatch.delenv("CRYO_SAVANNA_MISSALIGN_ENV")
    assert MissAlignCatalog(JobDefs.load(), ENV).variant(TRAIN).options["missalign_env"].default == "miss-alignment"


def test_names_and_family():
    assert missalign_kind("python3 .cryo-savanna/missalign_runner.py train") == TRAIN
    assert missalign_kind("python3 .cryo-savanna/missalign_runner.py infer") == INFER
    assert missalign_kind("python3 .cryo-savanna/missalign_runner.py other") is None
    assert missalign_kind("python3 .cryo-savanna/membrain_runner.py segment") is None
    assert external_program(runner_command(TRAIN)) == "miss-alignment training"
    assert X.family_of(CATALOG.variant(INFER).new_jobstar(ENV)) == X.MISSALIGN


def test_main_input_of_each_kind():
    v = CATALOG.variant(INFER)

    def js(**kw):
        vals = v.default_values(ENV)
        vals.update(in_tiltseries="Align/job005/aligned_tilt_series.star", **kw)
        return v.make_jobstar(vals, False, "External/job020/", None)

    assert missalign_main_input(js()) == "Align/job005/aligned_tilt_series.star"
    assert missalign_main_input(js(input_kind=M.WARP_INPUT)) is None
    assert missalign_main_input(js(input_kind=M.WARP_INPUT, model_source=M.TRAINED,
                                   model_run="External/job019/miss_alignment_models.star")) == \
        "External/job019/miss_alignment_models.star"


def test_inputs_go_in_external_fields(tomo_project):
    pipeline = Pipeline.read(tomo_project)
    v = CATALOG.variant(TRAIN)
    vals = v.default_values(ENV)
    vals["in_tiltseries"] = "AlignTiltSeries/job005/aligned_tilt_series.star"
    o = v.make_jobstar(vals, False, "External/job015/", pipeline).options
    slots = (o["in_mov"], o["in_mic"], o["in_part"], o["in_coords"], o["in_3dref"], o["in_mask"])
    assert "AlignTiltSeries/job005/aligned_tilt_series.star" in slots
    vals["input_kind"] = M.WARP_INPUT  # only the input of the kind chosen
    o = v.make_jobstar(vals, False, "External/job015/", pipeline).options
    assert "AlignTiltSeries/job005/aligned_tilt_series.star" not in (o["in_mov"], o["in_mic"], o["in_part"])


def test_gpu_queue_knows_its_gpus():
    from cryo_savanna.project.gpu_queue import job_gpu_ids
    for kind in (TRAIN, INFER):
        v = CATALOG.variant(kind)
        vals = v.default_values(ENV)
        vals["gpu_ids"] = "1:2"
        assert job_gpu_ids(v.make_jobstar(vals, False, "External/job015/", None)) == [1, 2]


def test_newest_inputs(tomo_project):
    from cryo_savanna.jobdefs.hand_jobs import newest_input
    pipeline = Pipeline.read(tomo_project)
    assert newest_inputs(pipeline, TRAIN) == newest_input(pipeline) == {"in_tiltseries": "CtfRefine/job014/tomograms.star"}
    p = Pipeline.read(tomo_project)  # an infer job also takes the newest train job's models
    from cryo_savanna.project.pipeline import Node
    p.nodes["External/job030/miss_alignment_models.star"] = Node("External/job030/miss_alignment_models.star",
                                                                 M.NODE_MODELS, producer="External/job030/")
    assert newest_inputs(p, INFER) == {"in_tiltseries": "CtfRefine/job014/tomograms.star", "model_source": M.TRAINED,
                                       "model_run": "External/job030/miss_alignment_models.star"}


# ---------------------------------------------------------------------------- a fake miss-alignment

FAKE = """
    import glob, json, os, shutil, sys
    import xml.etree.ElementTree as ET
    import mrcfile, numpy as np
    a = sys.argv[1:]
    def arg(f, d=None):
        return a[a.index(f) + 1] if f in a else d
    keys = ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MISS_ALIGNMENT_LOG_LEVEL", "NCCL_P2P_DISABLE", "TMPDIR",
            "MISS_CLUSTER_CONFIG", "MISS_CLUSTER_SCRIPT", "MISS_CLUSTER_VAR_partition", "MISS_ALIGNMENT_CACHE_DIR")
    with open(os.environ["FAKE_LOG"], "a") as fh:
        fh.write(json.dumps({"argv": a, "env": dict((k, os.environ.get(k)) for k in keys)}) + "\\n")
    mode = a[0]
    config = arg("--config-file")
    assert os.path.isfile(config)
    with open(os.path.join(os.path.dirname(config), "config.json")) as fh:
        cfg = json.load(fh)
    g = cfg["general"]
    run = arg("--data-directory") or g.get("data_directory") or g["training_directory"]
    sched = g.get("iteration_settings") or [{"downsample": 1, "alignment": "global"}] * 8
    start = int(arg("--start-at-iteration"))
    xmls = sorted(glob.glob(os.path.join(run, "*.xml")))
    def n_tilts(x):
        return len(ET.parse(x).getroot().find("Angles").text.split())
    if "--prepare-stacks" in a:
        px = float(arg("--prepare-stacks"))
        for x in xmls:
            root = ET.parse(x).getroot()
            data_dir = root.get("DataDirectory") or run
            for m in root.find("MoviePath").text.split():
                p = os.path.join(data_dir, m)
                avg = os.path.join(os.path.dirname(p), "average", os.path.splitext(os.path.basename(p))[0] + ".mrc")
                if not os.path.isfile(avg):
                    print("Traceback (most recent call last):\\nFileNotFoundError: Average image not found: " + avg)
                    sys.exit(1)
            name = os.path.splitext(os.path.basename(x))[0]
            d = os.path.join(run, "tiltstack", name)
            os.makedirs(d, exist_ok=True)
            with mrcfile.new(os.path.join(d, name + ".st"), overwrite=True) as mrc:
                mrc.set_data(np.zeros((n_tilts(x), 4, 4), np.float32))
                mrc.voxel_size = px
    for x in xmls:  # every tilt series has its stack
        name = os.path.splitext(os.path.basename(x))[0]
        with mrcfile.open(os.path.join(run, "tiltstack", name, name + ".st"), permissive=True) as mrc:
            assert mrc.data.shape[0] == n_tilts(x)
    it0 = os.path.join(run, "iter%d" % start)
    if start == 0:
        os.makedirs(it0, exist_ok=True)
        for x in xmls:
            shutil.copyfile(x, os.path.join(it0, os.path.basename(x)))
    else:
        for x in glob.glob(os.path.join(it0, "*.xml")):
            shutil.copyfile(x, os.path.join(run, os.path.basename(x)))
    fail_at = int(os.environ.get("FAKE_FAIL_AT", "0"))
    for i in range(start, len(sched)):
        if fail_at == i + 1:
            print("Traceback (most recent call last):\\nRuntimeError: boom in iteration %d" % (i + 1))
            sys.exit(1)
        grid = isinstance(sched[i]["alignment"], list)
        for x in xmls:
            tree = ET.parse(x)
            root = tree.getroot()
            e = root.find("AxisOffsetX")
            e.text = "\\n".join(repr(float(v) + 1.0) for v in e.text.split())
            n = n_tilts(x)
            if grid:
                for old in root.findall("GridMovementX"):
                    root.remove(old)
                gx = ET.SubElement(root, "GridMovementX", Width="3", Height="3", Depth=str(n))
                for z in range(n):
                    for k in range(9):
                        v = 0.5 + (0.1 if k == 0 else -0.1 if k == 1 else 0.0)
                        ET.SubElement(gx, "Node", X=str(k % 3), Y=str(k // 3), Z=str(z), Value=repr(v))
            tree.write(x)
            name = os.path.splitext(os.path.basename(x))[0]
            with open(os.path.join(run, name + "_alignment_loss.json"), "w") as fh:
                json.dump({"tilt_series": name, "final_loss": 1.0 / (i + 1), "all_loss_values": [2.0, 1.0 / (i + 1)],
                           "n_optimization_steps": 2}, fh)
        d = os.path.join(run, "iter%d" % (i + 1))
        os.makedirs(d, exist_ok=True)
        for x in xmls:
            shutil.copyfile(x, os.path.join(d, os.path.basename(x)))
            name = os.path.splitext(os.path.basename(x))[0] + "_alignment_loss.json"
            shutil.copyfile(os.path.join(run, name), os.path.join(d, name))
        if mode == "train":
            open(os.path.join(d, "model.ckpt"), "w").write("model %d" % (i + 1))
        else:
            open(os.path.join(d, "model_source.txt"), "w").write((arg("--model-run-directory") or "pretrained") + "\\n")
"""


@pytest.fixture
def fake_missalign(tmp_path, monkeypatch):
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    f = bin_dir / "miss-alignment"
    f.write_text(f"#!{sys.executable}\n" + textwrap.dedent(FAKE))
    f.chmod(0o755)
    log = tmp_path / "fake.log"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.setenv("CRYO_SAVANNA_POLL_S", "0.05")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return log


def calls(log):
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _mrc(path, data, px):
    path.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.asarray(data, np.float32))
        m.voxel_size = px


SHIFTS = {"TS_01": [(10.0 * i, -5.0 * i) for i in range(len(TILTS))],
          "TS_02": [(-3.0 * i, 2.0 * i) for i in range(len(TILTS))]}


@pytest.fixture
def project(tmp_path):
    """A RELION 5 tilt-series set with its alignment and its images (Align/job005/aligned_tilt_series.star)."""
    p = tmp_path / "proj"
    rows = []
    for name in NAMES:
        tilt_rows = []
        for i, t in enumerate(TILTS):
            mic = f"MotionCorr/job002/frames/{name}_{i + 1:03d}.mrc"
            _mrc(p / mic, np.full((NY, NX), i), PX)
            xs, ys = SHIFTS[name][i]
            tilt_rows.append([mic, t, 3.0 * i, 30000 + 100 * i, 29000 + 100 * i, 45.0, 0.0, t, 85.0, xs, ys])
        star = f"Align/job005/tilt_series/{name}.star"
        (p / star).parent.mkdir(parents=True, exist_ok=True)
        C.write_star(str(p / star), [(name, None, [
            "rlnMicrographName", "rlnTomoNominalStageTiltAngle", "rlnMicrographPreExposure", "rlnDefocusU",
            "rlnDefocusV", "rlnDefocusAngle", "rlnTomoXTilt", "rlnTomoYTilt", "rlnTomoZRot", "rlnTomoXShiftAngst",
            "rlnTomoYShiftAngst"], tilt_rows)])
        rows.append([name, star, 300.0, 2.7, 0.1, PX, -1.0, 400, 300, 200, f"Tomograms/job006/rec_{name}.mrc"])
    C.write_star(str(p / "Align/job005/aligned_tilt_series.star"), [("global", None, [
        "rlnTomoName", "rlnTomoTiltSeriesStarFile", "rlnVoltage", "rlnSphericalAberration", "rlnAmplitudeContrast",
        "rlnTomoTiltSeriesPixelSize", "rlnTomoHand", "rlnTomoSizeX", "rlnTomoSizeY", "rlnTomoSizeZ",
        "rlnTomoReconstructedTomogram"], rows)])
    return p


def values(kind, **kw):
    v = CATALOG.variant(kind).default_values(ENV)
    v.update({"in_tiltseries": "Align/job005/aligned_tilt_series.star", "missalign_env": "", "cuda_module": "",
              "gpu_ids": "0:1", "prepare_stacks": "10"})
    if kind == TRAIN:
        v.update(schedule="2:anchoring 1:3x3", training_devices="0", reconstruction_devices="1,1")
    v.update(kw)
    return v


def run_runner(project, job, kind, vals, env=None):
    js = CATALOG.variant(kind).make_jobstar(vals, False, job, None)
    (project / job).mkdir(parents=True, exist_ok=True)
    js.write(project / job / "job.star")  # as RELION writes it
    install_runner(project)
    cmd = f"{js.options['fn_exe']} --o {job} --j 4 {js.options['other_args']}"
    e = dict(os.environ, **(env or {}))
    return subprocess.run(cmd, shell=True, cwd=project, env=e, capture_output=True, text=True, timeout=120)


def general(path):
    """The label/value pairs of a STAR file's data_general."""
    b = read_star(path)["general"]
    return dict(zip(b.columns, b.rows[0]))


def tilts_of(project, star, name):
    b = read_star(project / star)[name]
    return [dict(zip(b.columns, r)) for r in b.rows]


# ---------------------------------------------------------------------------- RELION input


def test_train_on_relion_tilt_series(project, fake_missalign):
    job = "External/job020/"
    res = run_runner(project, job, TRAIN, values(TRAIN, nccl_p2p_disable="Yes", log_level="INFO", tmpdir="scratch"))
    assert res.returncode == 0, res.stderr + res.stdout
    d = project / job
    assert (d / C.SUCCESS).exists()
    [call] = calls(fake_missalign)
    a = call["argv"]
    assert a[:3] == ["train", "--config-file", job + M.CONFIG]
    assert a[a.index("--training-devices") + 1] == "0" and a[a.index("--reconstruction-devices") + 1] == "1,1"
    assert a[a.index("--prepare-stacks") + 1] == "10" and a[a.index("--start-at-iteration") + 1] == "0"
    assert a[a.index("--dataloaders-per-trainer") + 1] == "2" and a[a.index("--pool-size") + 1] == "1000"
    assert "--preprocess" not in a and "--n-cluster-workers" not in a
    env = call["env"]
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1" and env["OMP_NUM_THREADS"] == "1"
    assert env["MISS_ALIGNMENT_LOG_LEVEL"] == "INFO" and env["NCCL_P2P_DISABLE"] == "1"
    assert env["TMPDIR"] == str(project / "scratch")
    # the Warp XMLs, the images as Warp's averages
    run = d / M.WORK
    root = ET.parse(run / "iter0" / "TS_01.xml").getroot()
    assert root.get("AreAnglesInverted") == "False"  # rlnTomoHand -1
    assert root.get("VolumeDimensionsAngstrom") == "600, 450, 300"  # rlnTomoSize* × the pixel size
    assert root.find("MoviePath").text.split() == [f"TS_01_{i + 1:03d}.mrc" for i in range(len(TILTS))]
    assert [float(v) for v in root.find("Angles").text.split()] == TILTS
    offsets = [float(v) for v in root.find("AxisOffsetX").text.split()]  # Warp's centre is half a pixel on
    assert offsets == pytest.approx([xs - PX / 2 for xs, _ in SHIFTS["TS_01"]])
    assert os.path.realpath(run / "average" / "TS_01_002.mrc") == \
        os.path.realpath(project / "MotionCorr/job002/frames/TS_01_002.mrc")
    # the alignment back in RELION: two iterations of +1 Å in X, the second's warp grid's mean taken out
    warp_mean, warp_sd = _field_stats(str(run / "iter2" / "TS_01.xml"), "GridMovementX", 0)
    out = read_star(d / M.OUT_SET)["global"]
    assert "rlnTomoReconstructedTomogram" not in out.columns and len(out.rows) == 2
    ts = dict(zip(out.columns, out.rows[0]))
    assert ts["rlnTomoTiltSeriesStarFile"] == job + "tilt_series/TS_01.star" and ts["rlnTomoHand"] == "-1.000000"
    for i, t in enumerate(tilts_of(project, ts["rlnTomoTiltSeriesStarFile"], "TS_01")):
        xs, ys = SHIFTS["TS_01"][i]
        assert float(t["rlnTomoXShiftAngst"]) == pytest.approx(xs + 2 - warp_mean, abs=1e-3)
        assert float(t["rlnTomoYShiftAngst"]) == pytest.approx(ys, abs=1e-5)
        assert float(t["rlnTomoYTilt"]) == pytest.approx(TILTS[i]) and float(t["rlnTomoZRot"]) == pytest.approx(85)
        assert float(t[M.COL_WARP_RMS]) == pytest.approx(warp_sd, rel=2e-2)
        assert t["rlnMicrographName"].startswith("MotionCorr/job002/frames/")  # the rest as it was
    nodes = read_star(d / C.OUTPUT_NODES)["output_nodes"]
    assert [r for r in nodes.rows] == [[job + M.OUT_SET, M.NODE_TILT_SERIES], [job + M.MODELS, M.NODE_MODELS],
                                       [job + M.SUMMARY, M.NODE_SUMMARY]]
    # the summary and the models
    s = read_star(d / M.SUMMARY)
    assert [r[3] for r in s["iterations"].rows] == ["done", "done"]
    assert len(s["losses"].rows) == 4 and general(d / M.SUMMARY)[M.COL_DONE] == "2"
    run_dir, schedule = M.read_models(str(d / M.MODELS))
    assert run_dir == job + M.WORK and M.schedule_text(schedule) == "2:anchoring 1:3x3"
    cfg = json.loads((d / M.CONFIG_JSON).read_text())
    assert cfg["general"]["training_directory"] == job + M.WORK
    assert "iteration_settings:" in (d / M.CONFIG).read_text()
    # run again (continue): nothing left to do
    res = run_runner(project, job, TRAIN, values(TRAIN))
    assert res.returncode == 0 and "nothing to run" in res.stdout and len(calls(fake_missalign)) == 1


def test_a_continue_goes_on_after_the_last_iteration(project, fake_missalign):
    job = "External/job020/"
    vals = values(TRAIN, schedule="2:anchoring 1:global 1:global")
    res = run_runner(project, job, TRAIN, vals, {"FAKE_FAIL_AT": "2"})
    assert res.returncode != 0 and (project / job / C.FAILURE).exists()
    assert "boom in iteration 2" in res.stderr and "Continue the job" in res.stderr
    s = read_star(project / job / M.SUMMARY)
    assert [r[3] for r in s["iterations"].rows] == ["done", "pending", "pending"]
    res = run_runner(project, job, TRAIN, vals)
    assert res.returncode == 0, res.stderr
    second = calls(fake_missalign)[-1]["argv"]
    assert second[second.index("--start-at-iteration") + 1] == "1"
    assert "--prepare-stacks" not in second  # the stacks are there
    t = tilts_of(project, job + "tilt_series/TS_02.star", "TS_02")
    assert float(t[1]["rlnTomoXShiftAngst"]) == pytest.approx(SHIFTS["TS_02"][1][0] + 3, abs=1e-5)


def test_inputs_are_checked_before_anything_runs(project, fake_missalign):
    job = "External/job020/"
    os.remove(project / "MotionCorr/job002/frames/TS_02_003.mrc")
    res = run_runner(project, job, TRAIN, values(TRAIN))
    assert res.returncode != 0 and "TS_02: image not found" in res.stderr and not calls(fake_missalign)
    assert not (project / job / M.WORK / "TS_01.xml").exists()
    res = run_runner(project, job, TRAIN, values(TRAIN, prepare_stacks=""))
    assert res.returncode != 0 and "stack pixel size" in res.stderr
    res = run_runner(project, job, TRAIN, values(TRAIN, training_devices="3"))
    assert res.returncode != 0 and "GPU 3 is not one of the job's GPUs" in res.stderr


def test_infer_with_a_train_jobs_models(project, fake_missalign):
    assert run_runner(project, "External/job020/", TRAIN, values(TRAIN)).returncode == 0
    job = "External/job021/"
    vals = values(INFER, model_source=M.TRAINED, model_run="External/job020/" + M.MODELS, tomo_names="TS_02")
    res = run_runner(project, job, INFER, vals)
    assert res.returncode == 0, res.stderr
    a = calls(fake_missalign)[-1]["argv"]
    assert a[0] == "infer" and a[a.index("--model-run-directory") + 1] == "External/job020/" + M.WORK
    assert a[a.index("--data-directory") + 1] == job + M.WORK and "--training-devices" not in a
    cfg = json.loads((project / job / M.CONFIG_JSON).read_text())
    assert M.schedule_text(cfg["general"]["iteration_settings"]) == "2:anchoring 1:3x3"  # the models'
    assert [r[0] for r in read_star(project / job / M.OUT_SET)["global"].rows] == ["TS_02"]
    nodes = read_star(project / job / C.OUTPUT_NODES)["output_nodes"]
    assert [r[1] for r in nodes.rows] == [M.NODE_TILT_SERIES, M.NODE_SUMMARY]
    # more iterations than the models
    res = run_runner(project, "External/job022/", INFER, dict(vals, schedule="1:global 1:global 1:global"))
    assert res.returncode != 0 and "no models for iteration(s) 3" in res.stderr


def test_infer_with_pretrained_models_and_the_cluster(project, fake_missalign, tmp_path):
    (tmp_path / "cluster.json").write_text("{}")
    (tmp_path / "worker.sh").write_text("#!/bin/bash\n{{command}}\n")
    job = "External/job021/"
    vals = values(INFER, n_cluster_workers="4", cluster_config=str(tmp_path / "cluster.json"),
                  cluster_script=str(tmp_path / "worker.sh"), cluster_vars="partition=gpu", cache_dir="models")
    res = run_runner(project, job, INFER, vals)
    assert res.returncode == 0, res.stderr
    call = calls(fake_missalign)[-1]
    a, env = call["argv"], call["env"]
    assert "--model-run-directory" not in a and a[a.index("--n-cluster-workers") + 1] == "4"
    assert env["MISS_CLUSTER_CONFIG"] == str(tmp_path / "cluster.json")
    assert env["MISS_CLUSTER_SCRIPT"] == str(tmp_path / "worker.sh")
    assert env["MISS_CLUSTER_VAR_partition"] == "gpu" and env["MISS_ALIGNMENT_CACHE_DIR"] == str(project / "models")
    assert "easymode" in res.stdout
    cfg = json.loads((project / job / M.CONFIG_JSON).read_text())
    assert "iteration_settings" not in cfg["general"] and "model_run_directory" not in cfg["general"]
    assert general(project / job / M.SUMMARY)[M.COL_PLANNED] == "8"
    res = run_runner(project, "External/job022/", INFER, dict(vals, schedule=" ".join(["1:global"] * 9)))
    assert res.returncode != 0 and "cover 8 iterations" in res.stderr


# ---------------------------------------------------------------------------- Warp input


@pytest.fixture
def warp(project):
    """A WarpTools project: warp_tiltseries/ (XMLs, tiltstack/) and warp_frameseries/average/."""
    src = project / "warp" / "warp_tiltseries"
    for name in NAMES:
        tilts = [{"rlnTomoYTilt": str(t), "rlnTomoZRot": "85", "rlnTomoXShiftAngst": "1", "rlnTomoYShiftAngst": "2"}
                 for t in TILTS]
        ts = _ts(len(TILTS))
        ts["movies"] = [f"../warp_frameseries/{name}_{i:03d}.tif" for i in range(len(TILTS))]
        src.mkdir(parents=True, exist_ok=True)
        M.write_xml(str(src / f"{name}.xml"), M.to_warp(tilts), ts)
        _mrc(src / "tiltstack" / name / f"{name}.st", np.ones((len(TILTS), 4, 4)), 10.0)
        for i in range(len(TILTS)):
            _mrc(project / "warp" / "warp_frameseries" / "average" / f"{name}_{i:03d}.mrc", np.zeros((NY, NX)), PX)
    return src


def _bytes(folder):
    return dict((str(p.relative_to(folder)), p.read_bytes()) for p in sorted(folder.rglob("*")) if p.is_file())


def test_infer_on_warp_tilt_series_as_they_are(project, warp, fake_missalign):
    before = _bytes(warp)
    job = "External/job021/"
    res = run_runner(project, job, INFER, values(INFER, input_kind=M.WARP_INPUT, warp_dir="warp/warp_tiltseries",
                                                 prepare_stacks=""))
    assert res.returncode == 0, res.stderr
    a = calls(fake_missalign)[-1]["argv"]
    assert "--prepare-stacks" not in a and a[a.index("--data-directory") + 1] == job + M.WORK
    run = project / job / M.WORK
    stack = run / "tiltstack" / "TS_01" / "TS_01.st"
    assert stack.is_symlink() and os.path.realpath(stack) == os.path.realpath(warp / "tiltstack/TS_01/TS_01.st")
    xml = ET.parse(run / "TS_01.xml").getroot()
    assert float(xml.find("AxisOffsetX").text.split()[0]) == pytest.approx(9)  # 8 pretrained iterations
    assert _bytes(warp) == before  # the source as it was
    nodes = read_star(project / job / C.OUTPUT_NODES)["output_nodes"]
    assert [r[1] for r in nodes.rows] == [M.NODE_SUMMARY] and not (project / job / M.OUT_SET).exists()


def test_stacks_made_from_warps_averages(project, warp, fake_missalign):
    before = _bytes(warp)
    job = "External/job021/"
    vals = values(INFER, input_kind=M.WARP_INPUT, warp_dir="warp/warp_tiltseries", tomo_names="TS_02",
                  schedule="1:global 1:global")
    # stacks linked by an earlier run are not written through
    run = project / job / M.WORK
    (run / "tiltstack" / "TS_02").mkdir(parents=True)
    os.symlink(os.path.realpath(warp / "tiltstack/TS_02/TS_02.st"), run / "tiltstack" / "TS_02" / "TS_02.st")
    res = run_runner(project, job, INFER, vals)
    assert res.returncode == 0, res.stderr + res.stdout
    a = calls(fake_missalign)[-1]["argv"]
    assert a[a.index("--prepare-stacks") + 1] == "10"  # (the fake found Warp's averages from the job's XMLs)
    stack = run / "tiltstack" / "TS_02" / "TS_02.st"
    assert stack.is_file() and not stack.is_symlink()
    assert sorted(p.name for p in run.glob("*.xml")) == ["TS_02.xml"]
    # the XMLs keep their own DataDirectory (none) once miss-alignment is done
    for x in list(run.glob("*.xml")) + list(run.glob("iter*/*.xml")):
        assert ET.parse(x).getroot().get("DataDirectory") is None, x
    assert _bytes(warp) == before


def test_warp_input_needs_its_stacks_or_a_pixel_size(project, warp, fake_missalign):
    os.remove(warp / "tiltstack/TS_01/TS_01.st")
    res = run_runner(project, "External/job021/", INFER, values(INFER, input_kind=M.WARP_INPUT,
                                                                warp_dir="warp/warp_tiltseries", prepare_stacks=""))
    assert res.returncode != 0 and "TS_01: no tilt stack" in res.stderr and not calls(fake_missalign)


# ---------------------------------------------------------------------------- views, settings, the window


def test_losses_view(qtbot, project, fake_missalign):
    from cryo_savanna.viewers.views import TablePlotView
    job = "External/job020/"
    vals = values(TRAIN)
    assert run_runner(project, job, TRAIN, vals).returncode == 0
    js = JobStar.read(project / job / "job.star")
    ctx = R.JobContext(project, job, "relion.external", "Succeeded",
                       [(job + M.OUT_SET, M.NODE_TILT_SERIES), (job + M.SUMMARY, M.NODE_SUMMARY)], js.options)
    views = R.views_for(ctx)
    a = views[0].args
    assert views[0].title == "Losses" and a == {
        "star": job + M.SUMMARY, "block": "losses", "columns": [M.COL_ITER, M.COL_LOSS],
        "scatter": (M.COL_ITER, M.COL_LOSS), "start_scatter": True, "mean": True}
    view = TablePlotView(project, a["star"], a["block"], a["columns"], a["scatter"], a["start_scatter"], a["mean"])
    qtbot.addWidget(view)
    view.tasks.wait()
    tp = view.plot
    # first: a scatter of the mean final loss of each iteration, as data_iterations has it
    assert tp.mode.currentText() == "Scatter" and tp.points.currentText() == "Mean per X"
    assert (tp.xcol.currentText(), tp.ycol.currentText()) == (M.COL_ITER, M.COL_LOSS)
    (item,) = tp.grid.ci.items
    xs, ys = next(i for i in item.items if hasattr(i, "getData")).getData()
    summary = read_star(project / job / M.SUMMARY)
    its = summary["iterations"]
    assert len(its) > 1 and len(summary["losses"]) > len(its)
    assert list(xs) == [float(r[its.col_index(M.COL_ITER)]) for r in its.rows]
    assert np.allclose(ys, [float(r[its.col_index(M.COL_MEAN_LOSS)]) for r in its.rows], atol=1e-6)
    tp.points.setCurrentIndex(0)  # each tilt series' loss, the axes and histograms to choose as before
    assert tp.scatter is not None and len(tp.scatter.data) == len(summary["losses"])
    tp.mode.setCurrentIndex(0)
    assert len(tp.grid.ci.items) == 2 and not tp.points.isVisibleTo(tp)


def test_last_settings(tmp_path):
    p = Pipeline(job_counter=17)
    p.processes["External/job015/"] = Process("External/job015/", "", "relion.external", "Succeeded")
    (tmp_path / "External/job015").mkdir(parents=True)
    CATALOG.variant(INFER).make_jobstar(values(INFER, missalign_env="ma", cache_dir="/c", cluster_vars="partition=g"),
                                        False, "External/job015/", None).write(tmp_path / "External/job015/job.star")
    got = last_settings(tmp_path, p)
    assert got["missalign_env"] == "ma" and got["cache_dir"] == "/c" and got["cluster_vars"] == "partition=g"
    assert "in_tiltseries" not in got


def test_new_missalign_jobs_in_window(qtbot, tomo_project, tmp_path):
    from qtpy.QtCore import QSettings

    from cryo_savanna.ui.main_window import MainWindow
    proj = tmp_path / "tomo"
    shutil.copytree(tomo_project, proj, symlinks=True)
    w = MainWindow(proj, poll_s=1000.0, settings=QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat))
    qtbot.addWidget(w)
    w.load_now()
    titles = [a.text() for a in w.actions.external_menu.actions()]
    assert "miss-alignment: train models and align tilt series" in titles
    assert "miss-alignment: align tilt series (pretrained models)" in titles
    w.actions.new_missalign_job(TRAIN)
    ed = w.actions.editor
    assert ed.variant.kind == TRAIN and "miss-alignment" in ed.title.text()
    assert ed.values()["in_tiltseries"] == "CtfRefine/job014/tomograms.star"
    assert ed.widgets["in_tiltseries"].isEnabled() and not ed.widgets["warp_dir"].isEnabled()
    ed.widgets["input_kind"].set_value(M.WARP_INPUT)
    ed._on_changed("input_kind")
    assert ed.widgets["warp_dir"].isEnabled() and not ed.widgets["in_tiltseries"].isEnabled()
    js = ed.jobstar()
    assert missalign_kind_of(js) == TRAIN and "--input_kind 'Warp tilt series'" in js.options["other_args"]
    w.actions.new_missalign_job(INFER)
    assert w.actions.editor.variant.kind == INFER
