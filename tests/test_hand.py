# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Defocus handedness jobs: RELION's geometry, the fit, and the runner with a fake CTFFIND."""

import json
import os
import random
import sys
import textwrap

import mrcfile
import numpy as np
import pytest

from cryo_savanna import hand_runner as H
from cryo_savanna import runner_common as RC
from cryo_savanna.env.relion_env import RelionEnv
from cryo_savanna.jobdefs import hand_jobs
from cryo_savanna.jobdefs.model import JobDefs
from cryo_savanna.jobdefs.pytom_jobs import decode
from cryo_savanna.results import hand as HR
from tests.relion_geometry import NX, relion_depth

ENV = RelionEnv({})
PX = 2.0


# ---------------------------------------------------------------------------- RELION's geometry

# relion_geometry.py: RELION's projection, independently (also imported by the fake CTFFIND)


def test_depth_is_relions():
    rng = random.Random(3)
    for _ in range(300):
        xt, yt, zr = rng.uniform(-5, 5), rng.uniform(-65, 65), rng.uniform(-180, 180)
        xs, ys, px = rng.uniform(-400, 400), rng.uniform(-400, 400), rng.uniform(0.8, 4)
        plane = (rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4))
        u, v = rng.uniform(0, NX), rng.uniform(0, NX)
        u0, v0 = H.projected_centre(NX, NX, xs, ys, px)
        mine = H.depth(H.rotation(xt, yt, zr), u - u0, v - v0, *plane)
        assert mine == pytest.approx(relion_depth(xt, yt, zr, xs, ys, px, u, v, plane), rel=1e-7, abs=1e-6)


def test_depth_sign_at_a_positive_tilt():
    """RELION's Ry has +sin in row 0, column 2: tilted by +30° about y, the plane's points to the right of
    the axis (q_x > 0) have a smaller z."""
    assert H.depth(H.rotation(0, 30, 0), 100.0, 0.0) == pytest.approx(-100 * np.tan(np.radians(30)))
    assert H.depth(H.rotation(0, 30, 0), 0.0, 100.0) == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------- the fit on its own

def _points(hand, slope=1.0, plane=(0.0, 0.0), noise=20.0, zrot=85.0, seed=1):
    rng = random.Random(seed)
    out = []
    for i, tilt in enumerate(range(-60, 61, 6)):
        if abs(tilt) < 15:
            continue
        R = H.rotation(0.5, tilt + 0.3, zrot)
        base = 30000 + 100 * i
        for qx in (-400, -200, 0, 200, 400):
            for qy in (-400, -200, 0, 200, 400):
                d = H.depth(R, qx, qy, *plane)
                out.append({"tilt": i, "R": R, "qx": qx, "qy": qy,
                            "defocus": base + hand * PX * slope * d + rng.gauss(0, noise)})
    return out


@pytest.mark.parametrize("hand", [1, -1])
def test_fit_finds_the_hand(hand):
    r = H.fit_hand(_points(hand), PX, 1.0, slant=False)
    assert r["estimate"] == hand and r["ratio"] == pytest.approx(hand, abs=0.05)
    assert r["agree"] == r["tilts"] and r["note"] == ""


def test_fit_finds_the_hand_of_a_slanted_specimen():
    pts = _points(-1, plane=(0.2, -0.1))
    r = H.fit_hand(pts, PX, 1.0, slant=True)
    assert r["estimate"] == -1 and r["ratio"] == pytest.approx(-1, abs=0.05)
    assert r["slant_x"] == pytest.approx(np.degrees(np.arctan(-0.2)), abs=0.5)
    assert r["slant_y"] == pytest.approx(np.degrees(np.arctan(0.1)), abs=0.5)


def test_fit_uses_the_defocus_slope_and_drops_outliers():
    pts = _points(1, slope=1.3)
    for p in pts[::17]:
        p["defocus"] += 20000  # bad fits
    r = H.fit_hand(pts, PX, 1.3, slant=False)
    assert r["estimate"] == 1 and r["ratio"] == pytest.approx(1, abs=0.05)
    assert r["patches"] == len(pts) - len(pts[::17]) and not all(r["used"])


def test_fit_is_unclear_without_a_signal():
    r = H.fit_hand(_points(0, noise=300), PX, 1.0, slant=True)
    assert r["estimate"] == 0 and r["note"]
    assert r["slant_x"] == r["slant_y"] == 0  # nothing to fit a slant to: the specimen stays flat
    r = H.fit_hand(_points(-1, noise=300), PX, 1.0, slant=True)  # a hand but no slant: none found
    assert r["estimate"] == -1 and r["slant_x"] == r["slant_y"] == 0
    r = H.fit_hand(_points(1, slope=4.0), PX, 1.0, slant=False)  # far from RELION's model
    assert r["estimate"] == 0 and "times as fast" in r["note"]


# ---------------------------------------------------------------------------- the job, with a fake CTFFIND

FAKE = """
    import json, os, struct, sys
    import numpy as np
    sys.path.insert(0, os.environ["FAKE_TESTS"])
    from relion_geometry import relion_depth
    answers = sys.stdin.read().splitlines()
    patch, diag, px = answers[0], answers[1], float(answers[2])
    dmin, dmax = float(answers[9]), float(answers[10])
    assert answers[12:16] == ["no", "no", "yes", answers[15]] and answers[16:] == ["no", "no", "no", "no"], answers
    open(os.environ["FAKE_LOG"], "a").write(os.path.basename(patch) + "\\n")
    name, tilt, k = os.path.basename(patch)[:-4].rsplit("_", 2)
    if os.environ.get("FAKE_FAIL") == name:
        sys.exit(1)
    h = open(patch, "rb").read(1024)
    nx, ny, nz, mode, x0, y0 = struct.unpack("<6i", h[:24])
    assert os.path.getsize(patch) == 1024 + nx * ny * 4 and mode == 2
    g = json.load(open(os.environ["FAKE_GEOM"]))[name][str(int(tilt) - 1)]
    u, v = x0 + (nx - 1) / 2.0, y0 + (ny - 1) / 2.0
    d = relion_depth(g["xtilt"], g["ytilt"], g["zrot"], g["xs"], g["ys"], px, u, v, g["plane"])
    rng = np.random.default_rng(int(tilt) * 100 + int(k))
    df = g["defocus"] + g["hand"] * px * g["slope"] * d + rng.normal(0, 15)
    assert dmin < df < dmax, (dmin, df, dmax)
    root = diag[:-4]
    with open(root + ".txt", "w") as fh:
        fh.write("# Output from CTFFIND version 4.1.14\\n# Columns: #1 - micrograph number; ...\\n")
        fh.write("%f %f %f %f %f %f %f\\n" % (1, df + 50, df - 50, 30.0, 0.0, 0.12, 9.5))
    open(root + "_avrot.txt", "w").write("x\\n")
    open(diag, "w").write("diag")
"""

TILTS = list(range(-54, 55, 6))


def _write_series(root, name, hand, plane=(0.0, 0.0), slope=1.0, aligned=True, geom=None):
    folder = root / "AlignTiltSeries/job005/tilt_series"
    folder.mkdir(parents=True, exist_ok=True)
    imgs = root / "MotionCorr/job002/frames"
    imgs.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    rows = []
    g = {}
    for i, tilt in enumerate(TILTS):
        img = imgs / f"{name}_{i:03d}.mrc"
        with mrcfile.new(img, overwrite=True) as m:
            m.set_data(rng.normal(size=(NX, NX)).astype(np.float16 if i == 0 else np.float32))
            m.voxel_size = PX
        xs, ys, zrot, ytilt = 30.0 + i, -20.0 + 2 * i, 84.5, tilt + 0.4
        defocus = 35000.0 + 150 * i
        g[str(i)] = {"xtilt": 0.2, "ytilt": ytilt, "zrot": zrot, "xs": xs, "ys": ys, "plane": list(plane),
                     "defocus": defocus, "hand": hand, "slope": slope}
        row = [f"MotionCorr/job002/frames/{name}_{i:03d}.mrc", str(tilt), str(defocus + 100), str(defocus - 100)]
        if aligned:
            row += ["0.2", str(ytilt), str(zrot), str(xs), str(ys)]
        rows.append(" ".join(row))
    cols = ["rlnMicrographName", "rlnTomoNominalStageTiltAngle", "rlnDefocusU", "rlnDefocusV"]
    if aligned:
        cols += ["rlnTomoXTilt", "rlnTomoYTilt", "rlnTomoZRot", "rlnTomoXShiftAngst", "rlnTomoYShiftAngst"]
    (folder / f"{name}.star").write_text(
        f"data_{name}\n\nloop_\n" + "".join(f"_{c} #{k + 1}\n" for k, c in enumerate(cols)) + "\n".join(rows) + "\n")
    if geom is not None:
        geom[name] = g


def _global(root, names, hands, slope=None):
    cols = ["rlnTomoName", "rlnTomoTiltSeriesStarFile", "rlnVoltage", "rlnSphericalAberration",
            "rlnAmplitudeContrast", "rlnTomoTiltSeriesPixelSize"] + (["rlnTomoHand"] if hands else []) \
        + (["rlnTomoDefocusSlope"] if slope else [])
    rows = []
    for k, n in enumerate(names):
        r = [n, f"AlignTiltSeries/job005/tilt_series/{n}.star", "300", "2.7", "0.07", str(PX)]
        r += [hands[k]] if hands else []
        r += [str(slope)] if slope else []
        rows.append(" ".join(r))
    star = root / "AlignTiltSeries/job005/aligned_tilt_series.star"
    star.write_text("data_global\n\nloop_\n" + "".join(f"_{c} #{k + 1}\n" for k, c in enumerate(cols))
                    + "\n".join(rows) + "\n")
    return "AlignTiltSeries/job005/aligned_tilt_series.star"


@pytest.fixture
def fake(tmp_path, monkeypatch):
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    exe = bin_dir / "ctffind"
    exe.write_text(f"#!{sys.executable}\n" + textwrap.dedent(FAKE))
    exe.chmod(0o755)
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    monkeypatch.setenv("FAKE_GEOM", str(tmp_path / "geom.json"))
    monkeypatch.setenv("FAKE_TESTS", os.path.dirname(os.path.abspath(__file__)))
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(root)
    return {"exe": str(exe), "log": tmp_path / "fake.log", "geom": tmp_path / "geom.json", "root": root}


def _run(fake, star, **kw):
    opts = {"in_tiltseries": star, "ctffind_exe": fake["exe"], "patch_size": "160", "patch_grid": "3", "box": "128",
            "skip_done": "Yes", "fit_slant": "Yes", "min_tilt": "15", "cuda_module": ""}
    opts.update(kw)
    job = fake["root"] / "External/job006"
    job.mkdir(parents=True, exist_ok=True)
    argv = ["hand", "--o", "External/job006/", "--in_mics", star, "--j", "3"]
    for k, v in opts.items():
        argv += [f"--{k}", v]
    rc = H.run(argv)
    return rc, job


def _rows(path, block="global"):
    return RC.read_star(str(path))[block].dicts()


def _fitted(fake):
    return fake["log"].read_text().splitlines() if fake["log"].exists() else []


def test_job_measures_the_hand(fake, capsys):
    geom = {}
    _write_series(fake["root"], "TS_01", 1, geom=geom)
    _write_series(fake["root"], "TS_02", -1, plane=(0.15, -0.1), slope=1.2, geom=geom)
    fake["geom"].write_text(json.dumps(geom))
    star = _global(fake["root"], ["TS_01", "TS_02"], ["-1", "-1"], slope=1.2)
    for row in geom["TS_01"].values():
        row["slope"] = 1.2
    fake["geom"].write_text(json.dumps(geom))
    rc, job = _run(fake, star, hand_mode="Each tilt series its own")  # an earlier job's option: ignored
    assert rc == 0, capsys.readouterr()
    tilts = sum(1 for t in TILTS if abs(t) >= 15)
    assert len(_fitted(fake)) == 2 * tilts * 9
    out = _rows(job / "aligned_tilt_series.star")
    assert [r["rlnTomoHand"] for r in out] == ["-1", "-1"]  # one each way: no majority, the input's
    assert [r["rlnTomoTiltSeriesStarFile"] for r in out] == \
        ["AlignTiltSeries/job005/tilt_series/TS_01.star", "AlignTiltSeries/job005/tilt_series/TS_02.star"]
    rows = {r["rlnTomoName"]: r for r in _rows(job / H.SUMMARY)}
    assert rows["TS_01"][H.COL_STATUS] == H.DIFFERS and rows["TS_02"][H.COL_STATUS] == H.SAME
    assert float(rows["TS_01"][H.COL_RATIO]) == pytest.approx(1, abs=0.05)
    assert float(rows["TS_02"][H.COL_RATIO]) == pytest.approx(-1, abs=0.05)
    assert float(rows["TS_02"][H.COL_SLANT_X]) == pytest.approx(np.degrees(np.arctan(-0.15)), abs=1)
    assert [rows[n][H.COL_WRITTEN] for n in ("TS_01", "TS_02")] == ["-1", "-1"]
    out = capsys.readouterr().out
    assert "do not all have the same hand (1 +1, 1 -1)" in out and "(a tie, 1 +1 and 1 -1)" in out
    assert len(_rows(job / H.SUMMARY, "TS_01")) == tilts * 9
    # only CTFFIND's results are kept
    left = os.listdir(job / H.PATCH_DIR / "TS_01")
    assert set(f.rsplit(".", 1)[1] for f in left) == {"txt", "json"}
    assert {r["rlnPipeLineNodeTypeLabel"] for r in _rows(job / RC.OUTPUT_NODES, "output_nodes")} == \
        {H.NODE_TILT_SERIES, H.NODE_SUMMARY}
    assert (job / RC.SUCCESS).exists()


def test_continue_fits_only_what_is_missing(fake, capsys):
    geom = {}
    _write_series(fake["root"], "TS_01", -1, geom=geom)
    fake["geom"].write_text(json.dumps(geom))
    star = _global(fake["root"], ["TS_01"], None)
    rc, job = _run(fake, star)
    assert rc == 0, capsys.readouterr()
    n = len(_fitted(fake))
    out = _rows(job / "aligned_tilt_series.star")
    assert out[0]["rlnTomoHand"] == "-1"
    assert _rows(job / H.SUMMARY)[0][H.COL_STATUS] == H.SET
    os.remove(sorted((job / H.PATCH_DIR / "TS_01").glob("*.txt"))[0])
    rc, job = _run(fake, star)
    assert rc == 0 and len(_fitted(fake)) == n + 1
    rc, job = _run(fake, star, res_max="9")  # another CTFFIND setting: all of it again
    assert rc == 0 and len(_fitted(fake)) == 2 * n + 1


def test_unclear_and_unselected_tilt_series_get_the_majority(fake, capsys):
    geom = {}
    _write_series(fake["root"], "TS_01", 0, geom=geom)  # no signal
    _write_series(fake["root"], "TS_02", 1, geom=geom)
    _write_series(fake["root"], "TS_03", 1, geom=geom)
    fake["geom"].write_text(json.dumps(geom))
    star = _global(fake["root"], ["TS_01", "TS_02", "TS_03"], ["1", "-1", "-1"])
    rc, job = _run(fake, star, tomo_names="TS_01 TS_02", min_tilt="40")  # one clear: not a majority
    assert rc == 0, capsys.readouterr()
    assert [r["rlnTomoHand"] for r in _rows(job / "aligned_tilt_series.star")] == ["1", "-1", "-1"]
    rows = _rows(job / H.SUMMARY)
    assert [r["rlnTomoName"] for r in rows] == ["TS_01", "TS_02"]
    assert rows[0][H.COL_STATUS] == H.UNCLEAR and rows[0][H.COL_ESTIMATE] == "0"
    assert "more tilt series in Only these tilt series (now 2 of 3)" in capsys.readouterr().out
    rc, job = _run(fake, star, min_tilt="40")  # all three: two clear +1, for all of them
    assert rc == 0
    assert [r["rlnTomoHand"] for r in _rows(job / "aligned_tilt_series.star")] == ["1", "1", "1"]


def test_the_hand_goes_into_related_sets(fake, capsys):
    """The other tilt-series sets of the input's job (a tomograms.star beside the aligned set) get the hand
    too; the tilt series' own STAR files stay the input's, and the input's files are not changed."""
    geom = {}
    for n in ("TS_01", "TS_02", "TS_03"):
        _write_series(fake["root"], n, 1, geom=geom)
    fake["geom"].write_text(json.dumps(geom))
    star = _global(fake["root"], ["TS_01", "TS_02", "TS_03"], ["-1", "-1", "-1"])
    folder = fake["root"] / "AlignTiltSeries/job005"
    aligned = (folder / "aligned_tilt_series.star").read_text()
    # the same job's tomograms (TS_01, TS_02 and one the input does not have), and a STAR file that is no set
    lines = aligned.splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.startswith("_rlnTomoHand"))
    tomo = lines[:k + 1] + ["_rlnTomoReconstructedTomogram #%d" % (k + 2)]
    tomo += [ln + " AlignTiltSeries/job005/tomograms/%s.mrc" % ln.split()[0] for ln in lines[k + 1:k + 3]]
    tomo += ["TS_09 AlignTiltSeries/job005/tilt_series/TS_09.star 300 2.7 0.07 %s 1 AlignTiltSeries/x.mrc" % PX]
    (folder / "tomograms.star").write_text("\n".join(tomo) + "\n")
    (folder / "TS_09.star").write_text("data_TS_09\n\nloop_\n_rlnMicrographName #1\nx.mrc\n")
    ts_dir = folder / "tilt_series"
    before = {p.name: p.read_text() for p in ts_dir.iterdir()}
    rc, job = _run(fake, star, min_tilt="40")
    assert rc == 0, capsys.readouterr()
    out = _rows(job / "aligned_tilt_series.star")
    assert [r["rlnTomoHand"] for r in out] == ["1", "1", "1"]
    assert [r["rlnTomoTiltSeriesStarFile"] for r in out] == \
        [f"AlignTiltSeries/job005/tilt_series/TS_0{i}.star" for i in (1, 2, 3)]
    tomos = _rows(job / "tomograms.star")
    assert [(r["rlnTomoName"], r["rlnTomoHand"], r["rlnTomoTiltSeriesStarFile"]) for r in tomos] == [
        ("TS_01", "1", "AlignTiltSeries/job005/tilt_series/TS_01.star"),
        ("TS_02", "1", "AlignTiltSeries/job005/tilt_series/TS_02.star"),
        ("TS_09", "1", "AlignTiltSeries/job005/tilt_series/TS_09.star")]  # not in the input: its own hand
    assert tomos[0]["rlnTomoReconstructedTomogram"] == "AlignTiltSeries/job005/tomograms/TS_01.mrc"
    assert not (job / "TS_09.star").exists() and not (job / "tilt_series").exists()
    nodes = _rows(job / RC.OUTPUT_NODES, "output_nodes")
    assert [r["rlnPipeLineNodeName"] for r in nodes] == ["External/job006/aligned_tilt_series.star",
                                                          "External/job006/tomograms.star",
                                                          "External/job006/" + H.SUMMARY]
    # the input's files are as they were
    assert {p.name: p.read_text() for p in ts_dir.iterdir()} == before
    assert (folder / "aligned_tilt_series.star").read_text() == aligned
    assert "also tomograms.star" in capsys.readouterr().out


def test_all_tilt_series_get_the_hand_most_have(fake, capsys):
    geom = {}
    hands = {"TS_01": 1, "TS_02": 1, "TS_03": -1, "TS_04": 0, "TS_05": 1}  # TS_04: no signal
    for n, h in hands.items():
        _write_series(fake["root"], n, h, geom=geom)
    fake["geom"].write_text(json.dumps(geom))
    star = _global(fake["root"], list(hands), ["-1", "-1", "-1", "-1", "-1"])
    rc, job = _run(fake, star, tomo_names="TS_01 TS_02 TS_03 TS_04", min_tilt="40")  # TS_05 not measured
    assert rc == 0, capsys.readouterr()
    out = capsys.readouterr().out
    assert [r["rlnTomoHand"] for r in _rows(job / "aligned_tilt_series.star")] == ["1"] * 5
    rows = {r["rlnTomoName"]: r for r in _rows(job / H.SUMMARY)}
    assert [rows[n][H.COL_ESTIMATE] for n in ("TS_01", "TS_02", "TS_03", "TS_04")] == ["1", "1", "-1", "0"]
    assert {r[H.COL_WRITTEN] for r in rows.values()} == {"1"}
    assert "rlnTomoHand +1 for all 5 tilt series of the set: the hand of 2 of the 3 with a clear estimate" in out
    assert "(2 +1, 1 -1)" in out and "odd ones out: TS_03" in out
    # a few of them, spread over the set: TS_01, TS_03, TS_05
    rc, job = _run(fake, star, n_fit="3", min_tilt="40")
    assert rc == 0
    out = capsys.readouterr().out
    assert "measuring 3 of the 5 tilt series: TS_01 TS_03 TS_05" in out
    assert [r["rlnTomoName"] for r in _rows(job / H.SUMMARY)] == ["TS_01", "TS_03", "TS_05"]
    assert [r["rlnTomoHand"] for r in _rows(job / "aligned_tilt_series.star")] == ["1"] * 5


def test_without_a_majority_the_input_stays(fake, capsys):
    geom = {}
    hands = {"TS_01": 1, "TS_02": 0, "TS_03": -1}  # TS_02: no signal
    for n, h in hands.items():
        _write_series(fake["root"], n, h, geom=geom)
    fake["geom"].write_text(json.dumps(geom))
    star = _global(fake["root"], list(hands), ["1", "1", "-1"])
    rc, job = _run(fake, star, n_fit="2", min_tilt="40")  # TS_01 and TS_03: a tie
    assert rc == 0, capsys.readouterr()
    out = capsys.readouterr().out
    assert "no hand most measured tilt series share (a tie, 1 +1 and 1 -1): rlnTomoHand left as in the input" in out
    assert "continue) with more Tilt series to fit (now 2 of 3; 0: all of them)" in out
    assert [r["rlnTomoHand"] for r in _rows(job / "aligned_tilt_series.star")] == ["1", "1", "-1"]
    assert [r[H.COL_WRITTEN] for r in _rows(job / H.SUMMARY)] == ["1", "-1"]
    n = len(_fitted(fake))
    rc, job = _run(fake, star, n_fit="0", min_tilt="40")  # all of them: only TS_02 is new, and unclear
    assert rc == 0
    fitted = _fitted(fake)[n:]
    assert fitted and all(f.startswith("TS_02_") for f in fitted)
    out = capsys.readouterr().out
    assert "a tie, 1 +1 and 1 -1" in out and "all 3 tilt series were measured" in out
    assert [r["rlnTomoHand"] for r in _rows(job / "aligned_tilt_series.star")] == ["1", "1", "-1"]


def test_patches_tile_the_image():
    assert H.patch_layout({}, 4096, 4096) == (1024, (4, 4))
    assert H.patch_layout({}, 5760, 4092) == (1023, (5, 4))  # the longer side: as many as fit
    assert H.patch_layout({}, 4092, 5760) == (1023, (4, 5))
    assert H.patch_layout({}, 2048, 2048) == (512, (4, 4))  # binned: the same patches, in Å
    assert H.patch_layout({"patch_grid": "5"}, 4096, 4096) == (819, (5, 5))
    assert H.patch_layout({"patch_size": "1500"}, 4096, 5760) == (1500, (4, 4))  # overlapping, as asked
    assert H.patch_layout({"patch_size": "9000"}, 4096, 5760) == (4096, (4, 4))  # at most the shorter side
    assert H._starts(4096, 1024, 4) == [0, 1024, 2048, 3072]
    assert H._starts(5760, 1023, 5) == [0, 1184, 2368, 3553, 4737]
    with pytest.raises(H.Usage):
        H.patch_layout({"patch_grid": "1"}, 4096, 4096)
    ts = {"size": 301}
    assert H.box({}, ts) == 300 and H.box({"box": "256"}, ts) == 256 and H.box({}) == 512


def test_a_majority_needs_two_of_one_sign():
    def res(*hands):
        return {"TS_%02d" % i: {"estimate": h} for i, h in enumerate(hands)}
    assert H.majority(res(1, 0, 0)) == (0, 1, 0)
    assert H.majority(res(1, 1, 0)) == (1, 2, 0)
    assert H.majority(res(-1, -1, 1)) == (-1, 1, 2)
    assert H.majority(res(1, 1, -1, -1)) == (0, 2, 2)
    assert H.no_majority(1, 0) == "1 +1 and 0 -1: at least 2 of one sign are needed"
    assert H.no_majority(2, 2) == "a tie, 2 +1 and 2 -1" and H.no_majority(0, 0) == "no clear estimate"


def test_patches_from_the_image_size(fake, capsys):
    geom = {}
    _write_series(fake["root"], "TS_01", 1, geom=geom)
    fake["geom"].write_text(json.dumps(geom))
    star = _global(fake["root"], ["TS_01"], None)
    rc, job = _run(fake, star, patch_size="", patch_grid="", box="512", min_tilt="40")
    assert rc == 0, capsys.readouterr()
    out = capsys.readouterr().out
    tilts = sum(1 for t in TILTS if abs(t) >= 40)
    assert "4 × 4 patches of 128 px each (CTFFIND box 128), %d in all" % (16 * tilts) in out
    assert len(_fitted(fake)) == 16 * tilts
    # one tilt series with a clear hand is not a majority: the input stays, and the job says so
    assert "1 +1 and 0 -1: at least 2 of one sign are needed" in out
    assert "a set of 1 tilt series cannot have a majority" in out
    assert _rows(job / H.SUMMARY)[0][H.COL_ESTIMATE] == "1"
    assert _rows(job / "aligned_tilt_series.star")[0]["rlnTomoHand"] == "-1"  # none in the input: RELION's
    rc, job = _run(fake, star, patch_size="", patch_grid="5", min_tilt="40")
    assert rc == 1 and "patches of 102 px" in capsys.readouterr().err


def test_tilt_series_spread_over_the_set():
    rows = list(range(10))
    assert H.spread(rows, 5) == [0, 2, 4, 6, 9]
    assert H.spread(rows, 2) == [0, 9] and H.spread(rows, 1) == [0] and H.spread(rows, 3) == [0, 4, 9]
    assert H.spread(rows, 0) == rows and H.spread(rows, 12) == rows
    for m in (5, 17, 40):
        order = H.spread_order(m)
        assert sorted(order) == list(range(m))  # each once
        for k in range(1, m):  # more tilt series keep those of fewer
            assert set(H.spread(list(range(m)), k)) <= set(H.spread(list(range(m)), k + 1))
    assert H.n_fit({}) == H.DEFAULT_N_FIT == 5 and H.n_fit({"n_fit": "0"}) == 0
    with pytest.raises(H.Usage):
        H.n_fit({"n_fit": "-2"})


def test_failures_and_errors(fake, capsys, monkeypatch):
    geom = {}
    _write_series(fake["root"], "TS_01", 1, geom=geom)
    _write_series(fake["root"], "TS_02", 1, geom=geom, aligned=False)
    fake["geom"].write_text(json.dumps(geom))
    star = _global(fake["root"], ["TS_01", "TS_02"], ["-1", "-1"])
    rc, job = _run(fake, star)
    assert rc == 1 and "the tilt series is not aligned" in capsys.readouterr().err
    assert not _fitted(fake)  # nothing ran
    rc, job = _run(fake, star, tomo_names="TS_01", ctffind_exe="/nowhere/ctffind")
    assert rc == 1 and "CTFFIND not found" in capsys.readouterr().err
    monkeypatch.setenv("FAKE_FAIL", "TS_01")
    rc, job = _run(fake, star, tomo_names="TS_01")
    assert rc == 0
    captured = capsys.readouterr()
    assert "CTFFIND failed on" in captured.out
    assert _rows(job / H.SUMMARY)[0][H.COL_STATUS] == H.FAILED
    assert _rows(job / "aligned_tilt_series.star")[0]["rlnTomoHand"] == "-1"
    assert any(f.endswith(".log") for f in os.listdir(job / H.PATCH_DIR / "TS_01"))  # the logs of failures stay


def test_the_summary_follows_ctffind(fake, capsys, monkeypatch):
    geom = {}
    _write_series(fake["root"], "TS_01", -1, geom=geom)
    _write_series(fake["root"], "TS_02", -1, geom=geom)
    fake["geom"].write_text(json.dumps(geom))
    star = _global(fake["root"], ["TS_01", "TS_02"], None)
    seen = []
    write = H.write_summary

    def spy(job_dir, rows, results, patch_rows, written, final, common):
        write(job_dir, rows, results, patch_rows, written, final, common)
        seen.append((final, [results[n]["status"] for n in ("TS_01", "TS_02")],
                     sum(r["fitted"] for r in results.values())))

    monkeypatch.setattr(H, "write_summary", spy)
    monkeypatch.setattr(H, "LIVE_EVERY", 0.0)
    rc, job = _run(fake, star, min_tilt="40")
    assert rc == 0, capsys.readouterr()
    tilts = sum(1 for t in TILTS if abs(t) >= 40)
    assert seen[0] == (False, [H.WAITING, H.WAITING], 0)  # before CTFFIND
    assert [x[2] for x in seen[1:-1]] == [9 * k for k in range(1, 2 * tilts + 1)]  # after each tilt
    assert any(x[1] == [H.SET, H.WAITING] for x in seen)  # one tilt series known, the other not started
    assert seen[-1] == (True, [H.SET, H.SET], 2 * 9 * tilts)
    s = HR.read_hand(fake["root"], "External/job006/" + H.SUMMARY)
    assert s.final and s.common == -1 and s.names == ["TS_01", "TS_02"]
    pts = s.patches["TS_01"]
    assert len(pts.depth) == 9 * tilts and pts.used.all()
    angles, slopes = pts.tilt_slopes()
    assert len(angles) == tilts and np.allclose(slopes, -1, atol=0.15)  # Å of defocus per Å of depth


def test_view(fake, capsys, qtbot):
    from cryo_savanna.results import registry as R
    from cryo_savanna.viewers.hand_view import MINUS, HandView
    geom = {}
    _write_series(fake["root"], "TS_01", -1, geom=geom)
    _write_series(fake["root"], "TS_02", 0, geom=geom)  # no signal
    fake["geom"].write_text(json.dumps(geom))
    star = _global(fake["root"], ["TS_01", "TS_02"], None)
    job = "External/job006/"
    (fake["root"] / job).mkdir(parents=True)
    ctx = R.JobContext(fake["root"], job, "relion.external", "Running", [],
                       {"fn_exe": hand_jobs.runner_command(), "other_args": ""})
    assert [v.title for v in R.views_for(ctx)][0] == "Handedness"
    v = HandView(fake["root"], job)
    qtbot.addWidget(v)
    assert "Waiting for the job" in v.info.text()
    rc, _ = _run(fake, star, min_tilt="40")
    assert rc == 0, capsys.readouterr()
    v.refresh()
    qtbot.waitUntil(lambda: v.summary is not None, timeout=10000)
    assert v.table.rowCount() == 2 and v.current == "TS_01"
    assert v.table.item(0, 2).text() == "-1" and v.table.item(1, 1).text() == H.UNCLEAR
    assert v.info.text().startswith("Done. 0 tilt series +1, 1 −1, 1 without a clear estimate")
    assert len(v.depth_plot.listDataItems()) == 4  # the patches, the fit and the two hands
    assert len(v.all_points.data) == 2 and v.all_points.data[0]["brush"].color().getRgb()[:3] == MINUS
    v.table.selectRow(1)
    assert v.current == "TS_02" and "does not follow depth" in v.note.text()
    # the names under the slopes of all tilt series: vertical, shortened when long
    axis = v.names_axis
    assert axis.names == [(1.0, "TS_01"), (2.0, "TS_02")] and axis.style["showValues"] is False
    long_name = "grid3_lamella01_position_042_ts_007_" * 3
    axis.set_names([(1.0, long_name)])
    assert "…" in axis.names[0][1] and len(axis.names[0][1]) < len(long_name)


# ---------------------------------------------------------------------------- the form

def test_form_and_kind():
    catalog = hand_jobs.HandCatalog(JobDefs.load(), ENV)
    variant = catalog.variant()
    values = variant.default_values(ENV)
    values["in_tiltseries"] = "External/job005/aligned_tilt_series.star"
    js = variant.make_jobstar(values, False, "External/job006/", None)
    assert js.options["fn_exe"] == "python3 .cryo-savanna/hand_runner.py hand"
    assert hand_jobs.hand_kind_of(js) == "hand"
    assert hand_jobs.hand_main_input(js) == "External/job005/aligned_tilt_series.star"
    own, _ = decode(js.options["other_args"])
    assert own["patch_size"] == "" and own["patch_grid"] == "4" and own["min_tilt"] == "15"
    assert "hand_mode" not in own and "hand_mode" not in variant.options  # one hand for all, no choice
    assert all(g.controller != "hand_mode" for g in variant.groups.values())
    assert own["n_fit"] == "5"
    assert hand_jobs.hand_kind("python3 .cryo-savanna/aretomo_runner.py align") is None
