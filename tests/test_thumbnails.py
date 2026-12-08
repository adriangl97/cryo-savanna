# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Thumbnails on the job tree's cards: what each job shows (results/thumbnails.py), the worker that makes them
(ui/thumbnail_worker.py), the cards that paint them (ui/job_graph.py, ui/card_thumbnail.py) and the preference."""

import shutil

import numpy as np

from cryo_savanna.images.cache import ThumbCache
from cryo_savanna.project.jobstar import JobStar
from cryo_savanna.project.snapshot import ProjectLoader
from cryo_savanna.project.star import read_star, write_star
from cryo_savanna.results import thumbnails as T
from cryo_savanna.results.registry import context_for


def thumbs(project, jobs=None):
    snap = ProjectLoader(project).refresh(force=True)
    m = T.Maker(project)
    out = {}
    for name, info in snap.jobs.items():
        if jobs is not None and name not in jobs:
            continue
        ctx = context_for(project, info, snap.pipeline, JobStar.read(project / name / "job.star").options)
        out[name] = m.make(ctx, info.program)
    return out


def kinds(t):
    if t is None:
        return None
    return ["plot" if p.is_plot else ("rgb" if p.image.ndim == 3 else "img") +
            ("+marks" if p.marks is not None and len(p.marks) else "") + ("+lines" if p.lines else "") +
            ("+dim" if p.dim else "") for p in t.panels]


# ---------------------------------------------------------------------------- which jobs

def test_which_jobs_have_room():
    mics = [("Import/job001/micrographs.star", "MicrographGroupMetadata.star.relion")]
    movies = [("Import/job001/movies.star", "MicrographMovieGroupMetadata.star.relion")]
    assert T.has_thumbnail("relion.import", "", mics) and not T.has_thumbnail("relion.import", "", movies)
    assert T.has_thumbnail("relion.class2d", "", []) and not T.has_thumbnail("relion.class2d", "", [], "Scheduled")
    assert not T.has_thumbnail("relion.importtomo", "", []) and not T.has_thumbnail("relion.ctfrefinetomo", "", [])
    classes = [("Select/job007/class_averages.star", "ProcessData.star")]
    assert T.has_thumbnail("relion.select", "", classes) and not T.has_thumbnail("relion.select", "", [])
    # External jobs: by family (from the program title), the others by their outputs
    assert T.has_thumbnail("relion.external", "pytom template matching", [])
    assert T.has_thumbnail("relion.external", "miss-alignment training", [])
    assert not T.has_thumbnail("relion.external", "miss-alignment inference", [])
    assert not T.has_thumbnail("relion.external", "Select tomograms", [])
    assert not T.has_thumbnail("relion.external", "Split off zero-weight particles", [])
    a_map = [("External/job020/flipped.mrc", "DensityMap.mrc")]
    assert T.has_thumbnail("relion.external", "relion_image_handler", a_map)
    assert not T.has_thumbnail("relion.external", "my_script.sh", [("External/job020/x.star", "ProcessData.star")])


# ---------------------------------------------------------------------------- what they show

def test_spa_jobs(spa_project):
    got = {n: kinds(t) for n, t in thumbs(spa_project).items()}
    assert got["Import/job001/"] is None  # movies
    assert got["MotionCorr/job002/"] == ["img"]
    assert got["CtfFind/job003/"] == ["img"]
    assert got["AutoPick/job004/"] == ["img+marks"]
    assert got["Extract/job005/"] == ["img"] * T.STRIP
    assert got["Class2D/job006/"] == ["img"] * T.MAX_PANELS
    assert got["Select/job007/"] == ["img"] * 5
    assert got["Class3D/job009/"] == ["img"] * 4
    assert got["Refine3D/job011/"] == ["img"] * 3
    assert got["MaskCreate/job012/"] == ["rgb"] * 3
    assert got["PostProcess/job013/"] == ["plot"]
    assert got["CtfRefine/job014/"] and all(k == "img" for k in got["CtfRefine/job014/"])
    assert got["Select/job010/"] is None  # a particle subset: nothing


def test_classes_most_populated_first(spa_project):
    from cryo_savanna.images.mrc import read_images
    from cryo_savanna.results.classes import iterations, read_model_classes
    t = thumbs(spa_project, ["Class2D/job006/"])["Class2D/job006/"]
    job = spa_project / "Class2D/job006"
    model = str(iterations(job)[-1][1].relative_to(spa_project))
    best = max(read_model_classes(spa_project, model).classes, key=lambda c: c.distribution or 0)
    img = read_images(best.ref.path, [best.ref.index])[best.ref.index]
    assert np.array_equal(t.panels[0].image, T.gray(T.downsample(img, T.SIZE)[0]))


def test_postprocess_shows_the_fsc_and_resolution(spa_project):
    p = thumbs(spa_project, ["PostProcess/job013/"])["PostProcess/job013/"].panels[0]
    assert p.hline == 0.143 and p.text.endswith("Å") and len(p.curves[0]) > 5


def test_tomo_jobs(tomo_project):
    got = {n: kinds(t) for n, t in thumbs(tomo_project).items()}
    assert got["Import/job001/"] is None
    assert got["MotionCorr/job002/"] == ["img"] and got["CtfFind/job003/"] == ["img"]
    assert got["AlignTiltSeries/job005/"] == ["img"]
    assert got["Tomograms/job006/"] == ["img"] and got["Denoise/job007/"] == ["img"]
    assert got["Picks/job008/"] == ["img+marks"]
    assert got["Reconstruct/job010/"] == ["img"] * 3
    assert got["PostProcess/job013/"] == ["plot"]
    assert got["CtfRefine/job014/"] is None  # tomography CtfRefine: nothing


def test_excluded_tilts_are_dimmed(tomo_project, tmp_path):
    project = tmp_path / "tomo"
    shutil.copytree(tomo_project, project, symlinks=True)
    job = "ExcludeTiltImages/job004/"
    star = project / job / "tilt_series" / "TS_01.star"
    blocks = read_star(star)
    b = next(b for b in blocks.values() if b.is_loop)
    angles = [float(v) for v in b.column("rlnTomoNominalStageTiltAngle")]
    b.rows.pop(int(np.argmin(angles)))  # the most negative tilt: the strip's first
    write_star(star, blocks.values())
    t = thumbs(project, [job])[job]
    assert kinds(t)[0] == "img+dim" and all(k == "img" for k in kinds(t)[1:])


def test_other_jobs_from_their_first_output(spa_project):
    from cryo_savanna.results.registry import JobContext
    ctx = JobContext(spa_project, "External/job099/", "relion.external", "Succeeded",
                     [("Refine3D/job011/run_class001.mrc", "DensityMap.mrc")], {"fn_exe": "/opt/x.sh"})
    t = T.Maker(spa_project).make(ctx, "x.sh")
    assert kinds(t) == ["img"]


def test_missalign_losses_and_helpers(tmp_path):
    from cryo_savanna import missalign_runner as A
    from cryo_savanna.project.star import StarBlock
    from cryo_savanna.results.registry import JobContext
    job = "External/job030/"
    (tmp_path / job).mkdir(parents=True)
    rows = [[str(i), name, str(1.0 / i + k)] for i in (1, 2, 3) for k, name in enumerate(("TS_01", "TS_02"))]
    write_star(tmp_path / job / A.SUMMARY, [StarBlock("losses", [A.COL_ITER, "rlnTomoName", A.COL_LOSS], rows)])
    ctx = JobContext(tmp_path, job, "relion.external", "Succeeded", [], {})
    p = T._missalign(T.Maker(tmp_path), ctx, "train")[0]
    assert np.allclose(p.curves[0], [[1, 1.5], [2, 1.0], [3, 1 / 3 + 0.5]])
    assert T._missalign(T.Maker(tmp_path), ctx, "infer") == []
    h = T.histogram(np.array([1.0, 2.0, 2.5, np.nan]))
    assert h.style == "bars" and h.curves[0][:, 1].sum() == 3
    lines = T._polylines(np.array([0, 1, np.nan, 5, 6, 7.0]), np.array([0, 1, np.nan, 5, 6, 7.0]))
    assert [len(x) for x in lines] == [2, 3]


def test_saved_thumbnails_read_back(spa_project, tmp_path):
    t = thumbs(spa_project, ["AutoPick/job004/"])["AutoPick/job004/"]
    t.panels.append(T.Panel(curves=[np.array([[0.0, 1.0], [1.0, 2.0]])], style="bars", hline=0.5, text="x"))
    T.to_npz(t, tmp_path / "a.npz")
    back = T.from_npz(tmp_path / "a.npz")
    assert back is not None and back.digest == T.Thumbnail(t.panels).digest
    assert T.from_npz(tmp_path / "missing.npz") is None


# ---------------------------------------------------------------------------- the worker

def test_worker_makes_them_once_and_keeps_them_on_disk(spa_project, tmp_path, monkeypatch):
    from cryo_savanna.ui.thumbnail_worker import ThumbnailWorker
    snap = ProjectLoader(spa_project).refresh(force=True)
    cache = ThumbCache(spa_project, root=tmp_path / "cache")
    w = ThumbnailWorker(spa_project, cache)
    got: dict = {}
    w.ready.connect(lambda _project, batch: got.update(batch))
    w.update(snap, 0)
    assert got["Class2D/job006/"] is not None and "Import/job001/" not in got
    assert "Class2D/job018/" not in got  # aborted: no room
    got.clear()
    w.update(snap, 0)
    assert got == {}  # nothing changed: nothing made again
    # a new session: the finished jobs' thumbnails (and that some have none) come from disk, without reading the
    # project; the running jobs' are made again
    def make(self, ctx, program=""):
        assert ctx.status == "Running", f"{ctx.name} read again"
    monkeypatch.setattr(T.Maker, "make", make)
    w2 = ThumbnailWorker(spa_project, cache)
    w2.ready.connect(lambda _project, batch: got.update(batch))
    w2.update(snap, 0)
    assert got["Class2D/job006/"] is not None


# ---------------------------------------------------------------------------- the cards

def test_cards_with_thumbnails(qtbot, spa_project, tmp_path):
    from qtpy.QtCore import QSettings

    from cryo_savanna.ui.job_graph import THUMB_H
    from cryo_savanna.ui.main_window import MainWindow
    s = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    s.setValue("thumbnails", "off")
    w = MainWindow(spa_project, poll_s=1000.0, settings=s)
    qtbot.addWidget(w)
    w.load_now()
    g = w.graph
    plain = g.nodes["Class2D/job006/"].h
    assert not g.thumbnails_on and w._thumb_worker is None
    w.load_thumbnails_now()  # (shown all the same)
    card = g.nodes["Class2D/job006/"]
    assert g.thumbnails_on and card.thumb_room and card.h == plain + THUMB_H + 4
    assert card.thumbnail is not None and len(card._thumb_images) == T.MAX_PANELS
    assert not g.nodes["Class2D/job018/"].thumb_room  # aborted
    w.resize(1200, 900)
    g.grab()  # painted without errors
    g.set_thumbnails_on(False)
    assert g.nodes["Class2D/job006/"].h == plain and not g.thumbnails


def test_layout_fits_three_panels():
    from qtpy.QtCore import QRectF

    from cryo_savanna.ui.card_thumbnail import layout
    img = T.Panel(np.zeros((10, 10), np.uint8))
    rects = layout(T.Thumbnail([img] * 6), QRectF(0, 0, 200, 70))
    assert len(rects) == 3 and all(r.right() <= 200.5 for _, r in rects)
    wide = layout(T.Thumbnail([img] * 6), QRectF(0, 0, 600, 70))
    assert len(wide) == 6 and wide[0][1].height() == 70


def test_preference(qtbot, tmp_path, monkeypatch):
    from qtpy.QtCore import QSettings
    from qtpy.QtGui import QGuiApplication

    from cryo_savanna.ui import preferences as P
    s = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    assert P.setting(s, "thumbnails") == "on" and P.thumbnails_on(s)
    s.setValue("thumbnails", "off")
    assert not P.thumbnails_on(s)
    monkeypatch.setattr(QGuiApplication, "platformName", staticmethod(lambda: "xcb"))
    for display, remote in (("localhost:10.0", True), (":0", False), ("unix:0", False),
                            ("/private/tmp/com.apple.launchd.x/org.xquartz:0", False)):
        monkeypatch.setenv("DISPLAY", display)
        assert P.remote_display() is remote, display
    monkeypatch.setenv("DISPLAY", "localhost:10.0")
    s.setValue("thumbnails", "auto")
    assert not P.thumbnails_on(s)
    s.setValue("thumbnails", "on")
    assert P.thumbnails_on(s)
