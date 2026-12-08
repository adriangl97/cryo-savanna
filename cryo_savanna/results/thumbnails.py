# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""The thumbnail of a job's card in the job tree (ui/job_graph.py): a row of small images or plots that tells at
a glance what the job made. Qt-free: made in a worker thread (ui/thumbnail_worker.py) and painted by the card.

What each job shows (chosen with the user, job by job):

=============================================  =================================================================
Import (micrographs)                           the first micrograph (movies: nothing)
Motion correction                              the newest corrected micrograph (tomography: the zero-tilt image of
                                               the newest tilt series)
CTF estimation                                 the newest power spectrum with CTFFIND's fit (tomography: of the
                                               newest tilt series' zero-tilt image)
Manual picking, Auto-picking                   the newest picked micrograph with its picks
Particle extraction, Particle subtraction,     a strip of a few particles
csparc2star
2D classification                              the most populated classes of the newest iteration
Subset selection                               the selected class averages, most populated first (other subsets:
                                               nothing)
3D classification, Initial model               the central XY slice of each class map, most populated first
3D auto-refine, Reconstruct particle (tomo)    central slices along the three axes of the map
Multi-body                                     the central XY slice of each body
Post-processing                                the corrected FSC, with the final resolution
Local resolution                               the central XY slice coloured by local resolution
Mask creation                                  central slices of the input map with the mask's outline
Bayesian polishing                             the newest micrograph with its particles' motion tracks
CTF refinement (SPA)                           the fitted aberration images, else a histogram of the defocus change
Exclude tilt images                            tilts of one series across the range, the excluded ones dimmed
Tilt-series alignment                          the zero-tilt image of the newest series
Reconstruct / Denoise tomograms, AreTomo3      the central XY slice of the newest tomogram
Pick tomograms                                 the newest tomogram's central slice with the picks near it
Extract subtomos                               a strip of the central slices of a few subtomograms
pytom                                          the tomogram's central slice with the extracted picks (no
                                               extraction: the central slice of the score map)
Tomogram masks                                 a tomogram's central slice with its mask's outline
MemBrain-seg                                   a tomogram's central slice with its membranes in colour
Defocus handedness                             the defocus change against depth of one tilt series, and its fit
miss-alignment (train)                         the training loss over the iterations
Any other job (CLI tools, plain External,      from its first output: a map's central XY slice, a micrograph set's
Join star files, ...)                          first micrograph, a tomogram set's newest tomogram
Tomography CtfRefine / Frame alignment,        nothing
Import tomo, Split particles, Select
tomograms, miss-alignment (infer)
=============================================  =================================================================

The files come from the job's result views (results/registry.py: views_for), so a card shows what its tabs
show. Images are read at most SIZE pixels on their longest side and kept in the thumbnail cache (images/cache.py;
on disk too, keyed by each file's stamp): a card's thumbnail is read again when its job changes, and its images
come from the cache unless their files changed.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cryo_savanna.images.cache import ThumbCache
from cryo_savanna.images.mrc import (
    ImageError,
    ImageRef,
    contrast_limits,
    downsample,
    header,
    read_image,
    read_images,
    to_uint8,
)
from cryo_savanna.project.star import StarError, loop_tokens
from cryo_savanna.project.summary import base_type
from cryo_savanna.results import registry as R
from cryo_savanna.results.tomo import columns_of

SIZE = 128  # longest side (px) of an image read for a card (drawn at about 70 px: twice that for HiDPI screens)
MAX_PANELS = 6  # a card shows as many as fit its width
STRIP = 4  # particles in a strip
FORMAT = 1  # of the thumbnails saved on disk (to_npz)

# the job types with a thumbnail (more come with their outputs: has_thumbnail)
_TYPES = {
    "relion.motioncorr", "relion.ctffind", "relion.manualpick", "relion.autopick", "relion.extract",
    "relion.class2d", "relion.class3d", "relion.initialmodel", "relion.refine3d", "relion.multibody",
    "relion.postprocess", "relion.localres", "relion.maskcreate", "relion.ctfrefine", "relion.subtract",
    "relion.excludetilts", "relion.aligntiltseries", "relion.reconstructtomograms", "relion.denoisetomo",
    "relion.picktomo", "relion.pseudosubtomo", "relion.reconstructparticletomo",
}
_NONE = {"relion.importtomo", "relion.ctfrefinetomo", "relion.framealigntomo"}
# the External families with a thumbnail, and the kinds of those that have one for some kinds only
_FAMILIES = {"pytom", "aretomo", "tomomask", "membrain", "hand", "missalign", "csparc"}
_FAMILY_KINDS = {"missalign": {"train"}}


@dataclass
class Panel:
    """One image or plot of a thumbnail. Image coordinates are in the image's pixels."""

    image: np.ndarray | None = None  # uint8 [h, w] grey or [h, w, 3] RGB
    marks: np.ndarray | None = None  # [n, 3] circles (x, y, radius)
    lines: list[np.ndarray] = field(default_factory=list)  # polylines, [k, 2] (x, y) each
    dim: bool = False  # faded (an excluded tilt)
    curves: list[np.ndarray] = field(default_factory=list)  # a plot: [k, 2] (x, y) per curve
    style: str = "line"  # how the curves are drawn: line, bars (x: bin edges, one more than y), dots
    hline: float | None = None  # a dashed level (FSC 0.143)
    text: str = ""  # a value drawn in a corner ("3.2 Å")

    @property
    def is_plot(self) -> bool:
        return self.image is None

    @property
    def aspect(self) -> float:
        """Width over height."""
        if self.image is None:
            return 1.6
        h, w = self.image.shape[:2]
        return w / h if h else 1.0


Panels = Sequence["Panel | None"]  # what a recipe gives: None for an image it did not find


@dataclass
class Thumbnail:
    panels: list[Panel]
    digest: str = ""  # the same pixels and plots: the same digest (a card is not painted again for nothing)

    def __post_init__(self) -> None:
        if not self.digest:
            h = hashlib.sha1()
            for p in self.panels:
                for a in (p.image, p.marks, *p.lines, *p.curves):
                    if a is not None:
                        h.update(np.ascontiguousarray(a).tobytes())
                        h.update(str(a.shape).encode())
                h.update(f"{p.dim}{p.style}{p.hline}{p.text}|".encode())
            self.digest = h.hexdigest()


# ---------------------------------------------------------------------------- which jobs

def has_thumbnail(type_label: str, program: str, outputs: list[tuple[str, str]], status: str = "") -> bool:
    """Whether a job's card has room for a thumbnail: by its type (External jobs: their family) and outputs.
    Scheduled jobs have none yet."""
    if status == "Scheduled":
        return False
    t = base_type(type_label)
    if t in _NONE:
        return False
    if t in _TYPES:
        return True
    if t == "relion.import":
        return any(nt.startswith("MicrographGroupMetadata") for _, nt in outputs)
    if t == "relion.select":
        return any(n.endswith("class_averages.star") for n, _ in outputs)
    if t == "relion.polish":
        return any(nt.startswith("ParticleGroupMetadata") for _, nt in outputs)
    if t == "relion.external":
        found = _family_of_title(program)
        if found is not None:
            name, kind = found
            return name in _FAMILIES and kind in _FAMILY_KINDS.get(name, {kind})
    return _first_output(outputs) is not None


def _family_of_title(program: str) -> tuple[str, str] | None:
    """(family, kind) of an External job's program title (JobInfo.program), else None (not one of cryo-savanna's
    families, or a CLI tool)."""
    from cryo_savanna.jobdefs.external_jobs import CLI, FAMILIES
    from cryo_savanna.jobdefs.pytom_jobs import OLD_EXTRACT_TITLE
    if program == OLD_EXTRACT_TITLE:
        return "pytom", "extract"
    for f in FAMILIES:
        if f.name == CLI:
            continue
        for kind, title in _titles(f.name).items():
            if title == program:
                return f.name, kind
    return None


def _titles(family: str) -> dict[str, str]:
    from importlib import import_module
    modules = {"pytom": "pytom_jobs", "aretomo": "aretomo_jobs", "tomomask": "tomomask_jobs", "split": "split_jobs",
               "membrain": "membrain_jobs", "csparc": "csparc_jobs", "hand": "hand_jobs", "missalign": "missalign_jobs",
               "tomoselect": "tomoselect_jobs"}
    name = modules.get(family)
    return dict(import_module(f"cryo_savanna.jobdefs.{name}").TITLES) if name else {}


def _first_output(outputs: list[tuple[str, str]]) -> tuple[str, str] | None:
    """The output an other job's thumbnail comes from: (node, what it is: map, micrographs or tomograms)."""
    for node, nt in outputs:
        kind = nt.split(".", 1)[0]
        if kind in ("DensityMap", "Mask3D", "Image3D") and node.endswith((".mrc", ".map")):
            return node, "map"
        if kind == "MicrographGroupMetadata":
            return node, "micrographs"
        if kind == "TomogramGroupMetadata" and node.endswith("tomograms.star"):
            return node, "tomograms"
    return None


# ---------------------------------------------------------------------------- making one

class Maker:
    """Thumbnails of one project's jobs. ``cache``: the window's thumbnail cache (images, on disk too)."""

    def __init__(self, project_dir: str | os.PathLike, cache: ThumbCache | None = None):
        self.project_dir = Path(project_dir)
        self.cache = cache

    def make(self, ctx: R.JobContext, program: str = "") -> Thumbnail | None:
        """The job's thumbnail, or None when it has nothing to show (yet). Raises OSError / ValueError for files
        that cannot be read (half-written: the caller tries again when the job changes)."""
        t = base_type(ctx.type_label)
        if t in _NONE:
            return None
        recipe = _RECIPES.get(t)
        panels: Panels = []
        if recipe is not None:
            panels = recipe(self, ctx)
        elif t == "relion.external":
            from cryo_savanna.jobdefs.external_jobs import kind_of_exe
            found = kind_of_exe(ctx.options.get("fn_exe", ""))
            fam = found[0].name if found is not None else ("pytom" if program == _old_title() else None)
            kind = found[1] if found is not None else "extract"
            family_recipe = _FAMILY_RECIPES.get(fam or "")
            if family_recipe is not None:
                panels = family_recipe(self, ctx, kind)
            elif fam is None or fam == "cli":
                panels = self.other(ctx)
        else:
            panels = self.other(ctx)
        shown = [p for p in panels if p is not None][:MAX_PANELS]
        return Thumbnail(shown) if shown else None

    # ------------------------------------------------------------------ reading
    def small(self, ref: ImageRef, disk: bool = True) -> np.ndarray:
        """An image (or a volume's central section) at most SIZE px, from the cache."""
        def make() -> np.ndarray:
            return np.nan_to_num(downsample(read_image(ref), SIZE)[0])
        return self.cache.get(ref, SIZE, make, disk=disk) if self.cache is not None else make()

    def volume_slices(self, path: str, axes: tuple[int, ...] = (0, 1, 2)) -> list[np.ndarray]:
        """Central slices of a map binned to at most SIZE (axis 0: XY, 1: XZ, 2: YZ), from the cache."""
        from cryo_savanna.images.volume import load_volume
        loaded: list[np.ndarray] = []

        def vol() -> np.ndarray:
            if not loaded:
                loaded.append(np.nan_to_num(load_volume(path, max_size=SIZE).data))
            return loaded[0]
        out = []
        for a in axes:
            def make(a: int = a) -> np.ndarray:
                v = vol()
                return np.ascontiguousarray(np.take(v, v.shape[a] // 2, axis=a))
            # a key of its own per axis (the index is only the cache's key: no such image in the file)
            ref = ImageRef(path, -1 - a)
            out.append(self.cache.get(ref, SIZE, make, disk=True) if self.cache is not None else make())
        return out

    def path(self, rel: str) -> str:
        return str(self.project_dir / rel)

    def exists(self, rel: str) -> bool:
        return bool(rel) and (self.project_dir / rel).is_file()

    # ------------------------------------------------------------------ building blocks
    def image(self, ref: ImageRef, **kw) -> Panel:
        return Panel(gray(self.small(ref)), **kw)

    def scale(self, ref: ImageRef, small: np.ndarray) -> float:
        """Image pixels per thumbnail pixel."""
        try:
            nx = header(ref.path).nx
        except (OSError, ImageError):
            return 1.0
        return nx / small.shape[1] if small.shape[1] else 1.0

    def particle_strip(self, star_rel: str) -> list[Panel]:
        """The first few particles of a particle file (its head only: a file of millions of particles is not read
        whole)."""
        names = _head_column(self.project_dir / star_rel, "particles", "rlnImageName", STRIP) or \
            _head_column(self.project_dir / star_rel, "", "rlnImageName", STRIP)
        refs = [ImageRef.parse(n).resolve(self.project_dir) for n in names]
        out = []
        by_file: dict[str, list[ImageRef]] = {}
        for r in refs:
            by_file.setdefault(r.path, []).append(r)
        for path, rs in by_file.items():
            if Path(path).suffix.lower() == ".mrcs" and all(r.index is not None for r in rs):
                imgs = read_images(path, [r.index for r in rs])
                out += [Panel(gray(downsample(imgs[r.index], SIZE)[0])) for r in rs if r.index in imgs]
            else:  # subtomograms (3D, or 2D stacks without an index): their central image
                out += [self.image(r) for r in rs]
        return out

    def classes(self, classes, maps: bool = False, limit: int = MAX_PANELS) -> list[Panel]:
        """Class averages (2D) or the central XY slices of class maps (3D), most populated first."""
        ranked = sorted(classes, key=lambda c: -(c.distribution or 0.0))
        ranked = [c for c in ranked if c.distribution is None or c.distribution > 0] or ranked
        ranked = ranked[:limit]
        if maps:
            return [self.image(ImageRef(c.ref.path)) for c in ranked if os.path.isfile(c.ref.path)]
        out = []
        by_file: dict[str, list] = {}
        for c in ranked:
            by_file.setdefault(c.ref.path, []).append(c)
        images: dict[tuple[str, int | None], np.ndarray] = {}
        for path, cs in by_file.items():
            got = read_images(path, [c.ref.index for c in cs])
            images.update({(path, i): v for i, v in got.items()})
        for c in ranked:
            img = images.get((c.ref.path, c.ref.index))
            if img is not None:
                out.append(Panel(gray(downsample(img, SIZE)[0])))
        return out

    def map_slices(self, rel_or_path: str, outline_of: str = "") -> list[Panel]:
        """Central slices along the three axes; with a mask, its outline drawn on them."""
        path = rel_or_path if os.path.isabs(rel_or_path) else self.path(rel_or_path)
        slices = self.volume_slices(path)
        masks = self.volume_slices(self.path(outline_of)) if outline_of and self.exists(outline_of) else []
        out = []
        for i, s in enumerate(slices):
            g = gray(s)
            if i < len(masks) and masks[i].shape == s.shape:
                out.append(Panel(with_outline(g, masks[i])))
            else:
                out.append(Panel(g))
        return out

    def micrograph(self, star_rel: str, which: int = -1, ctf: bool = False) -> Panel | None:
        """A micrograph of a set (or its CTF power spectrum), the newest one written by default."""
        from cryo_savanna.results.micrographs import read_micrographs
        mics = read_micrographs(self.project_dir, star_rel)
        if not len(mics):
            return None
        order = range(len(mics) - 1, -1, -1) if which < 0 else range(which, len(mics))
        for i in order:
            ref = mics.ctf_image(i) if ctf else mics.image(i)
            if ref is not None and os.path.isfile(ref.path):
                return self.image(ref)
        return None

    def zero_tilt(self, star_rel: str, ctf: bool = False) -> Panel | None:
        """The image nearest zero tilt of the newest tilt series of a set (or its CTF power spectrum)."""
        from cryo_savanna.results.tomo import read_tilt_series_set
        ts = read_tilt_series_set(self.project_dir, star_rel)
        for i in range(len(ts) - 1, -1, -1):
            try:
                tilts = ts.tilts(i)
            except (OSError, ValueError, StarError):
                continue
            if not len(tilts):
                continue
            angles = tilts.numbers("rlnTomoNominalStageTiltAngle") if tilts.has("rlnTomoNominalStageTiltAngle") \
                else np.zeros(len(tilts))
            row = int(np.nanargmin(np.abs(angles))) if np.isfinite(angles).any() else 0
            ref = ts.ctf_image(tilts, row) if ctf else ts.tilt_image(tilts, row)
            if ref is not None and os.path.isfile(ref.path):
                return self.image(ref)
        return None

    def tomogram(self, star_rel: str, column: str | None = None, picks: str = "", diameter: float | None = None,
                 with_picks_only: bool = False) -> Panel | None:
        """The central XY slice of the newest tomogram of a set; with picks, those near that slice as circles."""
        from cryo_savanna.results.tomo import read_tilt_series_set, read_tomo_picks
        ts = read_tilt_series_set(self.project_dir, star_rel)
        tp = read_tomo_picks(self.project_dir, picks) if picks and self.exists(picks) else None
        for i in range(len(ts) - 1, -1, -1):
            ref = ts.tomogram(i, column)
            if ref is None or not os.path.isfile(ref.path):
                continue
            name = ts.names[i]
            if with_picks_only and tp is not None and not len(tp.by_tomo.get(name, ())):
                continue
            small = self.small(ImageRef(ref.path))
            panel = Panel(gray(small))
            if tp is not None:
                panel.marks = self._tomo_marks(tp, name, ref.path, ts.binning(i), small, diameter)
            return panel
        return None

    def _tomo_marks(self, tp, name: str, path: str, binning: float | None, small: np.ndarray,
                    diameter: float | None) -> np.ndarray | None:
        h = header(path)
        voxel = h.pixel_size or 1.0
        xyz = tp.voxels(name, voxel, (h.nz, h.ny, h.nx), binning)
        if not len(xyz):
            return None
        radius = (diameter / 2 / voxel) if diameter else max(h.nx, h.ny) / 80
        near = np.abs(xyz[:, 2] - h.nz / 2) <= max(radius, h.nz * 0.05)
        k = h.nx / small.shape[1] if small.shape[1] else 1.0
        sel = xyz[near]
        return np.column_stack([sel[:, 0] / k, sel[:, 1] / k, np.full(len(sel), max(1.0, radius / k))])

    def first_view(self, ctx: R.JobContext, kind: str, title: str | None = None) -> R.ViewSpec | None:
        for v in R.views_for(ctx):
            if v.kind == kind and (title is None or v.title == title):
                return v
        return None

    # ------------------------------------------------------------------ any other job
    def other(self, ctx: R.JobContext) -> Panels:
        found = _first_output([(n, t) for n, t in ctx.outputs if self.exists(n)])
        if found is None:
            return []
        node, what = found
        if what == "map":
            return [self.image(ImageRef(self.path(node)))]
        if what == "micrographs":
            return [self.micrograph(node, which=0)]
        return [self.tomogram(node)]


# ---------------------------------------------------------------------------- RELION's jobs

def _import(m: Maker, ctx: R.JobContext) -> Panels:
    mics = ctx.output("MicrographGroupMetadata")
    return [m.micrograph(mics, which=0)] if mics else []


def _motioncorr(m: Maker, ctx: R.JobContext, ctf: bool = False) -> Panels:
    tilts = ctx.output("TomogramGroupMetadata")
    if tilts:
        return [m.zero_tilt(tilts, ctf=ctf)]
    mics = ctx.output("MicrographGroupMetadata")
    return [m.micrograph(mics, ctf=ctf)] if mics else []


def _ctffind(m: Maker, ctx: R.JobContext) -> Panels:
    return _motioncorr(m, ctx, ctf=True)


def _picks(m: Maker, ctx: R.JobContext) -> Panels:
    from cryo_savanna.results.micrographs import read_micrographs, read_picks
    coords = ctx.output("MicrographCoordsGroup")
    if not coords:
        return []
    picks = read_picks(m.project_dir, coords)
    mic_star = R._option_file(ctx, "fn_in", "fn_input_autopick")
    px = None
    if mic_star:
        try:
            px = read_micrographs(m.project_dir, mic_star).pixel_size
        except (OSError, ValueError, StarError):
            px = None
    diameter = R.pick_diameter(ctx)
    for mic in reversed(picks.micrographs):
        p = picks.picks(mic)
        ref = ImageRef.parse(mic).resolve(m.project_dir)
        if not len(p) or not os.path.isfile(ref.path):
            continue
        small = m.small(ref)
        k = m.scale(ref, small)
        pixel = px or header(ref.path).pixel_size or 0.0
        r = (diameter / 2 / pixel / k) if diameter and pixel else small.shape[1] / 40
        return [Panel(gray(small), marks=np.column_stack([p.x / k, p.y / k, np.full(len(p), max(1.0, r))]))]
    return []


def _particles(m: Maker, ctx: R.JobContext) -> Panels:
    parts = R.job_particles(ctx)
    return m.particle_strip(parts) if parts else []


def _class2d(m: Maker, ctx: R.JobContext) -> Panels:
    from cryo_savanna.results.classes import iterations, read_model_classes
    its = iterations(ctx.job_dir)
    if not its:
        return []
    model = os.path.relpath(its[-1][1], m.project_dir)
    return m.classes(read_model_classes(m.project_dir, model).classes)


def _select(m: Maker, ctx: R.JobContext) -> Panels:
    from cryo_savanna.results.classes import read_class_averages
    avg = ctx.file("class_averages.star")
    return m.classes(read_class_averages(m.project_dir, avg).classes) if avg else []


def _class3d(m: Maker, ctx: R.JobContext) -> Panels:
    from cryo_savanna.results.classes import iterations, read_model_classes
    its = iterations(ctx.job_dir)
    if its:
        model = os.path.relpath(its[-1][1], m.project_dir)
        cs = read_model_classes(m.project_dir, model)
        if cs.dim == 3:
            return m.classes(cs.classes, maps=True, limit=4)
    maps = [n for n, nt in ctx.outputs if nt.startswith("DensityMap") and m.exists(n)]
    return [m.image(ImageRef(m.path(n))) for n in maps[:4]]


def _job_maps(m: Maker, ctx: R.JobContext) -> list[str]:
    """An iterative job's maps (absolute paths): its final ones, else those of its newest iteration (as its Map
    view); half maps last."""
    from cryo_savanna.results.classes import latest_iteration_maps
    final = [m.path(n) for n, nt in ctx.outputs if nt.startswith("DensityMap") and m.exists(n)]
    if ctx.status == "Running" or not final:
        latest = [m.path(n) for n in latest_iteration_maps(m.project_dir, ctx.name)]
        final = latest or final
    return sorted(final, key=lambda p: "half" in os.path.basename(p))


def _refine3d(m: Maker, ctx: R.JobContext) -> Panels:
    maps = _job_maps(m, ctx)
    return m.map_slices(maps[0]) if maps else []


def _multibody(m: Maker, ctx: R.JobContext) -> Panels:
    bodies = [p for p in _job_maps(m, ctx) if "half" not in os.path.basename(p)]
    return [m.image(ImageRef(p)) for p in bodies[:4]]


def _postprocess(m: Maker, ctx: R.JobContext) -> Panels:
    from cryo_savanna.results.curves import postprocess_figures
    pp = ctx.file("postprocess.star")
    if not pp:
        return []
    fig = next((f for f in postprocess_figures(m.project_dir / pp) if f.key == "fsc"), None)
    if fig is None or not fig.curves:
        return []
    corrected = next((c for c in fig.curves if c.label == "Corrected"), fig.curves[0])
    res = fig.vlines[0][1] if fig.vlines else ""
    return [Panel(curves=[_xy(corrected.x, corrected.y)], hline=0.143, text=res)]


def _localres(m: Maker, ctx: R.JobContext) -> Panels:
    from cryo_savanna.images.volume import colormap, resolution_range
    v = m.first_view(ctx, R.VOLUME)
    if v is None or not v.args.get("maps"):
        return []
    path = m.path(v.args["maps"][0])
    base = m.small(ImageRef(path))
    color, mask = v.args.get("color", ""), v.args.get("mask", "")
    if not color:
        return [Panel(gray(base))]
    loc = m.small(ImageRef(m.path(color)))
    msk = m.small(ImageRef(m.path(mask))) if mask and m.exists(mask) else None
    if loc.shape != base.shape:
        return [Panel(gray(base))]
    inside = msk > 0.5 if msk is not None and msk.shape == base.shape else np.ones(base.shape, bool)
    lo, hi = resolution_range(loc, inside.astype(np.float32))
    shade = gray(base).astype(np.float32)[..., None] / 255.0
    rgb = np.repeat(shade, 3, axis=2)
    tinted = colormap(loc, lo, hi) * (0.35 + 0.65 * shade)
    rgb[inside] = tinted[inside]
    return [Panel((rgb * 255).astype(np.uint8))]


def _maskcreate(m: Maker, ctx: R.JobContext) -> Panels:
    mask = ctx.output("Mask3D")
    source = R._option_file(ctx, "fn_in")
    if source and mask:
        return m.map_slices(source, outline_of=mask)
    return m.map_slices(mask) if mask else []


def _polish(m: Maker, ctx: R.JobContext) -> Panels:
    from cryo_savanna.results import polish as PL
    from cryo_savanna.results.micrographs import read_micrographs
    shiny = ctx.output("ParticleGroupMetadata")
    mic_star = R._option_file(ctx, "fn_mic")
    if not shiny or not mic_star:
        return []
    mics = read_micrographs(m.project_dir, mic_star)
    for i in range(len(mics) - 1, -1, -1):
        name = mics.names[i]
        tracks_rel = PL.tracks_file(ctx.name, name)
        if not m.exists(tracks_rel):
            continue
        ref = mics.image(i)
        if not os.path.isfile(ref.path):
            continue
        tracks = PL.read_tracks(m.project_dir / tracks_rel)
        xy = _coordinates_of(m.project_dir / shiny, name)
        small = m.small(ref)
        k = m.scale(ref, small)
        px = mics.pixel_size or header(ref.path).pixel_size
        if not px or xy is None:
            return [Panel(gray(small))]
        x, y = PL.track_lines(xy[:, 0], xy[:, 1], tracks, px, 20.0)
        return [Panel(gray(small), lines=_polylines(x / k, y / k))]
    return []


def _ctfrefine(m: Maker, ctx: R.JobContext) -> Panels:
    from cryo_savanna.results.ctfrefine import D_DEFOCUS, aberration_images, read_particle_changes
    sets = aberration_images(m.project_dir, ctx.name)
    if sets:
        out = []
        for row in sets[0].rows:
            img = row.fit or row.observed
            if img is not None and m.exists(img.path):
                out.append(m.image(ImageRef(m.path(img.path))))
        if out:
            return out
    parts = ctx.output("ParticleGroupMetadata")
    source = R._option_file(ctx, "fn_data")
    if not parts:
        return []
    ch = read_particle_changes(m.project_dir / parts, m.project_dir / source if source else None)
    if ch is None or not ch.has_changes:
        return []
    return [histogram(ch.table.numbers(D_DEFOCUS))]


def _subtract(m: Maker, ctx: R.JobContext) -> Panels:
    return _particles(m, ctx)


def _excludetilts(m: Maker, ctx: R.JobContext) -> Panels:
    """Tilts of the first tilt series across the range; those the job left out dimmed."""
    from cryo_savanna.results.tomo import read_tilt_series_set
    source = R._option_file(ctx, "in_tiltseries")
    out_set = ctx.output("TomogramGroupMetadata")
    if not source:
        return []
    before = read_tilt_series_set(m.project_dir, source)
    if not len(before):
        return []
    name = before.names[0]
    tilts = before.tilts(0)
    kept: set[str] | None = None
    if out_set:
        after = read_tilt_series_set(m.project_dir, out_set)
        if name in after.names:
            t2 = after.tilts(after.index(name))
            col = "rlnMicrographName" if t2.has("rlnMicrographName") else "rlnMicrographMovieName"
            kept = set(t2.column(col)) if t2.has(col) else None
    if not len(tilts):
        return []
    angles = tilts.numbers("rlnTomoNominalStageTiltAngle") if tilts.has("rlnTomoNominalStageTiltAngle") \
        else np.arange(len(tilts), dtype=float)
    order = np.argsort(angles)
    picks = order[np.unique(np.linspace(0, len(order) - 1, min(MAX_PANELS, len(order))).round().astype(int))]
    col = "rlnMicrographName" if tilts.has("rlnMicrographName") else "rlnMicrographMovieName"
    out = []
    for row in picks:
        ref = before.tilt_image(tilts, int(row))
        if ref is None or not os.path.isfile(ref.path):
            continue
        dim = kept is not None and tilts.column(col)[int(row)] not in kept
        out.append(m.image(ref, dim=dim))
    return out


def _align(m: Maker, ctx: R.JobContext) -> Panels:
    tilts = ctx.output("TomogramGroupMetadata")
    return [m.zero_tilt(tilts)] if tilts else []


def _tomograms(m: Maker, ctx: R.JobContext) -> Panels:
    v = m.first_view(ctx, R.TOMOGRAMS)
    star = v.args.get("star") if v is not None else ctx.output("TomogramGroupMetadata", ending="tomograms.star")
    return [m.tomogram(star)] if star else []


def _picktomo(m: Maker, ctx: R.JobContext) -> Panels:
    v = m.first_view(ctx, R.TOMOGRAMS, "Picks")
    if v is None or not v.args.get("star"):
        return []
    return [m.tomogram(v.args["star"], picks=v.args.get("picks", ""), diameter=v.args.get("diameter"),
                       with_picks_only=True)]


def _reconstruct_particle(m: Maker, ctx: R.JobContext) -> Panels:
    merged = ctx.file("merged.mrc")
    return m.map_slices(merged) if merged else []


_RECIPES: dict[str, Callable[[Maker, R.JobContext], Panels]] = {
    "relion.import": _import, "relion.motioncorr": _motioncorr, "relion.ctffind": _ctffind,
    "relion.manualpick": _picks, "relion.autopick": _picks, "relion.extract": _particles,
    "relion.class2d": _class2d, "relion.select": _select, "relion.class3d": _class3d,
    "relion.initialmodel": _class3d, "relion.refine3d": _refine3d, "relion.multibody": _multibody,
    "relion.postprocess": _postprocess, "relion.localres": _localres, "relion.maskcreate": _maskcreate,
    "relion.polish": _polish, "relion.ctfrefine": _ctfrefine, "relion.subtract": _subtract,
    "relion.excludetilts": _excludetilts, "relion.aligntiltseries": _align,
    "relion.reconstructtomograms": _tomograms, "relion.denoisetomo": _tomograms, "relion.picktomo": _picktomo,
    "relion.pseudosubtomo": _particles, "relion.reconstructparticletomo": _reconstruct_particle,
}


# ---------------------------------------------------------------------------- cryo-savanna's External jobs

def _old_title() -> str:
    from cryo_savanna.jobdefs.pytom_jobs import OLD_EXTRACT_TITLE
    return OLD_EXTRACT_TITLE


def _pytom(m: Maker, ctx: R.JobContext, kind: str) -> Panels:
    from cryo_savanna import pytom_runner as P
    from cryo_savanna.results.tomo import RAW_TOMOGRAM, SCORES
    picks = m.first_view(ctx, R.TOMOGRAMS, "Picks")
    if picks is not None:
        star = picks.args["star"]
        cols = columns_of(m.project_dir / star, "global") or []
        column = RAW_TOMOGRAM if RAW_TOMOGRAM in cols else None
        return [m.tomogram(star, column, picks=picks.args.get("picks", ""), diameter=picks.args.get("diameter"),
                           with_picks_only=True)]
    summary = ctx.name + P.SUMMARY
    if m.exists(summary) and SCORES in (columns_of(m.project_dir / summary, "global") or []):
        return [m.tomogram(summary, SCORES)]
    return []


def _aretomo(m: Maker, ctx: R.JobContext, kind: str) -> Panels:
    from cryo_savanna import aretomo_runner as A
    from cryo_savanna.results.tomo import has_tomograms
    tomograms, aligned = ctx.name + A.TOMOGRAMS, ctx.name + A.ALIGNED
    if m.exists(tomograms) and has_tomograms(m.project_dir / tomograms):
        panel = m.tomogram(tomograms)
        if panel is not None:
            return [panel]
    return [m.zero_tilt(aligned)] if m.exists(aligned) else []


def _tomomask(m: Maker, ctx: R.JobContext, kind: str) -> Panels:
    from cryo_savanna import mask_runner as MR
    from cryo_savanna.jobdefs.pytom_jobs import decode
    from cryo_savanna.results.tomo import read_tilt_series_set
    own = decode(ctx.options.get("other_args", ""))[0]
    star = own.get("in_tomograms", "")
    if not m.exists(star):
        return []
    ts = read_tilt_series_set(m.project_dir, star)
    for i, name in enumerate(ts.names):
        mask = MR.mask_path(str(ctx.job_dir), name)
        ref = ts.tomogram(i)
        if ref is None or not os.path.isfile(ref.path) or not os.path.isfile(mask):
            continue
        tomo, msk = m.small(ImageRef(ref.path)), m.small(ImageRef(mask))
        g = gray(tomo)
        return [Panel(with_outline(g, msk) if msk.shape == tomo.shape else g)]
    return []


def _membrain(m: Maker, ctx: R.JobContext, kind: str) -> Panels:
    from cryo_savanna import membrain_runner as M
    from cryo_savanna.results.tomo import read_tilt_series_set
    summary = ctx.name + M.SUMMARY
    if not m.exists(summary):
        return []
    ts = read_tilt_series_set(m.project_dir, summary)
    if not ts.table.has(M.COL_SEGMENTATION):
        return []
    seg_col = ts.table.column(M.COL_SEGMENTATION)
    for i in range(len(ts) - 1, -1, -1):
        seg = ImageRef.parse(seg_col[i]).resolve(m.project_dir) if seg_col[i] and seg_col[i] != "None" else None
        kinds = [c for c, _ in ts.tomogram_kinds() if c.startswith("rlnTomo")]
        ref = ts.tomogram(i, kinds[0]) if kinds else None
        if seg is None or ref is None or not os.path.isfile(seg.path) or not os.path.isfile(ref.path):
            continue
        tomo, s = m.small(ImageRef(ref.path)), m.small(ImageRef(seg.path))
        g = gray(tomo)
        if s.shape != tomo.shape:
            return [Panel(g)]
        rgb = np.repeat(g[..., None], 3, axis=2).astype(np.float32)
        on = s > 0.5
        rgb[on] = rgb[on] * 0.4 + np.array([255, 140, 0], np.float32) * 0.6
        return [Panel(rgb.astype(np.uint8))]
    return []


def _hand(m: Maker, ctx: R.JobContext, kind: str) -> Panels:
    from cryo_savanna import hand_runner as H
    from cryo_savanna.results.hand import read_hand
    summary = ctx.name + H.SUMMARY
    if not m.exists(summary):
        return []
    hs = read_hand(m.project_dir, summary)
    for name in hs.names:
        p = hs.patches.get(name)
        if p is None or not p.used.any():
            continue
        d, c = p.depth[p.used], p.change[p.used]
        curves = [_xy(d, c)]
        if len(d) > 1 and np.ptp(d) > 0:
            slope, icpt = np.polyfit(d, c, 1)
            xs = np.array([d.min(), d.max()])
            curves.append(_xy(xs, icpt + slope * xs))
        return [Panel(curves=curves, style="dots", text=name)]
    return []


def _missalign(m: Maker, ctx: R.JobContext, kind: str) -> Panels:
    from cryo_savanna import missalign_runner as A
    from cryo_savanna.results.tables import Table
    if kind != "train":
        return []
    summary = ctx.name + A.SUMMARY
    if not m.exists(summary):
        return []
    t = Table.read(m.project_dir / summary, "losses", [A.COL_ITER, A.COL_LOSS])
    if t is None or not t.has(A.COL_ITER) or not t.has(A.COL_LOSS) or not len(t):
        return []
    it, loss = t.numbers(A.COL_ITER), t.numbers(A.COL_LOSS)
    ok = np.isfinite(it) & np.isfinite(loss)
    its = np.unique(it[ok])
    mean = np.array([loss[ok][it[ok] == i].mean() for i in its])
    return [Panel(curves=[_xy(its, mean)], text=f"{mean[-1]:.3g}" if len(mean) else "")]


def _csparc(m: Maker, ctx: R.JobContext, kind: str) -> Panels:
    return _particles(m, ctx)


_FAMILY_RECIPES: dict[str, Callable[[Maker, R.JobContext, str], Panels]] = {
    "pytom": _pytom, "aretomo": _aretomo, "tomomask": _tomomask, "membrain": _membrain, "hand": _hand,
    "missalign": _missalign, "csparc": _csparc,
}


# ---------------------------------------------------------------------------- helpers

def gray(img: np.ndarray) -> np.ndarray:
    lo, hi = contrast_limits(img, 3.0)
    return to_uint8(img, lo, hi)


def with_outline(g: np.ndarray, mask: np.ndarray, color=(255, 200, 0)) -> np.ndarray:
    """A grey image as RGB with a mask's outline drawn in colour."""
    from cryo_savanna.images.volume import outline
    rgb = np.repeat(g[..., None], 3, axis=2)
    rgb[outline(mask)] = color
    return rgb


def histogram(values: np.ndarray, bins: int = 30) -> Panel | None:
    v = values[np.isfinite(values)]
    if not v.size:
        return None
    lo, hi = np.quantile(v, [0.01, 0.99]) if v.size > 20 else (v.min(), v.max())
    counts, edges = np.histogram(v, bins=bins, range=(lo, hi if hi > lo else lo + 1))
    return Panel(curves=[np.column_stack([edges, np.append(counts, 0)])], style="bars")


def _xy(x, y) -> np.ndarray:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return np.column_stack([x[ok], y[ok]])


def _polylines(x: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    """NaN-separated coordinates to polylines."""
    out, start = [], 0
    for i in np.flatnonzero(~np.isfinite(x)).tolist() + [len(x)]:
        if i - start > 1:
            out.append(np.column_stack([x[start:i], y[start:i]]))
        start = i + 1
    return out


def _head_column(path: Path, block: str, label: str, n: int) -> list[str]:
    """The first n values of a loop's column, reading no further."""
    try:
        rows = loop_tokens(path, block)
        labels = next(rows, None)
        if not labels or label not in labels:
            return []
        i = labels.index(label)
        out = []
        for row in rows:
            out.append(row[i])
            if len(out) >= n:
                break
        if hasattr(rows, "close"):
            rows.close()
        return out
    except (OSError, StarError):
        return []


def _coordinates_of(path: Path, micrograph: str) -> np.ndarray | None:
    """rlnCoordinateX/Y of a micrograph's particles, in the order of the file (streamed: a polished particle set
    can have millions)."""
    rows = loop_tokens(path, "particles")
    labels = next(rows, None)
    if not labels or not {"rlnMicrographName", "rlnCoordinateX", "rlnCoordinateY"} <= set(labels):
        return None
    im, ix, iy = (labels.index(c) for c in ("rlnMicrographName", "rlnCoordinateX", "rlnCoordinateY"))
    xs, ys = [], []
    for row in rows:
        if row[im] == micrograph:
            xs.append(float(row[ix]))
            ys.append(float(row[iy]))
    return np.column_stack([xs, ys]) if xs else None


# ---------------------------------------------------------------------------- on disk

def to_npz(thumb: Thumbnail, path: Path) -> None:
    """Save a thumbnail (no pickles: plain arrays and a JSON description)."""
    arrays: dict[str, np.ndarray] = {}
    meta = []
    for i, p in enumerate(thumb.panels):
        d: dict = {"dim": p.dim, "style": p.style, "hline": p.hline, "text": p.text, "lines": len(p.lines),
                   "curves": len(p.curves)}
        if p.image is not None:
            arrays[f"image{i}"] = p.image
        if p.marks is not None:
            arrays[f"marks{i}"] = p.marks
        for j, a in enumerate(p.lines):
            arrays[f"line{i}_{j}"] = a
        for j, a in enumerate(p.curves):
            arrays[f"curve{i}_{j}"] = a
        meta.append(d)
    arrays["meta"] = np.frombuffer(json.dumps({"format": FORMAT, "panels": meta}).encode(), np.uint8)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)  # type: ignore[arg-type]
    os.replace(tmp, path)


def from_npz(path: Path) -> Thumbnail | None:
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta"]).decode())
            if meta.get("format") != FORMAT:
                return None
            panels = []
            for i, d in enumerate(meta["panels"]):
                p = Panel(z[f"image{i}"] if f"image{i}" in z else None,
                          z[f"marks{i}"] if f"marks{i}" in z else None,
                          [z[f"line{i}_{j}"] for j in range(d["lines"])], d["dim"],
                          [z[f"curve{i}_{j}"] for j in range(d["curves"])], d["style"], d["hline"], d["text"])
                panels.append(p)
            return Thumbnail(panels)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):  # a damaged file: made again
        return None


def disk_name(job: str, key: tuple) -> str:
    """The file a finished job's thumbnail is kept in (in the project's cache folder)."""
    return hashlib.sha1(repr((job, key, SIZE, FORMAT)).encode()).hexdigest() + ".npz"
