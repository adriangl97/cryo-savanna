#!/usr/bin/env python3
# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
#
# Part of cryo-savanna; a copy of it goes into every project that runs its tomogram / tilt-series selection
# jobs, and travels with it (with runner_common.py, whose helpers it uses).
#
# This program is free software; you can redistribute it and/or modify it under the terms of the GNU
# General Public License as published by the Free Software Foundation; either version 2 of the License,
# or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
# the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public
# License for more details. You should have received a copy of the GNU General Public License along with
# this program; if not, see <https://www.gnu.org/licenses/old-licenses/gpl-2.0.html>.
"""A selection of the tilt series (or tomograms) of a RELION 5 set, as a RELION External job.

cryo-savanna's "Additional external jobs" menu makes External jobs whose executable is

    python3 .cryo-savanna/tomoselect_runner.py select

(a copy of this file in the project, beside a copy of runner_common.py). RELION runs it as
``... --o <job dir> [--in_* F]... --j <threads> --<option> <value> ...``. Standard library only (Python 3.6+:
RELION may start it with the system python3).

The input is any RELION 5 tilt-series or tomogram set: a data_global table with a row per tilt series
(rlnTomoName), such as Import's tilt_series.star, MotionCorr's corrected_tilt_series.star, CtfFind's
tilt_series_ctf.star, Exclude tilt images' selected_tilt_series.star, an alignment's aligned_tilt_series.star
or a reconstruction's (or denoising's) tomograms.star. The job writes

- selection.star: data_general, the input set (savannaSelectInput); data_selection, a row per tilt series of the
  input, in its order: rlnTomoName and rlnSelected (1 kept, 0 discarded). The job's first run makes it from the
  form (all kept, but those named in "discard"); a continue keeps the choice made there and gives tilt series
  new in the input the form's. cryo-savanna's "Selection" view of the job changes it with save_selection(),
  which writes the output again.
- <name of the input>.star (tomograms.star, aligned_tilt_series.star, ...): the input set without the rows of
  the discarded tilt series, everything else as it was (its other blocks, the columns, the rlnTomoTiltSeriesStarFile
  of the rows kept, which stay the input's: their tilts do not change). It is the job's output node.
"""

import os
import sys

if __package__:  # imported from cryo-savanna
    from cryo_savanna import runner_common as C
else:  # run in a project: the copy of runner_common.py beside this one
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import runner_common as C  # type: ignore[no-redef]

Usage = C.Usage
text, words, _rel, _touch = C.text, C.words, C._rel, C._touch

SELECT = "select"
MODES = (SELECT,)

SELECTION = "selection.star"
NODE_SET = "TomogramGroupMetadata.star.relion.tomo.select"
TOMO_NAME, SELECTED = C.TOMO_NAME, "rlnSelected"
COL_INPUT = "savannaSelectInput"
DEFAULT_OUTPUT = "tilt_series.star"  # when the input is itself called selection.star

WHO = "tomogram selection"  # say(): " ++++ tomogram selection: ..."
say = C.say


def _path(rel, project_dir=None):
    """A path of the project (as STAR files name them), from wherever this runs."""
    return os.path.join(project_dir, rel) if project_dir and not os.path.isabs(rel) else rel


def output_name(star):
    """The output's file name: the input's (``tomograms.star``, ``aligned_tilt_series.star``, ...)."""
    base = os.path.basename(star)
    return DEFAULT_OUTPUT if base == SELECTION or not base.endswith(".star") else base


# ---------------------------------------------------------------------------- the input set

def read_set(star, project_dir=None):
    """(blocks, global block, names in order) of a RELION 5 tilt-series or tomogram set."""
    path = _path(star, project_dir)
    if not star or not os.path.isfile(path):
        raise Usage("input tilt-series or tomogram set not found: %r" % star)
    blocks = C.read_star(path)
    g = blocks.get("global")
    if g is None or not g.is_loop:
        g = next((b for b in blocks.values() if b.is_loop and TOMO_NAME in b.columns), None)
    if g is None or TOMO_NAME not in g.columns:
        raise Usage("%s: no table with rlnTomoName (not a RELION 5 tilt-series or tomogram set)" % star)
    k = g.columns.index(TOMO_NAME)
    names = [r[k] for r in g.rows]
    twice = sorted(set(n for n in names if names.count(n) > 1)) if len(set(names)) < len(names) else []
    if twice:
        raise Usage("%s: tilt series named more than once: %s" % (star, " ".join(twice)))
    if not names:
        raise Usage("%s: no tilt series" % star)
    return blocks, g, names


# ---------------------------------------------------------------------------- the selection

def read_selection(job_dir, project_dir=None):
    """(input set, {rlnTomoName: kept?}) as selection.star has them; (None, {}) when there is none yet."""
    path = os.path.join(_path(job_dir, project_dir), SELECTION)
    if not os.path.isfile(path):
        return None, {}
    blocks = C.read_star(path)
    general = blocks.get("general")
    star = general.pairs.get(COL_INPUT) if general is not None else None
    b = blocks.get("selection")
    kept = {}
    if b is not None and TOMO_NAME in b.columns and SELECTED in b.columns:
        kn, ks = b.columns.index(TOMO_NAME), b.columns.index(SELECTED)
        for r in b.rows:
            try:
                kept[r[kn]] = int(float(r[ks])) == 1
            except ValueError:
                kept[r[kn]] = True
    return star, kept


def start_selection(names, opts, earlier):
    """Who is kept in a run: the choice saved earlier (a continue), else the form's (all, but those named in
    "discard"). Names in "discard" that are not in the input are only reported."""
    discard = set(words(opts, "discard"))
    unknown = sorted(discard - set(names))
    if unknown:
        say("not in the input, so not discarded: %s" % " ".join(unknown))
    return dict((n, earlier[n] if n in earlier else n not in discard) for n in names)


def write_selection(job_dir, star, names, kept, project_dir=None):
    """selection.star and the input set without the discarded tilt series, in ``job_dir``; the output's path
    as the project names it. Nothing is written when every tilt series is discarded (Usage)."""
    blocks, g, in_order = read_set(star, project_dir)
    keep = [n for n in in_order if kept.get(n, True)]
    if not keep:
        raise Usage("every tilt series is discarded: keep at least one")
    k = g.columns.index(TOMO_NAME)
    g.rows = [r for r in g.rows if kept.get(r[k], True)]
    d = _path(job_dir, project_dir)
    out = os.path.join(job_dir, output_name(star))
    C.write_star(_path(out, project_dir),
                 [(b.name, b.pairs or None, b.columns if b.is_loop else None, b.rows) for b in blocks.values()])
    C.write_star(os.path.join(d, SELECTION), [
        ("general", {COL_INPUT: star}, None, []),
        ("selection", None, [TOMO_NAME, SELECTED], [[n, 1 if kept.get(n, True) else 0] for n in in_order]),
    ])
    return out


def save_selection(job_dir, kept, project_dir=None):
    """What the Selection view saves: selection.star and the output again, for the input the job ran on, with
    ``kept`` ({rlnTomoName: kept?}; tilt series not in it are kept). (kept, of how many)."""
    star, _ = read_selection(job_dir, project_dir)
    if not star:
        raise Usage("%s: no %s (has the job run?)" % (job_dir, SELECTION))
    _, _, names = read_set(star, project_dir)
    write_selection(job_dir, star, names, kept, project_dir)
    return sum(1 for n in names if kept.get(n, True)), len(names)


# ---------------------------------------------------------------------------- the job

def run_select(job_dir, opts):
    star = _rel(text(opts, "in_set"))
    _, _, names = read_set(star)
    before, earlier = read_selection(job_dir)
    if before and before != star:
        say("the input is now %s (was %s): the choice is kept for the tilt series of both" % (star, before))
    kept = start_selection(names, opts, earlier)
    out = write_selection(job_dir, star, names, kept)
    n = sum(1 for v in kept.values() if v)
    kept_earlier = sum(1 for x in names if x in earlier)
    say("%d of %d tilt series kept%s: %s" % (n, len(names), " (%d as chosen before)" % kept_earlier
                                             if kept_earlier else "", _rel(out)))
    discarded = [x for x in names if not kept[x]]
    if discarded:
        say("discarded: %s" % " ".join(discarded))
    return [(out, NODE_SET)]


def run(argv):
    mode, job_dir, _threads, opts = C.parse(argv, MODES)
    C.WHO = WHO
    for f in (C.SUCCESS, C.FAILURE, C.ABORTED):
        if os.path.exists(os.path.join(job_dir, f)):
            os.remove(os.path.join(job_dir, f))
    say("cryo-savanna tomogram selection, job %s" % job_dir)
    try:
        nodes = run_select(job_dir, opts)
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
