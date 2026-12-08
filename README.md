# cryo-savanna, where the RELIONs live

An alternative GUI for RELION 5.1, for both single-particle analysis (SPA) and tomography
(`--tomo`). It is not made or endorsed by the RELION developers.

cryo-savanna works on RELION's standard project files (`default_pipeline.star`, `job.star`), runs
jobs through RELION's own `relion_pipeliner`, and takes its queue settings from the `RELION_*`
environment of the loaded RELION module, as RELION's GUI does. The two GUIs are fully compatible
and can be used interchangeably, even at the same time, on the same project.

**Status:** Fully functional and in active development adding new features and wrappers. Made for and checked against RELION 5.1.1. See the
[user guide](docs/user_guide.md).

> **Disclaimer:** this project uses AI-assisted coding. Please report any issues you find.

## Screenshots

<img width="3034" height="1882" alt="Screenshot 2026-12-08 at 15 15 44" src="https://github.com/user-attachments/assets/0d445cee-bc94-4b51-b54e-fbaebc959760" />

<img width="2120" height="1700" alt="Screenshot 2026-12-08 at 15 16 48" src="https://github.com/user-attachments/assets/95b963e4-4501-4f2a-a17d-39bfbabc5e3e" />

<img width="2966" height="1836" alt="Screenshot 2026-12-08 at 15 18 53" src="https://github.com/user-attachments/assets/d02b508c-c317-473b-ab95-2f940f64e977" />


## What it adds compared to RELION's GUI

**Fully works over X-11 forwarding**

- Nothing needs OpenGL, and images are downsampled to the size they are shown at before they are
  drawn, so the GUI stays usable over `ssh -X` and slow connections.
- Built-in windows for selecting 2D/3D classes and for excluding tilt images, so neither
  `relion_display` nor napari has to be started. They write the same files as RELION's tools, and
  RELION's own tools remain available.

**Visualizing the project**

- Two views of the pipeline: an indented list, where each job sits under the job its main input
  came from, and a graph tree whose job cards show the key information about each job, with a
  thumbnail of what it made (classes, a map's slices, the newest micrograph or tomogram, the FSC, ...;
  can be turned off, or off only over a remote X11 display, in Preferences). Which input counts as the main one can be changed per job.
- A filter (Ctrl+F) by name, alias, job type, the program behind External jobs, or SLURM state and
  node, plus a status menu and a toggle to hide failed and aborted jobs.
- Stars (Ctrl+B) to mark jobs, shown in the list and the tree, with a ★ (starred only)
  filter. The filter follows the the tree, fading non-related jobs.
- Workspaces to organise the jobs of a big project: pick one in the filter row to see its jobs
  (with the jobs they come from greyed), put a job in one with or without its downstream jobs, and new
  jobs go in the workspace shown. A job can be in several workspaces.
- Arrange the tree by hand (Edit): drag cards, several at once, with snapping guides. It is saved with the project.
- An Options tab for every job, with the settings that differ from the defaults in bold.
- Live updates: jobs started from RELION's GUI or a script appear on their own, and the views of a
  running job follow its new files.
- Keyboard shortcuts for the common actions (Help → Keyboard shortcuts, F1).

**Results inside the GUI** (see [Results](#results) for the full list)

- Micrographs with their per-micrograph values, CTF spectra and fits, motion tracks, and picks;
  for particles of several classes, the picks of any set of classes, coloured by class.
- 2D class averages and 3D class sections per iteration, sortable by distribution, resolution,
  particle count or class score.
- Plots: CTF and motion histograms and scatter plots, FSC, Guinier, convergence per iteration,
  and the angular distribution in 2D and in 3D.
- A map viewer with orthogonal sections, an isosurface, mask outlines and local-resolution
  colouring, which follows the latest iteration of a running 3D job. "Open in ChimeraX" takes the
  same view across.
- Tilt series, tomograms and the particles picked in them.
- A Files tab for every job: STAR files as sortable tables with column plots, and MRC images,
  stacks and volumes. Copy download command puts an `rsync`/`scp` command for the selected files (or a
  whole job) on the clipboard, to fetch them to your own machine when connected over X11 (the template
  is in Preferences).
- Double-click a job for its overview, options, results and logs in a window of its own, one per job
  (or docked on the right: Preferences). Any viewer can be opened in its own window (⧉ or Ctrl+Shift+P).
- Drag a job from the list or the tree onto an input field of the docked job editor to fill it with that
  job's output.

**Running jobs**

- Every flag of the program a job runs, read from its `--help`, is listed under "Additional
  arguments" with its default and help text, to tick and fill in.
- **Setting presets** in the job editor: save the options you choose under a name, load them in any project
  (the inputs stay, the rest goes back to RELION's defaults first), and rename, copy or edit them.
- **Variations…** in the job editor: vary some options (K = 3,4,5 × T = 2,4) and get one job for every
  combination, each with its own alias, scheduled or all started at once.
- A box size that is not a good one for FFTs (after
  [EMAN2's list](https://blake.bcm.edu/emanwiki/doku.php?id=eman2:boxsize)) is flagged in the job editor,
  with the closest good sizes below and above.
- **Suggested MPI processes, threads and pooled particles** under the compute options, with Apply, for
  this machine (CPUs, RAM, the GPUs chosen) or, for a queued job, a node of the SLURM partition its
  submission script asks for. For refinements they come from the box size of the input particles, and
  values RELION would refuse (VDAM with MPI, an even MPI count for Refine3D) are flagged.
- **Time left** for running jobs: Class2D, Class3D and InitialModel from the pace of their last iterations
  (the time per iteration for Refine3D and MultiBody), AreTomo3 and pytom from the items done, every other
  RELION job from RELION's own progress bar (its current step).
- **Out-of-date jobs**: finished jobs whose inputs changed after they ran (the job before them was continued or
  overwritten, a selection saved again), and the jobs after them, are marked, and **Run out-of-date jobs
  again…** runs them again with their own settings, in order, in one run.
- **Preview submission script…** in the job editor: the `run_submit.script`.
- **Local GPU queue**: jobs started on this machine while their GPUs are in use by other RELION or external jobs will wait for them.
- **Local thread queue**: jobs started on this machine wait until enough threads are free, counting those of every RELION job running here (also from RELION's own GUI or other projects); the status bar shows the threads, GPUs and RAM in use.
- Jobs that hit the **SLURM time limit** are continued from their last iteration (Preferences; at most 3 times),
  and Continue has the last iteration filled in.
- Failed jobs show their **likely cause** in the Overview and the tree (GPU or RAM out of memory, the
  queue's time limit, a missing input, too few MPI processes, ...), with the log line it comes from.
- RELION's command-line-only programs (`relion_image_handler`, `relion_reconstruct`, the
  `relion_tomo_*` tools, ...) can be run from the **CLI tools** menu. They appear in the pipeline
  as ordinary External jobs, with their inputs and outputs.
- **Additional external jobs**: cryo-savanna has additional wrappers.
  - pytom-match-pick template matching and candidate extraction in one job (from
  its own conda environment), with pytom's inputs written from RELION 5's tomograms.star, one
  tomogram per GPU, each tomogram's candidates extracted as soon as it is matched, results while it
  runs, thresholds chosen interactively, and a RELION 5 particles.star.
  - Tomogram masks for pytom, drawn on the tomograms in the viewer: a polygon in XY, through all Z or
  between two planes that can be tilted to follow the lamella, the same for all tomograms or each
  its own, written as `<rlnTomoName>_mask.mrc` (identical masks as links to one file) in the folder
  pytom's tomogram mask field takes.
  - AreTomo3 tilt-series alignment and tomogram reconstruction of RELION 5 tilt series, one tilt
  series per GPU, with the alignment written back into RELION's tilt-series STAR files (for
  RELION's Reconstruct tomograms) and the tomograms in a tomograms.star; or reconstruction only,
  with an existing alignment.
  - Defocus handedness (rlnTomoHand) of aligned tilt series: CTFFIND fits the defocus of patches of the
  tilted images, and its change with depth in the alignment's geometry (RELION's own model) gives the
  sign.
  - Select tomograms / tilt series: chosen in the tomogram or tilt-series viewer.
  - miss-alignment deep-learning tilt-series alignment (from its own conda environment), in two jobs:
  training models on the data set, or inference with easymode's pretrained models or a training job's.
  RELION 5 tilt series are converted to Warp's and the alignment written back as a RELION 5 tilt-series set;
  WarpTools tilt series work as they are. The loss of each iteration is plotted while the job runs.
  - MemBrain-seg membrane segmentation of RELION 5 tomograms (from its own conda environment), one
  tomogram per GPU, with optional score maps, connected components, uncertainty maps and skeletons, shown
  beside the tomograms while the job runs. The score maps are shown over the tomograms (the voxels above a
  threshold, or a heatmap), with a threshold per tomogram chosen on their histogram and applied on Continue
  without segmenting again; then they can be deleted.
  - Split off zero-weight particles: when a refinement or classification stops because a particle
  got all-zero weights ("A particle image was compared to the reference and resulted in all-zero
  weights"). This job will separate out (rejected) those particles or all the particles in that tomogram/micrograph.
  - CryoSPARC particles to RELION with pyem's csparc2star.py (from its own conda environment): the
  CryoSPARC stacks linked into the job as .mrcs (nothing of CryoSPARC's copied or changed), or the particles
  put on the project's RELION micrographs for re-extraction.
- Class2D, Class3D, Refine3D and InitialModel jobs that have not written an iteration yet can be
  marked failed (RELION refuses and leaves them Running), and then overwritten.

**Disk usage** (Project → Disk usage…)

- How much space each job, each job type, Trash/ and the rest of the project take, and how much is
  left on the file system.
- For each finished job, what a gentle or harsh clean would move, as RELION chooses it. Several jobs
  can be cleaned at once.
- RELION's Clean moves files to Trash/ and does not delete them, so the space only comes free when
  Trash/ is emptied. Entries of Trash/ can be emptied here, with a warning for deleted jobs that could
  then no longer be undeleted.

**SLURM**

- Queued jobs show their SLURM state (queued and why, or running where and for how long) in the
  list, on the tree's job cards and in the job overview, with their `sacct` history.
- Abort can cancel a queued job with `scancel`.
- Jobs that SLURM ended without RELION noticing (time limit, out of memory, node failure,
  `scancel`) are marked failed, or aborted when cancelled, for RELION's GUI and `relion_pipeliner`
  as well.

## Installing

With conda or mamba, from a clone of this repository:

```bash
mamba env create -f environment.yml          # creates an environment "cryo-savanna"; conda works the same
mamba activate cryo-savanna
```

- If you run into problems, use `environment.lock.yml` instead: it pins the tested versions.
- On login nodes with glibc < 2.28, use `environment-pyqt5.yml`.
- To install with pip instead, include the GUI extra: `pip install '.[gui]'`. A plain
  `pip install .` gives only `--print-tree`.

To update after a `git pull`, run `mamba env update -f environment.yml` (or
`environment.lock.yml`, with the same `-n` / `-p` as when you created it).

## Usage

The command is `cryo-savanna`, or `savanna` for short. Load your RELION 5.1 module first.

```bash
cryo-savanna --project /path/to/relion/project               # opens the project
savanna --project /path/to/relion/project --readonly         # only look: nothing is changed
cryo-savanna --project /path/to/relion/project --tomo        # the tomography job menu
cryo-savanna --project /path/to/relion/project --print-tree  # no window: environment and job tree
```

The tomography job menu is chosen automatically when the project already has tomography jobs.

cryo-savanna shows the project's jobs as an indented list and a tree, with each job's inputs,
outputs, options, results and logs, and follows the changes RELION makes. Jobs can be created,
cloned, continued, overwritten, scheduled and run (through `relion_pipeliner`), aborted, cleaned,
renamed, marked finished or failed, deleted and undeleted. `--readonly` turns all of that off.
Right-click a job in the list or the tree for its menu.

### Keyboard shortcuts

| Key | Action | Key | Action |
|---|---|---|---|
| Ctrl+F | Filter | Ctrl+D | Clone |
| F5 | Refresh | Ctrl+R | Run scheduled jobs |
| Ctrl+1 | List | F2 | Set alias |
| Ctrl+2 | Tree | Del | Delete |
| Ctrl+0 | Fit tree | Ctrl+E | Job editor |
| Ctrl+Shift+P | Viewer in its own window | Ctrl+, | Preferences |
| Ctrl+B | Star / unstar the job | Ctrl+Return | Job in its own window |

Help → Keyboard shortcuts (F1) lists them all.

### CLI tools

The **CLI tools** menu (also in New job) offers RELION's command-line-only programs as job forms. They run as
External jobs through `cryo_savanna/cli_runner.py`, which is copied into the project as
`.cryo-savanna/cli_runner.py`, so the jobs keep working when cryo-savanna is moved or updated.

### Additional external jobs

pytom's template matching and extraction run as one External job through `cryo_savanna/pytom_runner.py`,
copied into the project as `.cryo-savanna/pytom_runner.py`. It only runs pytom's programs (from the
conda environment named in the job): cryo-savanna does not include or import pytom.
AreTomo3 jobs run through `cryo_savanna/aretomo_runner.py` (copied as `.cryo-savanna/aretomo_runner.py`),
which runs the AreTomo3 executable named in the job. Tomogram mask jobs run through
`cryo_savanna/mask_runner.py` (copied as `.cryo-savanna/mask_runner.py`); the masks are then drawn in the
job's Masks tab. Splits of zero-weight particles run through `cryo_savanna/split_runner.py` (copied as
`.cryo-savanna/split_runner.py`), which only reads and writes STAR files. MemBrain-seg jobs run through
`cryo_savanna/membrain_runner.py` (copied as `.cryo-savanna/membrain_runner.py`), which runs `membrain` from
the conda environment named in the job: cryo-savanna does not include or import MemBrain-seg. CryoSPARC
particles to RELION run through `cryo_savanna/csparc_runner.py` (copied as `.cryo-savanna/csparc_runner.py`),
which runs pyem's `csparc2star.py` from the conda environment named in the job. Defocus handedness jobs run
through `cryo_savanna/hand_runner.py` (copied as `.cryo-savanna/hand_runner.py`), which runs the CTFFIND
executable named in the job. miss-alignment's training and inference jobs run through
`cryo_savanna/missalign_runner.py` (copied as `.cryo-savanna/missalign_runner.py`), which runs `miss-alignment`
from the conda environment named in the job: cryo-savanna does not include or import miss-alignment. Selections
of tilt series or tomograms run through `cryo_savanna/tomoselect_runner.py` (copied as
`.cryo-savanna/tomoselect_runner.py`), which only reads and writes STAR files. All of them
import the helpers they
share from `cryo_savanna/runner_common.py`, copied with them as `.cryo-savanna/runner_common.py`.

### SLURM

On a SLURM cluster, cryo-savanna follows the jobs submitted to the queue (see
[What it adds compared to RELION's GUI](#what-it-adds-compared-to-relions-gui)). For jobs that
SLURM ended without RELION noticing, it writes the exit file their program would have written, so
that RELION's GUI and a waiting `relion_pipeliner` see it too; with `--readonly` they are only
flagged.
`--queue-poll S` sets how often `squeue` is asked (default 20 s, 0 = off).

### Files cryo-savanna keeps

- `<project>/.cryo-savanna/runs/`: a record of the pipeliner runs cryo-savanna starts.
- `<project>/.cryo-savanna/main_inputs.json`: the main inputs chosen with "make main input".
- `<project>/.cryo-savanna/stars.json`: the starred jobs.
- Micrograph previews are cached in `$CRYO_SAVANNA_CACHE`, else `$XDG_CACHE_HOME/cryo-savanna/`
  (`~/.cache/cryo-savanna/`), 2 GB at most for all projects together (Preferences).

## Results

Each job's results open as tabs next to its Overview and Options:

- **Micrographs**: a sortable list of the micrographs with their values (motion, defocus,
  astigmatism, max. resolution, FOM, picks), and the selected one large. CtfFind adds the power
  spectrum with its fit, MotionCorr the motion track.
- **Picks**: AutoPick and ManualPick picks as circles, with a figure-of-merit threshold. Extract
  jobs show their particles on their micrographs, and so does any other job with particles
  (Class2D, Class3D, InitialModel, Refine3D, Select, CtfRefine, Polish, Subtract, ...). For particles of several classes, "Classes" chooses which classes' picks
  are shown (all, one, or any set of them), each class in its own colour. Polish also draws
  each particle's track over the movie frames, magnified as in its logfile.pdf.
- **Classes**: the class averages of each Class2D iteration, and the central sections of 3D
  classes. They can be sorted by distribution, resolution, particles or class score, and selected.
- **Particles**: any particle file, as a paged grid.
- **Plots**: CTF and motion histograms or scatter plots (a clicked point shows its row), FSC
  curves (PostProcess, Refine3D), Guinier, convergence per iteration (resolution, class
  occupancy, accuracies, changes), and the angular distribution: a 2D map of the viewing
  directions and, in 3D, the map's surface with RELION's `.bild` cylinders around it (final map or
  any iteration and class). Polish's B-factor and scale per movie frame. LocalRes's
  histogram of local resolution inside the mask; MultiBody's flexibility analysis (variance per
  principal component, histograms of the projections, and the maps along the components).
- **Maps** (InitialModel, Class3D, Refine3D, MaskCreate, PostProcess, LocalRes, Subtract, any map output):
  - three sections that cross at one point, or projections; click a section to move the other two;
  - the isosurface, drawn by cryo-savanna itself (no OpenGL). Drag to rotate, wheel to zoom. The
    level starts at 1% of the box, or at 0.5 for masks;
  - the job's mask as a red outline (PostProcess, MaskCreate, Subtract, Refine3D/Class3D with a mask);
  - LocalRes colours the sections and the surface by local resolution, blue (best) to red;
  - "Open in ChimeraX" opens the same map, level, mask and colours there (ChimeraX from PATH or
    `$CRYO_SAVANNA_CHIMERAX`);
  - while Class3D, InitialModel, Refine3D or MultiBody runs (or when it stopped before its final
    maps): the maps of its latest iteration (Refine3D: the half maps), replaced by each new
    iteration as it is written, keeping the class shown, the position and the level;
  - the Iteration menu shows any earlier iteration instead (next to the final maps, or the latest
    iteration while the job runs).
- **Tilt series** (tomography: Import, MotionCorr, CtfFind, ExcludeTiltImages, AlignTiltSeries):
  the tilt series of the set, the tilts of the selected one (angle, dose, defocus, CTF, motion,
  alignment), the tilt image and its CTF spectrum, and the per-tilt values against the tilt angle.
  Tomography CtfRefine and Polish also show how much each tilt's defocus, shifts and angles changed
  from the job's input.
- **Tomograms** (ReconstructTomograms, Denoise, ...): an XY slab of a few averaged sections, moved
  with the Z slider, at full resolution; XZ and YZ side views; denoised and raw side by side.
- **Picks** (Pick tomograms, Extract subtomos, tomography Class3D and Refine3D): the particles in
  their tomograms, as circles where the slab cuts them, with counts per tomogram; for particles of
  several classes, the classes to show, as for micrographs.
- **Selection** (Select and Exclude tilt images jobs): the job's choice, shown read-only in the
  same view as the selection window; "Change selection…" opens the window again.
- **Files**: every file of the job. STAR files open as sortable tables with column plots; MRC
  images and stacks open as images, volumes in the map viewer.

"Open in napari" starts RELION's own `relion_python_tomo_view` (from the loaded RELION module) for
the same tilt series, tomograms or particles. The interactive tomography jobs (exclude tilt images,
picking) open RELION's napari tools when run, as in RELION's GUI.

Views of running jobs follow new files (a new iteration, more micrographs). ⧉ opens a view in its
own window.

### Selecting classes and excluding tilt images

"Select classes…" on a Classes tab (or Run of an interactive Select job) and "Exclude tilt
images…" on a Tilt series tab (or Run of an Exclude tilt images job) open cryo-savanna's own
selection windows. Saving adds the job through `relion_pipeliner`, writes the files that RELION's
`relion_display` and napari excluder write, and marks the job finished. The job editor's Running
tab ("Selection window") switches a job to RELION's own tool.

### Job tree placement

In the list and the tree, each job sits under the job its main input came from: its tomography
optimisation set, else its particles, else the first input of its job window. "make main input"
next to another input in the Overview changes that for the job.

## Development

Setting up a development environment, the layout of the code, checking cryo-savanna against your
RELION installation and regenerating the job definitions are described in
[docs/development.md](docs/development.md).

## License

Copyright (C) 2026 Adrián González-López. cryo-savanna is free software under the GNU General
Public License, version 2 or (at your option) any later version ([LICENSE](LICENSE)); it comes with
NO WARRANTY. It contains material derived from RELION (Sjors H.W. Scheres, MRC Laboratory of
Molecular Biology; GPL version 2 or later): the job definitions and help texts, and the formats of
the pipeline, STAR, job.star and selection files; the tilt-image exclusion follows RELION's
tomography Python programs (Alister Burt; BSD 3-Clause). [NOTICE.md](NOTICE.md) lists what comes
from where, RELION's copyright notice, and the licences of the packages cryo-savanna uses. Every
source file starts with its copyright line and `SPDX-License-Identifier: GPL-2.0-or-later`; the
files ported from RELION also carry RELION's notice (and the XMIPP authors, where RELION's code
there is XMIPP's).
