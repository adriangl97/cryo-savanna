# Developing cryo-savanna

Commands below are run from the root of a clone of this repository.

## Setting up

```bash
mamba env create -f environment.yml -p ./env
./env/bin/python -m pip install --no-deps -e .   # edits in the checkout take effect without reinstalling
./env/bin/python -m pytest
tools/install_hooks.sh   # once per clone: each commit writes its version (below)
```

The version is the date of the commit, `2026.11.14`, and `2026.11.14.2`, `.3`, ... for the 2nd, 3rd, ... commit of that day in the clone (all branches); the app shows it as `v2026.11.14`. The pre-commit hook writes it into `cryo_savanna/_version.py` (`pyproject.toml` reads it from there), and a merge commit gets its own through a merge driver of that file, so it is in the source and needs no git at runtime. Leading zeros are dropped (`2026.1.5`), as pip does. `git commit --amend` counts the commit it replaces, and `--no-verify` skips the hook.

Make the synthetic projects to look at:

```bash
./env/bin/python -m tests.fixtures.make_fixtures /tmp/cryo-savanna_fixtures
```

```bash
./env/bin/cryo-savanna --project /tmp/cryo-savanna_fixtures/spa
```

The Qt tests run offscreen (`QT_QPA_PLATFORM=offscreen`), so no display is needed.

Before a commit, also:

```bash
./env/bin/python -m ruff check .   # unused names, loop variables caught by mistake, ...
./env/bin/python -m mypy           # types, of everything (the windows too)
```

Both are set up in `pyproject.toml` and should say nothing. mypy takes Qt (through qtpy) and pyqtgraph as
untyped: conda-forge's PySide6 has no `py.typed`, so its stubs cannot be read. What the windows do with their
own state is checked: an attribute that is `None` until something is read (`self.sel: Selection | None`)
has to be checked before it is used. The runners (`*_runner.py`, `runner_common.py`) run with the system
`python3` (3.6+) and have no annotations: their types are given as `# type:` comments.

## Layout

| Path | What |
|---|---|
| `cryo_savanna/project/` | STAR reader/writer, `default_pipeline.star` model, `job.star`, RELION's lock protocol, job lineage, read-only project snapshots |
| `cryo_savanna/ui/` | Qt windows: job tree, job graph (+ Qt-free layout), job info, logs, main window |
| `cryo_savanna/ui/job_actions.py`, `cryo_savanna/ui/actions/` | What changes a project: `JobActions` (the job menus, and what is enabled) and its groups of actions: `forms.py` (new, clone, continue, overwrite, submit), `selection.py` (cryo-savanna's selection windows), `running.py` (run scheduled, abort, SLURM, clean, disk usage), `pipeline_ops.py` (alias, mark, delete, undelete, import), with what they share in `base.py` |
| `cryo_savanna/images/` | MRC reads (headers, slices, regions; TIFF movies with `tifffile`), downsampling, thumbnail cache |
| `cryo_savanna/results/` | What jobs produced, read for the viewers (no Qt), and which viewers a job gets (`registry.py`) |
| `cryo_savanna/viewers/` | The viewer widgets: image canvas, micrographs, galleries, plots, STAR tables, files |
| `cryo_savanna/jobdefs/relion-5.1.1.json` | Every job option and the job-window layout of RELION 5.1.1, SPA and tomo (generated) |
| `cryo_savanna/jobdefs/model.py` | Loads the definitions and applies the `RELION_*` environment |
| `cryo_savanna/jobdefs/cli_catalog.py`, `cli_tools.py`, `cryo_savanna/cli_runner.py` | CLI tools: the catalog, job forms from `--help`, and the runner RELION starts for them |
| `cryo_savanna/jobdefs/pytom_jobs.py`, `cryo_savanna/pytom_runner.py`, `cryo_savanna/results/pytom.py`, `cryo_savanna/viewers/pytom_view.py` | "Additional external jobs": pytom-match-pick's forms, the runner RELION starts for them (standard library only; imports `runner_common.py`), what they wrote, their viewers |
| `cryo_savanna/jobdefs/tomomask_jobs.py`, `cryo_savanna/mask_runner.py`, `cryo_savanna/viewers/tomo_mask_view.py` | "Additional external jobs": Tomogram masks' form, its runner (standard library only; writes the masks from `masks.json`, identical ones as links; imports `runner_common.py`) and the Masks view that draws them |
| `cryo_savanna/jobdefs/aretomo_jobs.py`, `cryo_savanna/aretomo_runner.py`, `cryo_savanna/viewers/aretomo_view.py` | "Additional external jobs": AreTomo3's form and its runner (standard library only; it imports `runner_common.py`, and both are copied into the project), and its Tomograms view, which sets the alignment thickness and the 180° tilt-axis rotation (`-Cmd 4`) of single tilt series for a continue |
| `cryo_savanna/jobdefs/split_jobs.py`, `cryo_savanna/split_runner.py` | "Additional external jobs": Split off zero-weight particles' form (its one input, the failed job's folder; it links the failed job's particles and hangs under it) and its runner (standard library only; the particles run.err names, also as scratch copies or CPU part_ids, mapped in RELION's own particle order; imports `runner_common.py`) |
| `cryo_savanna/jobdefs/membrain_jobs.py`, `cryo_savanna/membrain_runner.py`, `cryo_savanna/viewers/membrain_view.py` | "Additional external jobs": MemBrain-seg's form and its runner (standard library only; `membrain segment`, then optionally `membrain skeletonize`, per tomogram on its GPU, from the job's conda environment, the outputs renamed by rlnTomoName; a threshold per tomogram, applied on a continue from the score maps with `membrain thresholds` / `components`; imports `runner_common.py`); its Membranes view is the tomogram viewer on `membrain_seg.star`, its Scores view the score maps over the tomograms, with the thresholds per tomogram and the deletion of the maps |
| `cryo_savanna/jobdefs/csparc_jobs.py`, `cryo_savanna/csparc_runner.py` | "Additional external jobs": CryoSPARC particles to RELION's form and its runner (standard library only; pyem's `csparc2star.py` and a numpy helper from the job's conda environment; the stacks found from the `.cs` paths and linked as `.mrcs`, or the particles put on RELION micrographs matched by name for re-extraction; imports `runner_common.py`) |
| `cryo_savanna/jobdefs/hand_jobs.py`, `cryo_savanna/hand_runner.py`, `cryo_savanna/results/hand.py`, `cryo_savanna/viewers/hand_view.py` | "Additional external jobs": Defocus handedness's form and its runner (standard library only; CTFFIND, driven as RELION's CtfFind drives it, on a grid of patches of each tilted image; the patch depths from RELION's projection of the alignment, `tests/relion_geometry.py` being an independent check; the defocus fitted per tilt series against depth, optionally with the specimen's slant, for rlnTomoHand; imports `runner_common.py`; `defocus_handedness.star` rewritten as tilts finish); its Handedness view, which follows that file while the job runs |
| `cryo_savanna/jobdefs/missalign_jobs.py`, `cryo_savanna/missalign_runner.py` | "Additional external jobs": miss-alignment's two forms (train, infer) and their runner (standard library only; RELION 5 tilt series converted to Warp XMLs with the same projection, the alignment written back as a RELION 5 tilt-series set, `tests/relion_geometry.py` being an independent check; or a WarpTools folder copied, never changed; `config.yaml` from the form, merged into a base config with PyYAML in miss-alignment's environment; `miss-alignment train` / `infer` from the job's conda environment, continued after the last iteration done; `miss_alignment.star` rewritten as iterations finish, shown by its Losses view; imports `runner_common.py`) |
| `cryo_savanna/jobdefs/tomoselect_jobs.py`, `cryo_savanna/tomoselect_runner.py`, `cryo_savanna/viewers/tomoselect_view.py` | "Additional external jobs": Select tomograms / tilt series' form and its runner (standard library only; any RELION 5 tilt-series or tomogram set written again, under its own name, without the rows of the tilt series discarded; the choice in `selection.star`, kept on a continue; imports `runner_common.py`), and its Selection view (the input in the tomogram or tilt-series viewer with a Keep column), which saves through `tomoselect_runner.save_selection` |
| `cryo_savanna/runner_common.py`, `cryo_savanna/jobdefs/runner_files.py` | What the runners of the "Additional external jobs" share (standard library only: External job arguments, exit files and output nodes, STAR, MRC headers, environment modules, the programs they run, RELION 5 tomograms), and how the runners and it are copied into a project's `.cryo-savanna/` |
| `cryo_savanna/jobdefs/flags.py`, `jobdefs/help/` | Flags of the program behind each job's "Additional arguments", from `--help` (bundled 5.1.1 texts as fallback) |
| `cryo_savanna/jobdefs/command-flags-5.1.1.json`, `tools/extract_jobdefs/command_flags.py` | The flags each job type writes itself, and the options behind them (generated from RELION's `getCommands*Job`): the job editor's Advanced parameters tab leaves them out |
| `cryo_savanna/ui/flag_panel.py` | The job editor's Advanced parameters tab: the additional arguments and the flags of their program, as rows |
| `cryo_savanna/project/references.py`, `cryo_savanna/ui/references_dialog.py` | Several reference maps of a 3D classification: their list (`references.star` in the job's directory, written by `Pipeliner.add_job`), read back for clones and for the links of the job tree; the dialog that chooses them |
| `cryo_savanna/env/relion_env.py` | Reads `RELION_*` variables the same way RELION does |
| `cryo_savanna/jobdefs/external_jobs.py` | The kinds of External jobs with a form and a runner of cryo-savanna's own (CLI tools, pytom, AreTomo3, tomogram masks, zero-weight particle splits, MemBrain-seg, csparc2star, defocus handedness, miss-alignment, tomogram selection) in one place: which kind a job is, its runner, its form, its main input, the outputs it always writes (declared in the pipeline when the job is added: `Pipeliner._declare_outputs`, `PipelineOps.declare_outputs`, so jobs can be scheduled on them). A new wrapper is one more entry there |
| `cryo_savanna/results/thumbnails.py`, `cryo_savanna/ui/thumbnail_worker.py`, `cryo_savanna/ui/card_thumbnail.py` | The job tree's card thumbnails: what each job type shows (Qt-free, from the files its result views find), the thread that makes them (finished jobs' kept on disk in the image cache folder), and their painting on the cards |
| `cryo_savanna/ui/download.py` | Copy download command (Files tab, job menus): an `rsync`/`scp` command from the Preferences template (`{path}`, `{user}`, `{host}`) on the clipboard, the one thing X11 carries back |
| `cryo_savanna/ui/errors.py` | Errors nothing caught: in the status bar and in `errors.log` of the cache folder, not only in the terminal |
| `cryo_savanna/stamps.py` | `stamp()`: whether a file changed (what every reader and viewer compares before reading again), and `Cache`: the last few results of a slow read, shared by the viewers' threads |
| `cryo_savanna/tools/validate.py` | Checks cryo-savanna against a real RELION install |
| `tools/extract_jobdefs/` | Regenerates the job definitions from a RELION source tree |
| `tools/bundle_help.py` | Regenerates the bundled `--help` texts from the validation dumps and the RELION source |
| `tools/pipeline_ops_ref/` | RELION's own alias/mark/delete/undelete code as a small program, to test `project/ops.py` against |
| `cryo_savanna/project/disk_usage.py`, `cryo_savanna/ui/disk_usage.py` | Project → Disk usage: the size of each job, Trash/ and the rest (as `du`), what RELION's gentle and harsh clean would move (`PipeLine::cleanupJob`), emptying Trash/; and its window |
| `cryo_savanna/project/presets.py`, `cryo_savanna/ui/presets_dialog.py` | Setting presets: the user's named options per job type (`~/.config/cryo-savanna/presets/`), and the editor's save and manage dialogs |
| `cryo_savanna/project/variations.py`, `cryo_savanna/ui/variations_dialog.py` | Variations…: values, ranges, combinations and aliases, and the dialog; the jobs are added by `ui/actions/forms.py` (`_on_submit_many`) |
| `cryo_savanna/env/machine.py` | What a job runs on: this machine's CPUs, RAM and GPUs, or a SLURM node (the submission script's partition, GPUs and memory, then sinfo), looked up in a thread |
| `cryo_savanna/jobdefs/compute_advice.py` | The job editor's suggested MPI processes, threads, pooled particles and GPU ids, and warnings about the values typed |
| `cryo_savanna/jobdefs/box_sizes.py` | Good box sizes (EMAN2's list, cited in NOTICE.md), which options are box sizes, and the job editor's warning |
| `cryo_savanna/project/processes.py` | Force abort: a local job's processes (under the pipeliner cryo-savanna started, or writing to its directory), killed, and the job marked aborted |
| `cryo_savanna/project/failure_hints.py` | Why a job failed: known messages in run.err / run.out, read with the job summaries (`project/summary.py`) |
| `cryo_savanna/project/staleness.py` | Out-of-date jobs: finished jobs whose inputs were written again after they ran, and those after them; the order to run them again in (`Pipeliner.rerun`, Job → Run out-of-date jobs again…) |
| `cryo_savanna/project/gpu_queue.py`, `cryo_savanna/gpu_wait.py` | The local GPU and thread queues: which GPUs and how many threads a run takes, the waiter (standard library only) that holds their locks and becomes the run's relion_pipeliner, the threads of RELION jobs counted from command lines, and the status bar's look at what is in use |
| `cryo_savanna/project/autocontinue.py` | Continuing relion_refine jobs from their last iteration: the editor's Continue, and after the SLURM time limit (`ui/actions/running.py`) |
| `cryo_savanna/project/submit_script.py`, `cryo_savanna/ui/submit_preview.py` | The job editor's "Preview submission script…": the template filled in as RELION does, and its checks |
| `cryo_savanna/project/rebuild.py`, `cryo_savanna/ui/rebuild_dialog.py` | A pipeline rebuilt from job folders (lost `default_pipeline.star`, jobs run from the command line), and its review |
| `cryo_savanna/project/selection.py`, `cryo_savanna/viewers/selectors.py` | Class selection and tilt-image exclusion done in cryo-savanna, writing RELION's files |
| `tools/hooks/`, `tools/install_hooks.sh` | The version of each commit (the date), written by the pre-commit hook |
| `environment.yml`, `environment.lock.yml`, `environment-pyqt5.yml` | conda/mamba environments that install cryo-savanna |
| `bin/cryo-savanna`, `bin/savanna` (a link to it) | Run cryo-savanna from a checkout without installing it (development) |
| `docs/user_guide.md` | The user guide |
| `docs/development.md` | This file |
| `docs/other_relion_versions.md` | How to move cryo-savanna to another RELION release (untested) |
| `tests/fixtures/make_fixtures.py` | Synthetic SPA (beta-gal-like) and tomo (HIV-like) projects |

## Checking against your RELION installation

On a workstation or an HPC login node, with RELION 5.1 loaded and the cryo-savanna env active:

```bash
tools/validate_against_relion.sh
```

It compares the default `job.star` of every job type with what `relion_pipeliner` writes, for
your environment and for the compiled-in defaults. It also runs a few External jobs through
`relion_pipeliner` in a scratch project (add, alias, run, chain, continue, abort, failure, clean,
lock), then two jobs of the CLI tools menu made as the window makes them (`relion_image_handler`
on a small map, the second on the first one's output), then the "Additional external jobs" (AreTomo3 on a
tiny tilt series, tomogram masks on its tomogram, pytom template matching with those masks: AreTomo3 and
pytom are stand-ins that write the files the real ones write, so no GPU is needed), and saves `--help` of
the RELION programs.
Run it from a shell with your cluster's RELION module loaded, so that its `RELION_QSUB_*` settings
are checked too. Nothing is submitted to the queue.

It prints a summary (also in `report.txt`), writes the details to `report.json` and packs
everything into a `.tar.gz`, for a bug report. That archive names the machine it ran on: its host
name (also in the file name), the value of every `RELION_*` variable (queue names and accounts,
template and program paths) and where the RELION programs are installed. Look through
`report.json` first if any of that is private.

## Regenerating job definitions for another RELION version

```bash
git clone --depth 1 --branch 5.1.1 https://github.com/3dem/relion.git /tmp/relion-src
python tools/extract_jobdefs/extract.py /tmp/relion-src -o cryo_savanna/jobdefs/relion-5.1.1.json --version 5.1.1
```

Needs a C++17 compiler. The extractor compiles RELION's own job and window initialisers against
small stand-in classes, so defaults, ranges, help text, tabs and on/off groups come straight from
RELION's code.

Then the flags each job type writes itself (no compiler: it reads the command builders of
`src/pipeline_jobs.cpp`, and the job definitions above for each type's options):

```bash
python tools/extract_jobdefs/command_flags.py /tmp/relion-src -o cryo_savanna/jobdefs/command-flags-5.1.1.json --version 5.1.1
```

The job definitions are only one part: [other_relion_versions.md](other_relion_versions.md) lists
everything that follows 5.1.1 and the steps to move cryo-savanna to another release (untested).
