# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""miss-alignment as two jobs ("Additional external jobs"): deep-learning tilt-series alignment, train (models trained
on the data set, alternating with the alignment they score) and infer (the alignment with easymode's pretrained
models, or a train job's).

Like the pytom jobs (jobdefs/pytom_jobs.py), RELION External jobs (relion.external, tomo): the executable is
"python3 .cryo-savanna/missalign_runner.py train" (or infer; a copy of cryo_savanna/missalign_runner.py in the
project, with the runner_common.py whose helpers it uses), every option of the form goes to External's "Additional
arguments" as ``--key value``, and the form reads them back from there (clone, continue, overwrite). The input
tilt-series set (and an infer job's models from a train job) also go in External's input fields, so the job hangs
under the job it reads from.

miss-alignment itself is run by the runner from its conda environment (``conda run -n <env> miss-alignment ...``):
nothing of it is imported here. Its input is a RELION 5 tilt-series set (converted to Warp's XMLs by the runner, and
the alignment written back as a RELION 5 tilt-series set) or a WarpTools warp_tiltseries/ folder.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from cryo_savanna import missalign_runner as M
from cryo_savanna.env.relion_env import RelionEnv
from cryo_savanna.jobdefs import runner_files
from cryo_savanna.jobdefs.model import Group, JobDefs, OptionDef, Row, Tab
from cryo_savanna.jobdefs.pytom_jobs import (
    CUDA_ENV_VAR,
    EXTERNAL,
    PytomVariant,
    _o,
    _radio,
    _warmed_cuda_module,
    _yn,
    add_running_tab,
    decode,
)
from cryo_savanna.project.jobstar import JobStar
from cryo_savanna.project.pipeline import Pipeline

RUNNER = str(Path(M.__file__).resolve())
RUNNER_IN_PROJECT = ".cryo-savanna/missalign_runner.py"
TRAIN, INFER = M.TRAIN, M.INFER
TITLES = {TRAIN: "miss-alignment training", INFER: "miss-alignment inference"}
DESCRIPTIONS = {
    TRAIN: "Tilt-series alignment with miss-alignment (miss-alignment train): macro-iterations of training a model "
           "that scores reconstructions on the data set, then aligning the tilt series with it, coarse to fine. "
           "RELION 5 tilt series (written back as a RELION tilt-series set) or Warp's",
    INFER: "Tilt-series alignment with miss-alignment's models (miss-alignment infer): easymode's pretrained models "
           "or those of a miss-alignment training job, without training. RELION 5 tilt series (written back as a "
           "RELION tilt-series set) or Warp's",
}
MENU_TEXT = {INFER: "miss-alignment: align tilt series (pretrained models)",
             TRAIN: "miss-alignment: train models and align tilt series"}
ENV_VAR = "CRYO_SAVANNA_MISSALIGN_ENV"  # default conda environment of miss-alignment
SHARED = ("cuda_module", "missalign_env", "conda", "cache_dir", "tmpdir", "cluster_config", "cluster_script",
          "cluster_vars")  # taken from the project's last miss-alignment job
G_RELION, G_WARP, G_TRAINED, G_PRETRAINED = 1, 2, 3, 4


def default_env() -> str:
    return os.environ.get(ENV_VAR, "miss-alignment")


def _input_options(mode: str) -> list[OptionDef]:
    return [
        _radio("input_kind", "Input:", M.INPUT_KINDS, M.RELION_INPUT,
               "RELION tilt series: a RELION 5 tilt-series set with an alignment (an aligned_tilt_series.star or "
               "tomograms.star). Each tilt series becomes a Warp XML with the same projection and its motion-"
               "corrected images are stacked; after the last iteration the alignment is written back as a RELION 5 "
               "tilt-series set (aligned_tilt_series.star) for Reconstruct tomograms. RELION keeps one shift per "
               "tilt: the local image warps of AxB iterations go into the shifts as their mean, the rest is lost. "
               "Warp tilt series: a WarpTools warp_tiltseries/ folder; the aligned XMLs are the result, for "
               "WarpTools (ts_ctf, then ts_reconstruct)."),
        _o("in_tiltseries", "Input aligned tilt series:", "", "A RELION 5 tilt-series set with an alignment "
           "(rlnTomoYTilt, rlnTomoZRot, rlnTomoXShiftAngst, rlnTomoYShiftAngst) and the motion-corrected images "
           "(rlnMicrographName): the aligned_tilt_series.star of an alignment job (AreTomo3, IMOD, RELION's) or a "
           "tomograms.star. miss-alignment refines a coarse alignment: start from patch tracking or AreTomo3, "
           "with the tilt axis right.", kind="inputnode", node_type="TomogramGroupMetadata.star.relion",
           pattern="Tilt-series set STAR file (*.star)"),
        _o("warp_dir", "Warp tilt-series folder:", "", "WarpTools' warp_tiltseries/ folder: a <name>.xml per "
           "tilt series and its stack in tiltstack/<name>/<name>.st (or, with a stack pixel size, Warp's averages "
           "to make it from). The XMLs are copied into the job (the folder is not changed); their "
           "VolumeDimensionsAngstrom should fit the specimen tightly (miss-alignment's update_warp_xml.py). Tilt "
           "series deselected in Warp (UnselectManual) are left as they are.", kind="folder"),
        _o("tomo_names", "Only these tilt series:", "", "rlnTomoName (or XML name) of the tilt series to align, "
           "separated by spaces. Empty: all of them."),
        _o("prepare_stacks", "Stack pixel size (Å):", "10", "miss-alignment's --prepare-stacks: the tilt images "
           "are stacked at this pixel size (10 Å in its examples). Needed for RELION tilt series. For Warp tilt "
           "series, empty uses the stacks of the folder as they are. Stacks already in the job at this size are "
           "not made again on a continue."),
        _o("volume_xy", "Sample size X Y (Å):", "", "Width and height of the volume miss-alignment samples patches "
           "from (VolumeDimensionsAngstrom), in the tomogram's frame. Empty: rlnTomoSizeX and rlnTomoSizeY × the "
           "tilt-series pixel size, else the image's size."),
        _o("thickness", "Sample thickness (Å):", "", "The volume's Z: as tight around the specimen as it allows "
           "(the thickest tilt series' thickness), so that no patches are taken from empty space. Empty: "
           "rlnTomoSizeZ × the tilt-series pixel size (often far thicker than the specimen)."),
        _yn("preprocess", "Cross-correlation pre-alignment?", "No", "Coarse alignment by cross-correlation before "
            "the first iteration (--preprocess); the alignment before it is kept in pre-iter/. Only on a run from "
            "iteration 0."),
    ]


def _iteration_options(mode: str) -> list[OptionDef]:
    pretrained = mode == INFER
    opts = []
    if pretrained:
        opts += [
            _radio("model_source", "Models:", M.MODEL_SOURCES, M.PRETRAINED,
                   "Pretrained: the models from easymode by Mart So-Last (GPL-3.0; trained on 54 data sets: purified "
                   "specimens, cellular and tissue lamellae, whole-cell periphery), downloaded on first use and "
                   "cached; please also cite the easymode preprint. From a train job: the models of a miss-alignment "
                   "training job (iter1/model.ckpt, ...), with the schedule they were trained for."),
            _o("model_run", "Models of a train job:", "", "A miss-alignment training job's "
               "miss_alignment_models.star (its models and their schedule), or a finished training run's folder "
               "with iter1/model.ckpt ... iterN/model.ckpt (then give the schedule).", kind="inputnode",
               node_type="ProcessData.star.missalignment.models",
               pattern="miss-alignment models (miss_alignment_models.star)"),
            _o("cache_dir", "Pretrained model cache:", "", "Where the pretrained models are downloaded to and read "
               "from (MISS_ALIGNMENT_CACHE_DIR; 27 MB). Empty: ~/.cache/miss-alignment. On a cluster whose nodes "
               "have no internet, run 'miss-alignment download-models' on a login node first, to a folder the "
               "nodes can read.", kind="folder"),
        ]
    opts += [
        _o("schedule", "Iteration schedule:", "" if pretrained else M.DEFAULT_SCHEDULE,
           "The macro-iterations, coarse to fine: <downsample>:<alignment> each, separated by spaces. Alignment: "
           "global (a shift per tilt, one pass), anchoring (shifts, iteratively from the most reliable tilts), "
           "spline (a smooth trajectory, then per tilt), AxB (an image warp grid per tilt, e.g. 3x3: local) or "
           "AxBxCxD (a volume warp grid)."
           + (" Empty: the schedule of the models (the pretrained ones': " + M.DEFAULT_SCHEDULE + "). Model iterN "
              "aligns iteration N, so the schedule should be the one the models were trained with."
              if pretrained else " Default: miss-alignment's.")),
        _yn("apply_ctf", "Apply CTF?", "No", "CTF correction in the reconstructions (apply_ctf): about twice the "
            "time, no better alignment (miss-alignment's advice: leave it off). RELION tilt series: from "
            "rlnDefocusU/V/Angle of the tilts and rlnTomoHand."),
        _o("seed", "Random seed:", "45132", "seed."),
        _o("start_iteration", "Start at iteration:", "", "--start-at-iteration (counting from 0). Empty: after the "
           "last iteration finished in this job (0 for a new job), so a continue goes on where the job stopped. 0 "
           "starts again from the input."),
        _o("base_config", "Base config file:", "", "Optional: a miss-alignment config (YAML) with settings the "
           "form does not have; the form's settings are merged into it (they take precedence).", kind="filename",
           pattern="miss-alignment config (*.yaml *.yml)"),
    ]
    return opts


def _training_options() -> list[OptionDef]:
    return [
        _radio("model_architecture", "Model architecture:", M.ARCHITECTURES, "default",
               "model_architecture: the 3D network (default: a compact 3D convolutional network; also its GELU, "
               "wide, deep and ResNet variants)."),
        _o("model_checkpoint", "Initial model:", "", "model_checkpoint: a model (.ckpt) the first iteration starts "
           "from (e.g. a pretrained one). Empty: a new model.", kind="filename", pattern="Model checkpoint (*.ckpt)"),
        _o("loss_margin", "Loss margin:", "0.5", "loss_margin of the triplet ranking loss."),
        _o("learning_rate", "Learning rate:", "0.001", "learning_rate."),
        _o("weight_decay", "Weight decay:", "0.0001", "weight_decay of AdamW (0: none)."),
        _o("max_epochs", "Epochs per iteration:", "30", "max_epochs_per_iteration: the most epochs of training in "
           "each iteration."),
        _o("warmup_steps", "Warm-up steps:", "500", "warmup_steps of the learning rate."),
        _o("lr_milestones", "Learning-rate milestones:", "5 15", "Epochs at which the learning rate is multiplied "
           "by the factor below (multistep_lr_scheduler.milestones), separated by spaces."),
        _o("lr_gamma", "Learning-rate factor:", "0.5", "multistep_lr_scheduler.gamma."),
        _o("batch_size", "Training batch size:", "32", "data_loading.batch_size: split over the training GPUs."),
        _o("patch_size", "Training patch size (px):", "96", "data_loading.patch_size: the reconstructed patches the "
           "model learns from (at the stacks' pixel size × the iteration's downsampling)."),
        _o("steps_per_epoch", "Steps per epoch:", "1000", "data_loading.steps_per_epoch."),
    ]


def _shift_options() -> list[OptionDef]:
    out = []
    for key, label, default, help in (
            ("trajectory", "Trajectories", ("0.5", "10"), "smooth drifts over the tilts ('bananas and birds')"),
            ("jitter", "Jitter", ("0.5", "2"), "random shifts of each tilt"),
            ("outlier", "Outliers", ("0.5", "20"), "a few tilts far off"),
            ("fracture", "Fractures", ("0.5", "20"), "strong shifts of high tilts")):
        out.append(_o(f"{key}_probability", f"{label}: probability:", default[0],
                      f"shift_generation.{key}_probability: how often the misalignments the model learns to "
                      f"recognise include {help}."))
        big = "jitter_max_std" if key == "jitter" else f"{key}_max_shift"
        out.append(_o(big, f"{label}: {'largest SD' if key == 'jitter' else 'largest shift'} (px):", default[1],
                      f"shift_generation.{big}, in pixels of the iteration (larger after downsampling)."))
    return out


def _alignment_options() -> list[OptionDef]:
    return [
        _o("align_patch_size", "Alignment patch size (px):", "96", "tilt_series_alignment.patch_size: as the "
           "training patch size."),
        _o("patch_overlap", "Patch overlap:", "0.1", "tilt_series_alignment.patch_overlap: how much the patches "
           "the alignment is scored on may overlap."),
        _o("align_batch_size", "Alignment batch size:", "32", "tilt_series_alignment.batch_size: patches "
           "reconstructed at once on each GPU: 32 suits a 24 GB GPU; less for smaller GPUs, more for larger ones."),
    ]


def _compute_options(mode: str) -> list[OptionDef]:
    train = mode == TRAIN
    opts = [
        _o("gpu_ids", "GPUs to use:", "0", "The job's GPUs, separated by colons as in RELION (e.g. 0:1:2:3): "
           "miss-alignment is shown only these (CUDA_VISIBLE_DEVICES) and aligns on all of them. Empty: every GPU "
           "the job sees. On a cluster, ids count from 0 among the GPUs the queue gave the job (all on one node: "
           "miss-alignment does not run across nodes)."),
    ]
    if train:
        opts += [
            _o("training_devices", "Training GPUs:", "0", "--training-devices: the GPUs (of those above, by the "
               "same numbers) that train the model, separated by commas; several train together (DDP), the batch "
               "split between them."),
            _o("reconstruction_devices", "Reconstruction workers:", "0", "--reconstruction-devices: a GPU number "
               "per worker that reconstructs training patches, separated by commas; repeat a GPU for several "
               "workers on it. With 4 GPUs: training 0,1 and workers 2,2,2,3,3,3; one large GPU (40 GB or more): "
               "training 0 and workers 0,0,0."),
            _o("dataloaders", "DataLoader workers per training GPU:", "2", "--dataloaders-per-trainer (its examples "
               "use 5). The job needs a CPU per reconstruction worker and per DataLoader worker: reserve as many "
               "threads on the queue (Running tab)."),
            _o("pool_size", "Reconstruction pool size:", "1000", "--pool-size: the most training patches kept on "
               "disk (in the temporary folder below) at once."),
            _o("tmpdir", "Temporary folder:", "", "TMPDIR, where the pool of training patches is written (a few "
               "GB). Empty: the job's TMPDIR, else /tmp. On a cluster, a local scratch disk of the node.",
               kind="folder"),
            _yn("nccl_p2p_disable", "Disable NCCL peer-to-peer?", "No", "NCCL_P2P_DISABLE=1: for training on "
                "several GPUs that hangs ('ProcessGroupNCCL's watchdog got stuck'), on servers whose GPUs sit on "
                "different PCIe switches (nvidia-smi topo -m shows SYS or NODE between them)."),
        ]
    opts += [
        _radio("log_level", "Log level:", M.LOG_LEVELS, "WARNING", "MISS_ALIGNMENT_LOG_LEVEL: INFO or DEBUG for "
               "miss-alignment's own diagnostics (in miss_alignment.log)."),
        _o("more_args", "More miss-alignment arguments:", "", f"Added to the 'miss-alignment {mode}' command line."),
        _o("cuda_module", "CUDA module:", "", "Environment module(s) loaded with 'module load' before "
           "miss-alignment runs (e.g. cuda/12.9; several separated by spaces). Empty: nothing is loaded and "
           "PyTorch uses the CUDA it came with. The default is the CUDA module loaded where cryo-savanna runs, "
           f"else the default CUDA module of 'module avail' (${CUDA_ENV_VAR} overrides it)."),
        _o("missalign_env", "miss-alignment conda environment:", "", "Name (or path, with a /) of the conda "
           "environment where miss-alignment is installed (its README: python 3.12, cuda-toolkit 12.9, torch "
           "2.8.0 and torch-projectors, then pip install miss-alignment): its 'miss-alignment' runs with 'conda "
           "run -n <environment>'. Empty: 'miss-alignment' is on the PATH of the job. The default comes from "
           f"${ENV_VAR}, else 'miss-alignment'."),
        _o("conda", "conda command:", "", "The conda (or mamba) executable for 'conda run'. Empty: $CONDA_EXE where "
           "the job runs, else 'conda' on its PATH. On a cluster, the compute nodes need it too."),
    ]
    return opts


def _cluster_options() -> list[OptionDef]:
    return [
        _o("n_cluster_workers", "Cluster workers:", "", "--n-cluster-workers: the alignment phase (and the stacks, "
           "and the pre-alignment) is spread over this many cluster jobs that miss-alignment submits itself, each "
           "taking tilt series from a shared queue until none are left (a good start: one per GPU node). Empty: "
           "the job's own GPUs do it."),
        _o("cluster_config", "Cluster config (JSON):", "", "MISS_CLUSTER_CONFIG: how to submit, identify and "
           "cancel the cluster jobs (miss-alignment's cluster_example/cluster_config.json).", kind="filename",
           pattern="Cluster config (*.json)"),
        _o("cluster_script", "Cluster worker script:", "", "MISS_CLUSTER_SCRIPT: the submission script template, "
           "{{command}} replaced by the worker's command (miss-alignment's cluster_example/worker.sh).",
           kind="filename", pattern="Script (*.sh)"),
        _o("cluster_vars", "Cluster script variables:", "", "name=value pairs separated by spaces, for the "
           "{{name}} placeholders of the script (MISS_CLUSTER_VAR_<name>), e.g. partition=gpu."),
    ]


def job_options(mode: str) -> tuple[list[OptionDef], list[Tab], dict[int, Group]]:
    if mode not in TITLES:
        raise KeyError(f"no miss-alignment job {mode!r}")
    inputs, iterations = _input_options(mode), _iteration_options(mode)
    alignment, compute, cluster = _alignment_options(), _compute_options(mode), _cluster_options()
    training, shifts = (_training_options(), _shift_options()) if mode == TRAIN else ([], [])
    opts = inputs + iterations + training + shifts + alignment + compute + cluster
    group_of = {"in_tiltseries": G_RELION, "volume_xy": G_RELION, "thickness": G_RELION, "warp_dir": G_WARP,
                "model_run": G_TRAINED, "cache_dir": G_PRETRAINED}

    def rows(options):
        return tuple(Row((o.key,), group=group_of.get(o.key)) for o in options)

    tabs = [Tab("Input", rows(inputs)), Tab("Iterations" if mode == TRAIN else "Models", rows(iterations))]
    if mode == TRAIN:
        tabs += [Tab("Training", rows(training)), Tab("Shifts", rows(shifts))]
    tabs += [Tab("Alignment", rows(alignment)), Tab("Compute", rows(compute)), Tab("Cluster", rows(cluster))]
    groups = {G_RELION: Group(G_RELION, None, "input_kind", M.RELION_INPUT),
              G_WARP: Group(G_WARP, None, "input_kind", M.WARP_INPUT)}
    if mode == INFER:
        groups[G_TRAINED] = Group(G_TRAINED, None, "model_source", M.TRAINED)
        groups[G_PRETRAINED] = Group(G_PRETRAINED, None, "model_source", M.PRETRAINED)
    return opts, tabs, groups


class MissAlignVariant(PytomVariant):
    """A miss-alignment form: a PytomVariant (an own form written to an External job.star) with this runner. Only
    the input of the chosen kind (and an infer job's train job) goes into External's input fields."""

    def _fill_inputs(self, o: dict[str, str], values: dict[str, str], pipeline: Pipeline) -> None:
        v = dict(values)
        if v.get("input_kind", M.RELION_INPUT) != M.RELION_INPUT:
            v["in_tiltseries"] = ""
        if v.get("model_source", M.PRETRAINED) != M.TRAINED:
            v["model_run"] = ""
        super()._fill_inputs(o, v, pipeline)


def runner_command(kind: str) -> str:
    return f"python3 {RUNNER_IN_PROJECT} {kind}"


def missalign_kind(fn_exe: str) -> str | None:
    """train or infer for an External executable made by runner_command, else None."""
    parts = fn_exe.split()
    if len(parts) >= 2 and parts[-1] in M.MODES and \
            any(Path(p.strip("'\"")).name == "missalign_runner.py" for p in parts[:-1]):
        return parts[-1]
    return None


def missalign_kind_of(js: JobStar) -> str | None:
    return missalign_kind(js.options.get("fn_exe", "")) if js.type_label == EXTERNAL else None


def _clean(value: str) -> str | None:
    value = value.strip()
    while value.startswith("./"):
        value = value[2:]
    return value or None


def missalign_main_input(js: JobStar) -> str | None:
    """What a miss-alignment job hangs under: its RELION tilt-series set, else (Warp input) an infer job's
    train job's models; None for Warp input with pretrained models (and for other jobs)."""
    kind = missalign_kind_of(js)
    if kind is None:
        return None
    own, _ = decode(js.options.get("other_args", ""))
    if own.get("input_kind", M.RELION_INPUT) == M.RELION_INPUT:
        return _clean(own.get("in_tiltseries", ""))
    if kind == INFER and own.get("model_source") == M.TRAINED and own.get("model_run", "").endswith(".star"):
        return _clean(own.get("model_run", ""))
    return None


def install_runner(project_dir: str | os.PathLike) -> Path:
    """Put this cryo-savanna's missalign_runner.py and the runner_common.py it imports into the project."""
    return runner_files.install_runner(project_dir, RUNNER, RUNNER_IN_PROJECT)


class MissAlignCatalog:
    """The miss-alignment forms, built once per RELION environment (its queue settings and RELION_QSUB_EXTRA
    fields)."""

    def __init__(self, defs: JobDefs, env: RelionEnv):
        self.defs, self.env = defs, env
        self._cache: dict[str, MissAlignVariant] = {}

    def variant(self, kind: str = INFER) -> MissAlignVariant:
        if kind not in self._cache:
            self._cache[kind] = self._build(kind)
        return self._cache[kind]

    def _build(self, kind: str) -> MissAlignVariant:
        own, tabs, groups = job_options(kind)
        external = self.defs.variant(EXTERNAL, True)
        ext = external.resolved_options(self.env)
        options = {o.key: o for o in own}
        options["missalign_env"] = replace(options["missalign_env"], default=default_env())
        options["cuda_module"] = replace(options["cuda_module"], default=_warmed_cuda_module())
        options["nr_threads"] = replace(ext["nr_threads"], default="8" if kind == TRAIN else "2", help=(
            "CPU threads to reserve on the queue (XXXthreadsXXX in the submission script). miss-alignment runs on "
            "the GPUs; training needs a CPU per reconstruction worker and per DataLoader worker (reconstruction "
            "workers + training GPUs × DataLoader workers: 6 + 2 × 5 = 16 for its 4-GPU example)."))
        tabs, groups = add_running_tab(options, tabs, groups, ext)
        return MissAlignVariant(key=f"missalign:{kind}", label=EXTERNAL, proc_id=external.proc_id,
                                dirname=external.dirname, is_tomo=True, options=options, tabs=tabs, groups=groups,
                                kind=kind, program=TITLES[kind], description=DESCRIPTIONS[kind],
                                own_keys=tuple(o.key for o in own), external=external, env=self.env,
                                fn_exe=runner_command(kind))


def last_settings(project_dir: Path, pipeline: Pipeline | None, jobs: list[str] | None = None) -> dict[str, str]:
    """CUDA module, conda environment and command, model cache, temporary folder and cluster settings of the newest
    miss-alignment job in the project (either kind), so they need typing only once. ``jobs``: the project's
    miss-alignment jobs, when the caller knows them (only those are read)."""
    if pipeline is None:
        return {}
    for name, pr in reversed(list(pipeline.processes.items())):
        if pr.type_label != EXTERNAL or (jobs is not None and name not in jobs):
            continue
        try:
            js = JobStar.read(Path(project_dir) / name / "job.star")
        except (OSError, ValueError, KeyError):
            continue
        if missalign_kind_of(js) is None:
            continue
        own, _ = decode(js.options.get("other_args", ""))
        return {k: own[k] for k in SHARED if k in own}
    return {}


def newest_inputs(pipeline: Pipeline, kind: str) -> dict[str, str]:
    """The newest aligned tilt-series set of the pipeline as the input; for an infer job also the newest train
    job's models (and those as the models)."""
    out: dict[str, str] = {}
    for name in reversed(list(pipeline.nodes)):
        n = pipeline.nodes[name]
        if not n.producer:
            continue
        if "in_tiltseries" not in out and n.kind == "TomogramGroupMetadata" and \
                (name.endswith("aligned_tilt_series.star") or name.endswith("tomograms.star")):
            out["in_tiltseries"] = name
        if kind == INFER and "model_run" not in out and name.endswith(M.MODELS):
            out.update(model_run=name, model_source=M.TRAINED)
    return out


def expected_outputs(js: JobStar, job: str, pipeline: Pipeline | None = None) -> list[tuple[str, str]]:
    """What a miss-alignment job always writes when it succeeds (missalign_runner.run_job): the aligned tilt-series
    set (RELION input), a train job's models, and its summary."""
    o, _ = decode(js.options.get("other_args", ""))
    out = []
    if (o.get("input_kind") or M.RELION_INPUT) == M.RELION_INPUT:
        out.append((job + M.OUT_SET, M.NODE_TILT_SERIES))
    if missalign_kind_of(js) == M.TRAIN:
        out.append((job + M.MODELS, M.NODE_MODELS))
    return out + [(job + M.SUMMARY, M.NODE_SUMMARY)]
