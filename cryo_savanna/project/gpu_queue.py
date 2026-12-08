# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""The local queue: a run of jobs that use GPUs of this machine waits until those GPUs are free, and (the thread
queue) one of jobs that compute with threads here waits until enough of the machine's threads are free (no Qt).

Without it, jobs started at once (Variations…, several Run now) all start on the same GPUs and run out of their
memory. With it, the relion_pipeliner of such a run is started through ``gpu_wait.py``, which waits for the
locks of the run's GPUs and then becomes that relion_pipeliner, keeping them until the run ends (see there).
The locks are files in a folder of this machine's /tmp that every user can write, so runs of everyone on the
machine (with cryo-savanna) wait for each other; RELION's own GUI takes no locks, but its jobs show in
nvidia-smi, which the waiting runs also look at (only RELION jobs there count, native or External: not any other
program on the GPU; see gpu_wait.py).

Which GPUs: those a job's options give it (RELION's "Which GPUs to use", pytom's and AreTomo3's GPU ids),
mapped through CUDA_VISIBLE_DEVICES; every GPU of the machine when they are left empty. Jobs sent to a queue,
and jobs that use no GPU, take none.

How many threads: "Number of MPI procs" x "Number of threads" of the biggest job of the run (they run one after
the other), of the limit set in Preferences (all logical CPUs of this machine by default). Threads of RELION jobs
started without the queue (RELION's GUI, other projects) count too, from their command lines (gpu_wait.py).
Jobs sent to a queue, and jobs with neither option (Import, Subset selection ...), take none.
"""

from __future__ import annotations

import os
import re
import socket
import stat
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from cryo_savanna.project.jobstar import JobStar
from cryo_savanna.relion_consts import job_type_for_label

WAITER = Path(__file__).resolve().parent.parent / "gpu_wait.py"
SHARED_DIR = "/tmp/cryo-savanna-gpu-locks"

_REFINE = {"relion.class2d", "relion.class3d", "relion.refine3d", "relion.initialmodel", "relion.multibody"}


def _yes(o: Mapping[str, str], key: str) -> bool:
    return (o.get(key) or "").strip() == "Yes"


def parse_ids(text: str) -> list[int]:
    """GPU ids as RELION takes them ("0:1,2:3", "0 1"), each once, in order."""
    out: list[int] = []
    for tok in re.split(r"[\s,:;]+", text or ""):
        if tok.isdigit() and int(tok) not in out:
            out.append(int(tok))
    return out


def job_gpu_ids(js: JobStar, queued: bool = False) -> list[int] | None:
    """The GPUs (as the job numbers them) a job uses on this machine: [] for every GPU it sees (the field left
    empty), None when it uses none here (no GPU, or sent to a queue). ``queued``: also for a job sent to a queue
    (the GPUs it uses on the node it gets)."""
    o = js.options
    if _yes(o, "do_queue") and not queued:
        return None
    jt = job_type_for_label(js.type_label)
    t = jt.label if jt is not None else js.type_label
    if t == "relion.external":
        from cryo_savanna.jobdefs import aretomo_jobs, external_jobs, membrain_jobs, missalign_jobs, pytom_jobs
        found = external_jobs.kind_of(js)
        if found is None:
            return None
        family, kind = found
        own, _ = pytom_jobs.decode(o.get("other_args", ""))
        if (family.name, kind) in (("pytom", pytom_jobs.MATCH), ("aretomo", aretomo_jobs.ALIGN),
                                   ("membrain", membrain_jobs.SEGMENT), ("missalign", missalign_jobs.TRAIN),
                                   ("missalign", missalign_jobs.INFER)):
            return parse_ids(own.get("gpu_ids", ""))
        return None
    if t in _REFINE:
        uses = _yes(o, "use_gpu")
    elif t == "relion.autopick":
        uses = _yes(o, "do_topaz") or (_yes(o, "use_gpu") and not _yes(o, "do_log"))
    elif t == "relion.motioncorr":
        uses = not _yes(o, "do_own_motioncor")  # MotionCor2
    elif t == "relion.aligntiltseries":
        uses = _yes(o, "do_aretomo2")
    elif t == "relion.denoisetomo":
        uses = _yes(o, "do_cryocare_train") or _yes(o, "do_cryocare_predict")
    elif "gpu_id" in o:  # DynaMight, ModelAngelo: one GPU
        return parse_ids(o.get("gpu_id", "")) or [0]
    else:
        return None
    return parse_ids(o.get("gpu_ids", "")) if uses else None


def job_threads(js: JobStar) -> int:
    """The threads a job computes with on this machine (MPI processes x threads): 0 when it is sent to a queue or
    has neither option (it does not wait for threads)."""
    o = js.options
    if _yes(o, "do_queue") or ("nr_threads" not in o and "nr_mpi" not in o):
        return 0

    def num(key: str) -> int:
        try:
            return max(1, int(float(o.get(key) or 1)))
        except (ValueError, OverflowError):
            return 1
    return num("nr_mpi") * num("nr_threads")


def cpu_threads() -> int:
    """The logical CPUs this process may run on (its affinity, as in a SLURM allocation), else of the machine."""
    try:
        return len(os.sched_getaffinity(0)) or 1  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _visible(environ: Mapping[str, str]) -> list[str] | None:
    """CUDA_VISIBLE_DEVICES as a list (None: not set: every GPU, by its number)."""
    vis = (environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
    if not vis:
        return None
    if vis in ("NoDevFiles", "-1"):
        return []
    return [v.strip() for v in vis.split(",") if v.strip()]


def count_gpus() -> int:
    """GPUs nvidia-smi lists on this machine (0 when there is none, or no nvidia-smi)."""
    try:
        r = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           stdin=subprocess.DEVNULL, universal_newlines=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(1 for line in r.stdout.splitlines() if line.startswith("GPU ")) if r.returncode == 0 else 0


class GpuQueue:
    """Which GPUs and how many threads a run takes, and the command that waits for them.

    ``gpus``: the GPU queue is on; ``max_threads``: the thread queue's limit (0: off)."""

    def __init__(self, lock_dir: str | os.PathLike | None = None, count: Callable[[], int] = count_gpus,
                 python: str = sys.executable, gpus: bool = True, max_threads: int = 0):
        self._lock_dir = Path(lock_dir) if lock_dir is not None else None
        self._count = count
        self._counted: int | None = None
        self.python = python
        self.gpus = gpus
        self.max_threads = max_threads

    def lock_dir(self) -> Path:
        """The shared folder in /tmp (made writable by everyone, sticky as /tmp), else one in this user's cache."""
        if self._lock_dir is not None:
            return self._lock_dir
        shared = Path(SHARED_DIR)
        try:
            shared.mkdir(exist_ok=True)
            st = shared.lstat()  # a link put there by someone else is not followed
            if stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid():
                shared.chmod(0o1777)
                st = shared.lstat()
            # a folder, sticky as /tmp (no one removes or replaces another user's lock files), that this user can
            # write to; what is in it is opened with care (gpu_wait.open_lock)
            if stat.S_ISDIR(st.st_mode) and st.st_mode & stat.S_ISVTX and os.access(shared, os.W_OK | os.X_OK):
                self._lock_dir = shared
                return shared
        except OSError:
            pass
        own = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "cryo-savanna" / \
            f"gpu-locks-{socket.gethostname()}"
        own.mkdir(parents=True, exist_ok=True)
        self._lock_dir = own
        return own

    def _all(self, environ: Mapping[str, str]) -> list[str]:
        vis = _visible(environ)
        if vis is not None:
            return vis
        if self._counted is None:
            self._counted = self._count()
        return [str(i) for i in range(self._counted or 0)]

    def gpus_of(self, jobstars: Iterable[JobStar], environ: Mapping[str, str]) -> list[str]:
        """The GPUs of this machine (CUDA_VISIBLE_DEVICES' names, else numbers) the jobs take, together."""
        out: list[str] = []
        if not self.gpus:
            return out
        for js in jobstars:
            ids = job_gpu_ids(js)
            if ids is None:
                continue
            every = self._all(environ)
            vis = _visible(environ)
            names = every if not ids else [vis[i] if vis is not None and i < len(vis) else str(i) for i in ids]
            out += [g for g in names if g not in out]
        return out

    def threads_of(self, jobstars: Iterable[JobStar]) -> int:
        """The threads the jobs of a run take (the biggest of them: they run one after the other); 0 when the thread
        queue is off."""
        if self.max_threads <= 0:
            return 0
        return max((job_threads(js) for js in jobstars), default=0)

    def command(self, cmd: list[str], gpus: list[str], label: str, threads: int = 0,
                inputs: Iterable[str] = ()) -> list[str]:
        """``cmd``, started once the files ``inputs`` are there (those of the run's first job: nothing is taken
        while its relion_pipeliner would wait for them) and ``gpus`` and ``threads`` are free (gpu_wait.py).
        Isolated (-I): RELION's environment, which the run gets, may set PYTHONPATH or PYTHONHOME for its own
        Python tools; the relion_pipeliner it becomes still gets all of it."""
        out = [self.python, "-I", str(WAITER), "--locks", str(self.lock_dir())]
        if gpus:
            out += ["--gpus", ",".join(gpus)]
        if threads > 0 and self.max_threads > 0:
            out += ["--threads", str(threads), "--max-threads", str(self.max_threads)]
        for f in inputs:
            out += ["--input", f]
        return out + ["--label", label, "--", *cmd]


def is_waiting(args: list[str] | None) -> bool:
    """Whether a run's process (its command line) is still waiting for its GPUs (not yet its relion_pipeliner)."""
    return args is not None and any(a.endswith("gpu_wait.py") for a in args)


def thread_lock_files(lock_dir: str | os.PathLike, pid: int) -> list[str]:
    """The files by which the run of process ``pid`` holds its threads (gpu_wait.thread_lock_path)."""
    d = Path(lock_dir)
    return [str(f) for f in sorted(d.glob(f"threads-{pid}.lock")) + sorted(d.glob(f"threads-{pid}-*.lock"))]


@dataclass
class Usage:
    """What RELION jobs use of this machine now (the status bar)."""
    threads: int  # taken by runs of the queue, and computing in RELION jobs without it
    thread_limit: int
    gpus: list[str]  # in use (locked by a run of the queue, or with a RELION job on it in nvidia-smi), by number
    gpu_count: int  # of the machine (0: none, or no nvidia-smi)
    detail: str = ""  # who holds what, for a tooltip
    ram_used_gb: float | None = None  # this machine's RAM in use, by every program (None: cannot tell)
    ram_total_gb: float | None = None

    def text(self) -> str:
        out = f"RELION here: {self.threads}/{self.thread_limit} threads"
        if self.gpu_count:
            out += f", {len(self.gpus)}/{self.gpu_count} GPU{'s' if self.gpu_count != 1 else ''}"
        return out

    def ram_text(self) -> str:
        """"RAM 12.34/64.00 GB (19%)"; "" when it cannot be told."""
        if self.ram_used_gb is None or not self.ram_total_gb:
            return ""
        return (f"RAM {self.ram_used_gb:.2f}/{self.ram_total_gb:.2f} GB "
                f"({100 * self.ram_used_gb / self.ram_total_gb:.0f}%)")


def _short(args: str, n: int = 80) -> str:
    return args if len(args) <= n else args[:n - 1] + "…"


def _gpu_lock_held(path: Path) -> bool:
    import errno
    import fcntl
    from cryo_savanna import gpu_wait
    try:
        fd = gpu_wait.open_lock(str(path), os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except OSError as e:
        return e.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES)
    finally:
        os.close(fd)


def usage(queue: GpuQueue, thread_limit: int) -> Usage:
    """One look (a ps, two nvidia-smi, the lock files) at the threads and GPUs RELION jobs use on this machine: of
    anyone, in any project, with the queue or without it; and at its RAM in use (by every program). Slow-ish: off
    the GUI thread."""
    from cryo_savanna import gpu_wait
    from cryo_savanna.env.machine import local_ram_use_gb
    lock_dir = queue.lock_dir()
    table = gpu_wait.process_table()
    ended: list[tuple[int, int, str]] = []
    tracked, untracked, held = gpu_wait.threads_in_use(str(lock_dir), table, ended=ended)
    ids = gpu_wait.gpu_index()  # {uuid: number}
    why: dict[str, list[str]] = {}  # GPU -> what makes it in use
    for n, procs in (gpu_wait.busy_gpu_procs(lambda: table, ids) if ids else {}).items():
        why.setdefault(n, []).extend(f"process {pid} ({_short(args)}), in nvidia-smi" for pid, args in procs)
    files = sorted(lock_dir.glob("gpu-*.lock"))
    looked = gpu_wait.flock_held([str(f) for f in files])  # Linux: without touching the files
    for f in files:
        if looked.get(str(f)) if looked is not None else _gpu_lock_held(f):
            name = f.name[len("gpu-"):-len(".lock")]
            label = gpu_wait.holder(str(lock_dir), name) or "a run"
            why.setdefault(ids.get(name) or name, []).append(f"locked by {label}")
    gpus = sorted(why, key=lambda g: (not g.isdigit(), int(g) if g.isdigit() else 0, g))
    detail = [f"{n} threads: {lab}" for _, n, lab in held]
    if untracked:
        detail.append(f"{untracked} threads: RELION jobs started without the queue (their --j, MPI ranks)")
    detail += [f"{lab or f'process {pid}'}: its run has ended, but processes its jobs left behind still have its "
               f"lock of {n} threads open (only the threads they compute with count)" for pid, n, lab in ended]
    detail += [f"GPU {g}: " + "; ".join(why[g]) for g in gpus]
    ram = local_ram_use_gb()
    return Usage(tracked + untracked, thread_limit, gpus, len(ids), "\n".join(detail),
                 *(ram if ram is not None else (None, None)))
