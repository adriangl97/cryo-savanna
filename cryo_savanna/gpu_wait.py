#!/usr/bin/env python3
# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""cryo-savanna's local queue: wait until the GPUs and threads a run needs on this machine are free, then run a
command that keeps them.

    python3 gpu_wait.py --locks <dir> [--gpus 0,1] [--threads N --max-threads M] [--label <text>]
                        [--input <file> ...] -- <command> ...

Inputs. Nothing is taken while one of the ``--input`` files (those of the run's first job, relative to the
directory it runs in) is not there yet: RELION's pipeliner would wait for them (every 60 s) holding what the run
took, and the job that writes them, in another run, could be waiting for those very threads or GPUs. The wait ends
with an error once a missing input will not come: its job has ended (RELION_JOB_EXIT_SUCCESS, _FAILURE or _ABORTED
in its directory) without writing it, and no process on this machine runs that job or is queued to run it again
(``--RunJobs`` names it, or it is where a process writes: ``--o`` or ``>>``), at two looks in a row.

GPUs. Each GPU has a lock file in <dir> (``gpu-<id>.lock``, the id as CUDA_VISIBLE_DEVICES names it, else its
number). While it waits, a GPU also counts as busy when a RELION job computes on it without a lock (one started
from RELION's own GUI or a script): nvidia-smi lists a compute process there that is part of a RELION job, i.e.
it, or a process it was started by, is a RELION program (relion_refine, relion_run_motioncorr, relion_pipeliner,
the GUI ...) or gives a job directory as where to write (--o Class3D/job012/, ``>> External/job020/run.out``: how
RELION starts its own jobs and External ones, such as AreTomo3 or pytom from cryo-savanna's runners). Any other
program on the GPU (a notebook, a viewer, someone's own script) is not waited for.

Threads. A run that takes N threads (MPI processes x threads of its biggest job) starts once N more fit in M (the
limit of the machine): those taken by other runs of the queue (a ``threads-<pid>.lock`` each, holding how many)
and those of RELION jobs that run without it (RELION's own GUI, other projects, older cryo-savanna runs), counted
from their command lines (``--j N`` of each process of a RELION job, one per MPI rank of a relion_*_mpi without
it; see relion_threads). A run that asks for more than M waits until no RELION job runs here, then oversubscribes.
Looking and taking happen under ``threads.mutex``, so two runs never both take the last free threads.

The command starts once this process holds everything (GPUs and threads together, or nothing: no two runs each
holding half of what the other needs). It is then exec'd in this process, which keeps the locks: the command and
what it starts (RELION's pipeliner and its jobs) hold them until the last of them ends, also when cryo-savanna
has been closed. A run that ends, or is killed, frees its GPUs and threads: nothing is left to clean up. Its threads
are free once its relion_pipeliner has ended, also while what its jobs left behind still has the lock open (then
only the threads those processes compute with count: threads_in_use).

project/gpu_queue.py starts it; standard library only (it runs with the python cryo-savanna runs with, but must
not depend on cryo-savanna's imports: it is started with RELION's environment).
"""

import errno
import fcntl
import os
import re
import stat
import subprocess
import sys
import time

POLL_S = 5.0


THREAD_MUTEX = "threads.mutex"


def _say(text):
    print(" ++++ cryo-savanna local queue: %s" % text, flush=True)


def parse(argv):
    """(lock dir, GPU ids, label, command, threads, thread limit, input files)."""
    usage = ("usage: gpu_wait.py --locks DIR [--gpus 0,1] [--threads N --max-threads M] [--label TEXT] "
             "[--input FILE ...] -- COMMAND ...")
    if "--" not in argv:
        raise SystemExit(usage)
    i = argv.index("--")
    head, cmd = argv[:i], argv[i + 1:]
    opts = {}
    inputs = []
    for k in range(0, len(head) - 1, 2):
        if head[k] == "--input":
            inputs.append(head[k + 1])
        else:
            opts[head[k]] = head[k + 1]
    gpus = [g for g in opts.get("--gpus", "").split(",") if g]
    try:
        threads, limit = int(opts.get("--threads", "0")), int(opts.get("--max-threads", "0"))
    except ValueError:
        raise SystemExit("gpu_wait.py: --threads and --max-threads take whole numbers")
    if threads <= 0 or limit <= 0:
        threads = limit = 0
    if "--locks" not in opts or not (gpus or threads) or not cmd:
        raise SystemExit("gpu_wait.py: --locks, --gpus or --threads, and a command are needed")
    return opts["--locks"], gpus, opts.get("--label", ""), cmd, threads, limit, inputs


def lock_path(lock_dir, gpu):
    """The lock file of a GPU (also read by cryo-savanna's force abort, project/processes.py)."""
    return os.path.join(lock_dir, "gpu-%s.lock" % "".join(c if c.isalnum() or c in "-_" else "_" for c in gpu))


_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def open_lock(path, flags):
    """A lock file of the shared folder, opened without following a symbolic link, and only when it is a plain
    file with one name. Every user of the machine can put files into that folder: a link there named like a lock
    file must not make this process open, truncate or chmod a file of its own user's elsewhere (~/.bashrc)."""
    fd = os.open(path, flags | _NOFOLLOW, 0o666)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise OSError(errno.ELOOP, "not a plain lock file (a link to another file?): remove it", path)
    except BaseException:
        os.close(fd)
        raise
    return fd


def share_lock(fd):
    """A lock file of this user's made writable by every user of the machine (the umask may have taken that away);
    ``fd`` from open_lock (a plain file with one name)."""
    try:
        st = os.fstat(fd)
        if st.st_uid == os.getuid() and st.st_mode & 0o777 != 0o666:
            os.fchmod(fd, 0o666)
    except OSError:
        pass


def try_lock(lock_dir, gpus):
    """File descriptors holding the locks of all ``gpus``, or None (and nothing held) when one is taken."""
    held = []  # type: list[int]
    for gpu in sorted(gpus):
        path = lock_path(lock_dir, gpu)
        try:
            fd = open_lock(path, os.O_RDWR | os.O_CREAT)
        except PermissionError:  # made by another user before files were made writable by all: lockable all the same
            fd = open_lock(path, os.O_RDONLY)
        except OSError:
            for h in held:
                os.close(h)
            raise
        share_lock(fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            os.close(fd)
            for h in held:
                os.close(h)
            if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                return None
            raise
        held.append(fd)
    return held


def flock_held(paths, text=None):
    """{path: whether a process holds an flock on it} from /proc/locks (Linux), without opening or locking the files
    (a look that took the lock for a moment would make a run trying to take it then believe it taken); None
    without /proc/locks."""
    if text is None:
        try:
            with open("/proc/locks") as fh:
                text = fh.read()
        except OSError:
            return None
    exact, inodes = set(), set()
    for line in text.splitlines():  # "1: FLOCK  ADVISORY  WRITE 1234 fd:01:5678 0 EOF"; "1: -> FLOCK ..." waits
        w = line.split()
        if len(w) < 6 or w[1] != "FLOCK":
            continue
        dev = w[5].split(":")
        try:
            exact.add((int(dev[0], 16), int(dev[1], 16), int(dev[2])))
            inodes.add(int(dev[2]))
        except (ValueError, IndexError):
            continue
    out = {}
    for path in paths:
        try:
            st = os.stat(path)
        except OSError:
            out[path] = False
            continue
        key = (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino)
        # btrfs, overlayfs: stat's device is not the one /proc/locks gives (an anonymous one, major 0)
        out[path] = key in exact or (key[0] == 0 and st.st_ino in inodes)
    return out


def holder(lock_dir, gpu):
    """What the lock file of a GPU says holds it (the label written by the run holding it)."""
    try:
        fd = open_lock(lock_path(lock_dir, gpu), os.O_RDONLY)
    except OSError:
        return ""
    with os.fdopen(fd, errors="replace") as fh:
        return fh.read(4096).strip()


def _nvidia_smi(args):
    try:
        r = subprocess.run(["nvidia-smi"] + args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           universal_newlines=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout if r.returncode == 0 else ""


# a RELION program (relion_<name>, also with a path or in `which ...`; RELION's GUI, relion, only as the program
# itself: "relion" as a word is also a tmux or screen session, a module or a conda environment), or a job
# directory given as where to write
RELION_JOB = re.compile(r"(?:^|[\s/`'\"])relion_\w+(?:[\s`'\"]|$)"
                        r"|^(?:\S*/)?relion(?:\s|$)"
                        r"|(?:--o|--odir|\d?>>?)\s*['\"]?(?:\S*/)?[A-Za-z0-9_]+/job\d{3,}/")


class ProcTable(dict):
    """{pid: (parent pid, command line)}, and in ``groups`` {pid: (process group, session)} when ps gave them."""

    def __init__(self, *args, **kw):
        dict.__init__(self, *args, **kw)
        self.groups = {}  # type: dict[int, tuple[int, int]]


def _ps(fields):
    try:
        r = subprocess.run(["ps", "-A", "-ww", "-o", fields], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           universal_newlines=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def process_table():
    """{pid: (parent pid, command line)} of every process of this machine (ps), with their process groups and
    sessions (ProcTable.groups); {} when it cannot be read."""
    out = ProcTable()
    text = _ps("pid=,ppid=,pgid=,sess=,args=")  # sess: the session id on Linux (0 on macOS: no use, no harm)
    if text is not None:
        for line in text.splitlines():
            w = line.split(None, 4)
            if len(w) >= 4 and all(x.isdigit() for x in w[:4]):
                out[int(w[0])] = (int(w[1]), w[4] if len(w) > 4 else "")
                out.groups[int(w[0])] = (int(w[2]), int(w[3]))
        if out:
            return out
    text = _ps("pid=,ppid=,args=") or ""  # a ps without those fields
    for line in text.splitlines():
        w = line.split(None, 2)
        if len(w) >= 2 and w[0].isdigit() and w[1].isdigit():
            out[int(w[0])] = (int(w[1]), w[2] if len(w) > 2 else "")
    return out


def is_relion_job(pid, table):
    """Whether a process is part of a RELION job: it or one of the processes it was started by (as far up as
    the table goes) is a RELION program or writes to a job directory."""
    seen = set()
    while pid in table and pid not in seen and pid > 1:
        seen.add(pid)
        parent, args = table[pid]
        if RELION_JOB.search(args):
            return True
        pid = parent
    return False


def gpu_index():
    """{UUID: number} of the GPUs nvidia-smi lists on this machine; {} when there are none (or no nvidia-smi)."""
    ids = {}
    for line in _nvidia_smi(["--query-gpu=index,uuid", "--format=csv,noheader"]).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            ids[parts[1]] = parts[0]
    return ids


def busy_gpu_procs(table=process_table, ids=None):
    """{GPU number: [(pid, command line)]} of the compute processes of RELION jobs nvidia-smi lists; {} when it
    cannot tell. Other programs computing there do not count. ``ids``: gpu_index(), when already asked."""
    ids = gpu_index() if ids is None else ids
    if not ids:
        return {}
    apps = []
    for line in _nvidia_smi(["--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"]).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0] in ids and parts[1].isdigit():
            apps.append((parts[0], int(parts[1])))
    out = {}  # type: dict[str, list[tuple[int, str]]]
    if apps:
        procs = table()
        for uuid, pid in apps:
            if is_relion_job(pid, procs):
                out.setdefault(ids[uuid], []).append((pid, procs[pid][1] if pid in procs else ""))
    return out


def busy_gpus(table=process_table, ids=None):
    """The GPUs (by number and by UUID) on which nvidia-smi lists a compute process of a RELION job (busy_gpu_procs)."""
    ids = gpu_index() if ids is None else ids
    numbers = set(busy_gpu_procs(table, ids))
    return numbers | {uuid for uuid, n in ids.items() if n in numbers}


# ---------------------------------------------------------------------------- threads
THREADS_ARG = re.compile(r"(?:^|[\s'\"])--j\s+['\"]?(\d+)")
MPI_RANK = re.compile(r"^relion_\w+_mpi$")


def own_threads(args):
    """The threads a process says it computes with: its ``--j N``, else 1 for an MPI rank of a RELION program
    without one (relion_preprocess_mpi ...), else 0."""
    m = THREADS_ARG.search(args)
    if m:
        return int(m.group(1))
    first = args.split(None, 1)[0] if args.strip() else ""
    return 1 if MPI_RANK.match(os.path.basename(first)) else 0


def relion_threads(table, skip=()):
    """The threads RELION jobs of this machine compute with, from their command lines (``table``: process_table()),
    leaving out the processes of the runs ``skip`` (of the queue, which say how many they took): everything under
    them, and everything in their process group or session (each run is the leader of both: Pipeliner.run). RELION
    starts a local job in the background, so the job's processes are not under its run once the shell that started
    them has ended (they are the init's), but stay in its session.

    A job's threads show in several processes: the shell RELION starts it with (sh -c "mpirun -n 4 relion_refine_mpi
    --j 4 ..."), mpirun, its 4 ranks (--j 4 each). Each process counts as the larger of its own threads and those of
    the processes it started, together: 16 here, as RELION's MPI x threads; a runner with --j 8 that starts
    programs without --j counts 8. Only processes that are part of a RELION job (is_relion_job) count."""
    children = {}  # type: dict[int, list[int]]
    for pid, (ppid, _) in table.items():
        if ppid != pid:
            children.setdefault(ppid, []).append(pid)
    own = {}  # type: dict[int, int]
    for pid, (_, args) in table.items():
        n = own_threads(args)
        if n and is_relion_job(pid, table):
            own[pid] = n
    skip = set(skip)
    groups = getattr(table, "groups", {})
    if skip and groups:
        skip |= {pid for pid, (pgid, sid) in groups.items() if pgid in skip or sid in skip}
    total = 0
    value = {}  # type: dict[int, int]
    roots = [pid for pid, (ppid, _) in table.items() if ppid not in table or ppid == pid]
    for root in roots:
        stack = [(root, False)]  # type: list[tuple[int, bool]]
        while stack:  # after its children: a process's value is known once theirs are
            pid, done = stack.pop()
            if pid in skip:
                value[pid] = 0
            elif done:
                value[pid] = max(own.get(pid, 0), sum(value.get(c, 0) for c in children.get(pid, ())))
            elif pid not in value:
                value[pid] = 0  # also guards against a cycle in a table read while processes came and went
                stack.append((pid, True))
                stack.extend((c, False) for c in children.get(pid, ()) if c not in value)
        total += value.get(root, 0)
    return total


def thread_lock_path(lock_dir, pid, k=0):
    """The file by which the run of process ``pid`` holds its threads (also read by cryo-savanna's force abort)."""
    return os.path.join(lock_dir, "threads-%d%s.lock" % (pid, "-%d" % k if k else ""))


def held_threads(lock_dir, clean=False):
    """[(pid, threads, label)] of the runs holding threads now (their lock file is locked). ``clean``: remove the
    files of runs that ended (only under the mutex, which those taking threads hold); otherwise only a look, with
    /proc/locks where there is one (flock_held)."""
    out = []  # type: list[tuple[int, int, str]]
    try:
        names = sorted(os.listdir(lock_dir))
    except OSError:
        return out
    found = [(m, os.path.join(lock_dir, n)) for n in names for m in [re.match(r"^threads-(\d+)(?:-\d+)?\.lock$", n)]
             if m]
    looked = None if clean else flock_held([path for _, path in found])
    for m, path in found:
        try:
            fd = open_lock(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            try:
                if looked is not None:
                    if not looked.get(path):
                        continue
                    raise OSError(errno.EWOULDBLOCK, "held")
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except OSError as e:
                if e.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                    continue
                text = os.read(fd, 4096).decode("utf-8", "replace").strip()
                first = text.split(None, 1)
                if first and first[0].isdigit():
                    out.append((int(m.group(1)), int(first[0]), first[1] if len(first) > 1 else ""))
                continue
            if clean:  # nobody holds it: its run ended
                try:
                    os.unlink(path)
                except OSError:
                    pass
        finally:
            os.close(fd)
    return out


def run_ended(pid, table):
    """Whether the run that took a lock, process ``pid`` (gpu_wait.py, then the command it became: the run's
    relion_pipeliner), has ended: it is gone, or a zombie not yet waited for (``table``: process_table())."""
    if pid in table:
        return "<defunct>" in table[pid][1]
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:  # another user's (PermissionError): there
        pass
    return False


def threads_in_use(lock_dir, table, clean=False, ended=None):
    """(threads taken by runs of the queue, threads of RELION jobs running without it, [(pid, threads, label)]).

    A run holds its threads until its relion_pipeliner ends. RELION starts each job in the background and goes on
    once the job has written its exit file, so the lock, inherited by everything the job started, is still open
    in what the job leaves behind: MPI processes still ending (or hung in MPI_Finalize), a program a job script
    put in the background. Such a lock no longer counts as the run's: those processes count by their command
    lines, as RELION jobs without the queue (0 when they are not RELION programs computing with threads).
    ``ended``: a list, given the [(pid, threads, label)] of those locks."""
    held = held_threads(lock_dir, clean)
    left = [h for h in held if run_ended(h[0], table)]
    held = [h for h in held if h not in left]
    if ended is not None:
        ended.extend(left)
    holders = {pid for pid, _, _ in held}
    # not this process's own: a waiter has started nothing yet, and under cryo-savanna's window are the runs it
    # started (those that took no threads count)
    return sum(n for _, n, _ in held), relion_threads(table, holders), held


def _mutex(lock_dir):
    path = os.path.join(lock_dir, THREAD_MUTEX)
    fd = open_lock(path, os.O_RDONLY | os.O_CREAT)
    share_lock(fd)  # every user of the machine takes it (flock needs no write access)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def try_threads(lock_dir, threads, limit, label, table):
    """(descriptor holding ``threads`` of the ``limit``, None), or (None, why not). ``table``: process_table, or
    what gives it."""
    mutex = _mutex(lock_dir)
    try:
        tracked, untracked, held = threads_in_use(lock_dir, table(), clean=True)
        used = tracked + untracked
        if used + threads > limit and not (threads > limit and used == 0):
            who = "; ".join("%s: %d" % (lab or "process %d" % pid, n) for pid, n, lab in held)
            parts = (["%d by runs of the queue (%s)" % (tracked, who)] if tracked else []) + \
                    (["%d by other RELION jobs" % untracked] if untracked else [])
            why = "%d of %d threads in use (%s), %d needed" % (used, limit, ", ".join(parts), threads)
            if threads > limit:
                why += ": more than the limit, so it waits until no RELION job runs on this machine"
            return None, why
        k = 0
        while True:
            path = thread_lock_path(lock_dir, os.getpid(), k)
            try:
                fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
                break
            except FileExistsError:  # left by an earlier process with this number, of another user
                k += 1
        fcntl.flock(fd, fcntl.LOCK_EX)  # a new file: at most a look at it (held_threads) for a moment
        os.write(fd, ("%d %s (process %d)\n" % (threads, label or "a run", os.getpid())).encode())
        return fd, None
    finally:
        os.close(mutex)


# ---------------------------------------------------------------------------- waiting
class _Once:
    """fn(), called the first time only."""

    def __init__(self, fn):
        self.fn, self.got = fn, None

    def __call__(self):
        if self.got is None:
            self.got = self.fn()
        return self.got


def missing_inputs(inputs):
    """Those of the files ``inputs`` not there yet."""
    return [f for f in inputs if not os.path.exists(f)]


class InputLost(Exception):
    """A missing input whose job has ended without writing it (and nothing runs it again)."""


EXIT_FILES = ("RELION_JOB_EXIT_SUCCESS", "RELION_JOB_EXIT_FAILURE", "RELION_JOB_EXIT_ABORTED")
_JOB_OF = re.compile(r"^(?:\./)?([^/]+/job\d{3,}/)")


def producer(path):
    """The job directory (Type/jobNNN/) a project-relative input file is in, else None."""
    m = _JOB_OF.match(path)
    return m.group(1) if m else None


def ended(job_dir):
    """The exit file a job directory holds (it has ended), else None."""
    for f in EXIT_FILES:
        if os.path.exists(os.path.join(job_dir, f)):
            return f
    return None


def job_pattern(names):
    """A process that runs one of these job names, or is queued to: --RunJobs lists it, or it writes there."""
    alt = "|".join(re.escape(n.rstrip("/")) for n in names)
    return re.compile(r"--RunJobs\s+(?:[^\s-]\S*\s+)*?['\"]?(?:%s)/?(?:['\"\s]|$)" % alt
                      + r"|(?:--o|--odir|\d?>>?)\s*['\"]?(?:%s)/" % alt)


def runs_again(job_dir, table, own=None):
    """Whether a process here (not ``own``) runs ``job_dir`` or is queued to (job_pattern), also by its real name
    when ``job_dir`` is an alias."""
    names = {job_dir}
    try:
        names.add(os.path.relpath(os.path.realpath(job_dir)) + "/")
    except (OSError, ValueError):
        pass
    pattern = job_pattern(names)
    own = os.getpid() if own is None else own
    return any(pid != own and pattern.search(args) for pid, (_parent, args) in table().items())


def lost_inputs(missing, table, own=None):
    """{input: why} of the missing inputs that will not come (see the module's docstring), at this look."""
    out = {}
    table = _Once(table)  # one ps for all of them
    for f in missing:
        job = producer(f)
        how = ended(job) if job else None
        if how and not runs_again(job, table, own):
            out[f] = "%s ended (%s) without writing it, and nothing runs it again" % (job.rstrip("/"), how)
    return out


def wait(lock_dir, gpus, label, poll_s=POLL_S, busy=None, threads=0, max_threads=0, table=process_table,
         inputs=()):
    """Wait until the files ``inputs`` are there, and all ``gpus`` and ``threads`` (of ``max_threads``) are free;
    returns the descriptors holding their locks (inheritable)."""
    said, lost_before = None, {}
    while True:
        missing = missing_inputs(inputs)
        if missing:  # first: nothing is taken while the run could not start its job
            lost = lost_inputs(missing, table)
            gone = {f: why for f, why in lost.items() if f in lost_before}  # two looks in a row: not a run starting
            if gone:
                raise InputLost("; ".join("input %s will not come: %s" % kv for kv in sorted(gone.items())))
            lost_before = lost
            text = "input %s not there yet" % ", ".join(missing)
            if text != said:
                _say("waiting: " + text)
                said = text
            time.sleep(poll_s)
            continue
        table_once = _Once(table)  # one ps per look, for both GPUs and threads
        held = try_lock(lock_dir, gpus) if gpus else []
        why = None
        if held is not None and gpus:
            # free: let go while nvidia-smi and ps are asked (seconds), or the GPUs would look taken all that time
            # (to other runs, and in the status bar of cryo-savanna's windows)
            for fd in held:
                os.close(fd)
            busy_now = busy() if busy is not None else busy_gpus(table_once)
            in_use = [g for g in gpus if g in busy_now]  # once per look (two nvidia-smi and a ps), not once per GPU
            if in_use:
                why = "GPU %s in use by a RELION job started without the GPU queue (nvidia-smi)" % ", ".join(in_use)
            else:
                held = try_lock(lock_dir, gpus)  # None: another run took them meanwhile
        if held is None:
            taken = [g for g in gpus if holder(lock_dir, g)]
            why = "GPU %s in use by %s" % (", ".join(gpus), "; ".join(sorted({holder(lock_dir, g) for g in taken}))
                                            or "another run")
        elif why is None:
            if threads:
                fd, why = try_threads(lock_dir, threads, max_threads, label, table_once)
                if fd is not None:
                    held.append(fd)
            if why is None:
                break
            for fd in held:
                os.close(fd)
        if why != said:
            _say("waiting: " + why)
            said = why
        time.sleep(poll_s)
    for fd in held[:len(gpus)]:
        try:
            os.ftruncate(fd, 0)
            os.write(fd, ("%s (process %d)\n" % (label or "a run", os.getpid())).encode())
        except OSError:  # opened read-only (another user's file): locked, without a label
            pass
    for fd in held:
        os.set_inheritable(fd, True)  # kept by the command, and by what it starts
    got = (["GPU %s" % ", ".join(gpus)] if gpus else []) + \
        (["%d thread%s" % (threads, "s" if threads != 1 else "")] if threads else [])
    _say("%s free: starting" % " and ".join(got))
    if threads > max_threads > 0:
        _say("WARNING: %d threads asked for, more than the %d of the thread queue: this machine is oversubscribed"
             % (threads, max_threads))
    return held


def main(argv):
    lock_dir, gpus, label, cmd, threads, limit, inputs = parse(argv)
    try:
        os.makedirs(lock_dir, exist_ok=True)
    except OSError as e:
        print("gpu_wait.py: cannot make %s: %s" % (lock_dir, e), file=sys.stderr, flush=True)
        return 1
    try:
        wait(lock_dir, gpus, label, threads=threads, max_threads=limit, inputs=inputs)
    except (OSError, InputLost) as e:
        print("gpu_wait.py: %s" % e, file=sys.stderr, flush=True)
        return 1
    try:
        os.execvp(cmd[0], cmd)
    except OSError as e:
        print("gpu_wait.py: cannot start %s: %s" % (cmd[0], e), file=sys.stderr, flush=True)
        return 127
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
