# cryo-savanna user guide

cryo-savanna is an alternative GUI for RELION 5.1 projects. It works on the same files as RELION's own GUI
(`default_pipeline.star`, each job's `job.star`), runs jobs with RELION's `relion_pipeliner`, and can
be used next to RELION's GUI and scripts on the same project.

## Starting

```bash
module load relion          # RELION's programs, relion_pipeliner, its queue settings
conda activate cryo-savanna  
cd /path/to/project
cryo-savanna                      # the project in the current directory
cryo-savanna --project /path/to/project --readonly    # only look: nothing is changed
cryo-savanna --tomo               # the tomography job menu (chosen by itself for tomography projects)
cryo-savanna --print-tree         # no window: the RELION environment and the job tree
savanna                           # short name alias
```

Started in a folder that is not a RELION project (no `default_pipeline.star`), it asks, as RELION's
GUI does, whether to start a new project there; or it can open a different folder, or close. A new
project is made by the installed RELION (`relion --do_projdir`, whose window shows for a second), or,
without `relion` on PATH, by cryo-savanna writing the same files (`.gui_projectdir`, `.TMP_runfiles/`
and an empty `default_pipeline.star`). With `--readonly` no project is started.

A folder that has RELION job folders (`Class2D/job005/` and so on) but no `default_pipeline.star`
(it was lost, or the jobs were run from the command line) is offered a pipeline generated from those
folders instead of a new project. The jobs found are listed for review first: untick a job to leave it out, change its
status, and see in the tooltip which inputs and outputs were found and what is uncertain. The same
happens for **Project → Open project…**.

**Project → Add jobs run outside the pipeline…** does the same for an open project: it lists the job
folders the pipeline does not have (a job run by hand into `Refine3D/job042/`, say), linked to the
jobs whose files they used, and adds the ticked ones. A command run with an output folder of its
own (`relion_refine --o Refine3D/bigbox/run …`) can be added with **Add folder as job…**: the folder
moves to the next free `<Type>/jobNNN/`, and a link is left at its old place (as the job's alias
when it was right inside the type folder), so paths in its files and in other files still work.

Over `ssh -X` it needs no OpenGL; images are reduced to the size they are shown at before they are
sent, so a slow connection stays usable.

## The window

- **List / Tree** (the switch at the right of the toolbar, or Ctrl+1, Ctrl+2). In the list each job sits under the job its main input
  came from: its tomography optimisation set, else its particle set, else the first input of its job
  window (for PostProcess, the half map rather than the mask). To place a job under another of its
  inputs, click "make main input" next to that input in the Overview; "use the default" undoes it.
  The choice is saved in the project (`.cryo-savanna/main_inputs.json`; with `--readonly`, for the
  session only). The tree draws the same links as a graph; references and masks are dashed, for the selected job or for all
  with "All links". With the Tree shown, the toolbar has, after the switch, Fit (Ctrl+0), zoom out and in (or
  the mouse wheel), "All links" and Edit; in a narrow window what does not fit goes in the toolbar's » menu.
  The filter (Ctrl+F) finds jobs by name, alias, type, the program of External jobs, and SLURM state or node;
  the status menu and the ⊘ toggle (hide failed and aborted jobs) narrow it further.
  **Job → Star** (Ctrl+B, or right-click) marks a job with ★ in the list and on its card in the tree;
  the ★ toggle in the filter row shows only the starred jobs and the jobs they come from. Stars are saved in the project
  (`.cryo-savanna/stars.json`, for everyone who opens it; with `--readonly`, for the session only).
- **Thumbnails on the tree's cards**: under the text of each running or finished job's card, a small
  image or plot of what it made, read in the background and kept in the image cache (Preferences → Job
  tree thumbnails: always shown by default; Automatic leaves them out over a remote X11 display, where
  they make panning and zooming the tree slower). A card shows as many as fit its width, at least three. A running job's
  thumbnail follows it (at most every 20 s); scheduled, failed and aborted jobs have none.

  | Job | Thumbnail |
  |---|---|
  | Import (micrographs) | the first micrograph (movies: none) |
  | Motion correction | the newest corrected micrograph; tomography: the zero-tilt image of the newest tilt series |
  | CTF estimation | the newest power spectrum with CTFFIND's fit (tomography: of the zero-tilt image) |
  | Manual / Auto-picking | the newest picked micrograph with its picks |
  | Particle extraction, Particle subtraction, csparc2star | a few particles |
  | 2D classification | the most populated classes of the newest iteration |
  | Subset selection | the selected class averages, most populated first (particle subsets: none) |
  | 3D classification, Initial model | the central slice of each class, most populated first |
  | 3D auto-refine, Reconstruct particle | central slices along X, Y and Z of the map (the newest iteration's while it runs) |
  | Multi-body | the central slice of each body |
  | Post-processing | the corrected FSC with the final resolution |
  | Local resolution | the central slice coloured by local resolution |
  | Mask creation | central slices of the input map with the mask's outline |
  | Bayesian polishing | the newest micrograph with its particles' motion tracks |
  | CTF refinement | the fitted aberration images, else a histogram of the defocus change |
  | Exclude tilt images | tilts of the first tilt series across the range, the excluded ones faded |
  | Align tilt series | the zero-tilt image of the newest tilt series |
  | Reconstruct / Denoise tomograms, AreTomo3 | the central slice of the newest tomogram |
  | Pick tomograms | the newest tomogram's central slice with the picks near it |
  | Extract subtomos | the central slices of a few subtomograms |
  | pytom | the tomogram's central slice with the extracted picks (no extraction: the score map's) |
  | Tomogram masks | a tomogram's central slice with its mask's outline |
  | MemBrain-seg | a tomogram's central slice with its membranes in colour |
  | Defocus handedness | the defocus change against depth of a tilt series, with its fit |
  | miss-alignment (train) | the mean loss over the iterations |
  | Any other job (CLI tools, External, Join star files) | from its first output: a map's central slice, a micrograph set's first micrograph, a tomogram set's newest tomogram |
  | Tomography CtfRefine and Frame alignment, Import tomo, Split, Select tomograms, miss-alignment (infer) | none |
- **Workspaces** group jobs, to work on one part of a project at a time. The drop-down at the start of the filter row picks the one shown: its jobs, with the jobs
  they come from greyed in the list and faded in the tree, which is centred on them. "All jobs" shows
  every job. A job can be in any number of workspaces. **Job → Workspaces** (or right-click) puts the
  selected job in a workspace or takes it out; "Add with downstream jobs" puts it in with every job that
  uses its outputs, directly or not.
  The **Workspace** menu (and the drop-down) makes, renames and deletes them; deleting one leaves its
  jobs in the project. Workspaces are saved in the project (`.cryo-savanna/workspaces.json`, for
  everyone who opens it; with `--readonly`, for the session only).
- **Arranging the tree by hand:** **Edit** at the end of the toolbar (or View → Tree layout) lets you
  drag cards; a bar above the tree has the tools and a reminder of what the mouse does. The selected cards move together, snapping to the edges and middles of the
  cards in view, with dashed guides (hold Alt to place freely). Drag on empty space to select the
  cards in a box, Ctrl/Shift+click to add or take one, and pan with the middle button or Space+drag.
  While editing, **Undo**/**Redo** (Ctrl+Z, Ctrl+Shift+Z, with the tree focused) step through the
  changes; **Reset selected** puts the selected cards back as the automatic layout has them, below
  the card of the job they come from wherever it now is; **Reset all…** goes back to the automatic
  layout. **Done** saves the arrangement for the project (`.cryo-savanna/layout.json`, for everyone who
  opens it; with `--readonly`, for the session only); **Cancel** discards the changes; turning Edit off
  asks which. One arrangement serves every workspace.
- **A job's window: double-click the job** in the list or the tree (or select it and press Ctrl+Return). At the top: Overview (status, results, inputs and outputs with
  links to the jobs that made or used them, SLURM history; a link opens that job's window), Options (the
  job's settings, changed ones in bold), then its results (below). ⧉ or Ctrl+Shift+P opens a result in a
  window of its own. At the bottom: its logs, run.out, run.err, note.txt, following the running job. The
  windows close when another project is opened.
  To have them on the right of the main window instead, following the selected job, as before: Preferences →
  Job overview and results.
- **Status bar:** job counts, when the project was last read, SLURM queue counts.

The window follows the project: jobs started from RELION's GUI or a script show up within the
polling interval (Preferences, or `--poll`), and views of running jobs read new files as they come.

## Running jobs

- **New job** (toolbar, Job menu, right-click): RELION's job list, SPA or tomography, then the other programs
  (see Additional external jobs below) and RELION's command-line tools (see CLI tools below). Type in its search
  field to narrow the list (command-line tools too); Enter starts the first match. "Recent" at the top lists
  the job types started last (kept for every project). The job
  editor (Ctrl+E) opens docked on the right of the main window (or in its own window: Preferences → Job
  editor; an open editor moves at once), only while a job is made, cloned, continued or overwritten: it
  closes once the job it runs has started, and Close, Esc or the dock's ✕ hide it (Ctrl+E shows it again,
  as it was filled in). The dock can be dragged to another side or floated. It has RELION's tabs and options, with its help below; changed options are marked,
  "Defaults" resets them. New jobs start from the settings last used in this project, like RELION.
- **Drag a job onto an input field** of the job editor, from the list or the tree, to fill it with that job's
  output. While you drag, the fields the job has an output for are tinted. The field takes the output of
  its type (an input node), the output file its pattern takes (a file), or the job's directory (a folder);
  when several fit (the four maps of a 3D classification), a menu lets you choose one.
- While the job editor is open, the jobs its inputs come from are marked: a tinted row in bold in the
  List, a magenta frame in the Tree with a badge naming the field ("⇢ Reference map"). An input counts
  when its field is in use (not greyed out) and names an output of a job, or a file in a job's directory
  (by its name, its alias or its full path). The marks follow the fields as you change them, and go when the
  editor closes.
- **Advanced parameters** (the last tab of RELION's job types): "Additional arguments" at the top, then every
  flag of the program that gets them, by the sections of its `--help`, as rows like those of the other tabs: a Yes/No for a switch, a field with the program's default for a
  value. A flag changed from its default is added to the arguments and shown in bold; typing in the box fills
  in the rows. Flags the job writes itself are not listed.
- **Several reference maps** (3D classification, SPA and tomography): *Several…* next to "Reference map:"
  lists the maps of the pipeline (and *Add files…*); tick two or more, and each starts one class, in the order
  shown (numbered; Up / Down or drag to change it). *Number of classes* is set to how many there are. When the
  job is added, cryo-savanna writes their list to `references.star` in the job's directory
  (`_rlnReferenceImage`, which relion_refine reads as one class per map; no other option is needed) and
  "Reference map:" names that file. A clone, an overwrite or the next new job of this type starts from the same
  maps. The jobs of the maps are linked to the classification in the tree and the graph, and marked while the
  editor is open.
- **Setting presets** (job editor, next to "Defaults"): named settings of a job type, kept for you
  (`~/.config/cryo-savanna/presets/`, or `$CRYO_SAVANNA_CONFIG`), for every project. *Save current settings
  as…* lists the options: those changed from RELION's default are ticked, inputs (input nodes, files,
  folders) are not. Loading a preset keeps the inputs of the form, sets every other option to RELION's
  default, then the preset's options; *Update “‹preset›”* saves the form's values into the loaded one.
  *Manage presets…* renames, copies and deletes presets, and edits, adds or removes their options. Options
  of another RELION version are kept, and skipped when loading. Not when continuing a job (only some
  options can change then).
- **Variations…** (job editor, new jobs): choose options and their values: a list (`3, 4, 5`), a range
  (`2:8:2`), the choices of a Yes/No or menu option, or input nodes. Every combination becomes a job,
  with an alias from its values (`Class2D_K50_T2`, editable; the tags too). *Schedule all* adds them as
  scheduled jobs; *Run all now* starts each in its own `relion_pipeliner`, so they run side by side (it
  asks first when several would run on this machine rather than the queue). Above 20 jobs it asks again as a safety measure.
- **Clone** (Ctrl+D), **Continue**, **Overwrite** (the job goes to Trash/ and runs again in the same
  directory with new settings, **Schedule**, **Run scheduled** (Ctrl+R), **Stop runs** (a repeating run stops after its
  current job. A run that waits for the input files of its next job stops now, and the job stays
  Scheduled,
  **Abort** (see below), **Clean**,
  **Set alias** (F2), **Star** (Ctrl+B), **Mark as finished / failed**, **Delete** (Del, to Trash/), **Undelete**.
  Trash/ keeps one copy per job directory: overwriting or deleting a job whose earlier version is
  already there (after an overwrite) deletes that version for good, and the confirmation says so.
  A job whose directory was removed by hand can still be deleted (there is then nothing to undelete).
  A Class2D, Class3D, Refine3D or InitialModel job that has not written an iteration yet can be
  marked failed (RELION refuses, and leaves it Running, so that only Delete is left); it can then be
  overwritten, and the jobs scheduled after it stay linked to it. Marking it finished is refused.
  In a project shared by a group, files must be group-writable: cryo-savanna, like RELION, does
  not change a file (the pipeline, a job.star) that you cannot write.
- **Abort** of a job that runs on this machine (not in a queue) offers two ways. *Ask it to stop* is
  RELION's abort: the program stops at its next check and saves what it can. *Force abort…* kills it now:
  cryo-savanna lists the job's processes on this machine (those under the relion_pipeliner it started,
  and any of yours whose command line writes to the job's directory: `--o`, `--odir`, `--part_dir` or
  `>> run.out`, as RELION starts them, also from its own GUI), asks before it kills them (SIGTERM, then
  SIGKILL after 5 s), and marks the job aborted (RELION_JOB_EXIT_ABORTED, and a line at the end of run.err),
  so a run of several jobs stops as for an abort. Files the job was writing may be left incomplete. A job
  started on another machine is force-aborted from a cryo-savanna there. When no process of the job is left
  but the relion_pipeliner that ran it still waits for it, Force abort (and Overwrite) offers to end that
  run: the job's RELION_JOB_EXIT_ABORTED is written, and its relion_pipeliner is stopped (under the pipeline
  lock) if it does not end by itself within 30 s.
- **CLI tools** (menu bar, and New job → RELION command-line tools): RELION programs that RELION's GUI has no job for (relion_image_handler,
  relion_reconstruct, …) as job forms; they run as External jobs and appear in the pipeline.
  With MPI they run locally only, with at most RELION_ERROR_LOCAL_MPI processes (default 32), as
  RELION allows for its own local jobs. Abort asks the program to stop; one that has not stopped
  after 30 s is terminated, and killed 30 s later.
- **Additional external jobs** (New job → Other programs, and the menu bar): programs that are not RELION's, run as External
  jobs and in the pipeline like any job. See [pytom template matching](#pytom-template-matching),
  [Tomogram masks](#tomogram-masks-for-pytom), [AreTomo3](#aretomo3-tilt-series-alignment-and-reconstruction),
  [Defocus handedness](#defocus-handedness-rlntomohand-from-ctf-patches),
  [Select tomograms / tilt series](#select-tomograms--tilt-series), [Split off zero-weight particles](#split-off-zero-weight-particles) and
  [CryoSPARC particles to RELION](#cryosparc-particles-to-relion-pyem-csparc2star).
- **Queue:** "Submit to queue" uses the queue settings of the loaded RELION module (RELION_QSUB_*).
  On a SLURM cluster the list shows each queued job's state (queued and why, or running where and
  for how long), Abort can cancel it with scancel, and jobs that SLURM ended without RELION noticing
  (time limit, memory, node failure, scancel elsewhere) are marked failed, or aborted when cancelled:
  cryo-savanna writes the exit file their program would have written (RELION_JOB_EXIT_FAILURE or
  _ABORTED) and says why at the end of run.err, so RELION's GUI and a relion_pipeliner waiting for
  the job see it too. With `--readonly` nothing is written: they are marked red in the Queue column.
  A SLURM job that ended before the job was last sent to the queue (an earlier run's) does not count. cryo-savanna finds a job's SLURM jobs by their name, their
  output file, and the sbatch lines of the runs it started; for jobs that ran while it was not
  looking, by sacct's submit line (newer SLURM releases only). A submit template with
  `#SBATCH --job-name=XXXnameXXX` (RELION fills in the job directory) makes this direct, and squeue
  readable for everyone.
- **Preview submission script…** (job editor, under "Standard submission script", while "Submit to queue?"
  is Yes).
- **Time left**: a running Class2D, Class3D or InitialModel job shows, after its iteration and how long it has
  run, how long it has left (`iter 12/25 · 1 h 05 min · ~40 min left`), at the pace of its last few
  iterations. Refine3D and
  MultiBody run until they converge: they show the time per iteration instead (`~6 min/iter`). AreTomo3 and
  pytom template matching show the tilt series or tomograms done and the time the rest may take. Every other RELION
  job shows what RELION's own progress bar in run.out estimates (`~12 min left in this step`): for a program
  with several steps (CTF refinement, ...), only the step it is at.
- **Out of date**: a finished job whose input was written again after it ran (the job that made it was
  continued, overwritten and run again, or a selection was saved again), or whose input job is being run
  again, shows "out of date" with its status in the List, on its card in the Tree and in the Overview, which
  says why. **Job → Run out-of-date jobs again…** lists them: each job ticked is overwritten (its files go to
  Trash/, as Overwrite does) and runs again with its own settings, all in one run, each after the jobs it
  reads from. Interactive jobs (manual picking, a selection made in a window) are listed but not run, run
  them again by hand. Only jobs with RELION's exit file are looked at (not those marked finished by hand),
  and inputs from imported files do not count.
- **Continuing after the SLURM time limit**: a Class2D, Class3D, InitialModel, Refine3D or MultiBody job that
  SLURM ended at its time limit is marked failed (see Queue above). **Continue…** then has "Continue from
  here" filled in with the last iteration it finished (the same for any continue of these jobs). With
  Preferences → SLURM → "Continue jobs that hit the SLURM time limit", cryo-savanna continues it itself,
  once the run that sent it to the queue has seen it fail, with the same settings, at most 3 times per run
  of the job (`.cryo-savanna/auto_continue.json`), and says so at the end of run.err. Only while
  cryo-savanna is open and looks at the queue.
- **Local GPU queue** (Preferences, on by default): jobs that use GPUs of this machine (not sent to a queue)
  and are started while another run of cryo-savanna uses those GPUs, or
  while nvidia-smi shows a RELION job computing on them (one started from RELION's own GUI or a script: a
  RELION program, or a program started by an External job, such as AreTomo3 or pytom), wait for them. Any other
  program on the GPU is not waited for. Such a job shows
  "Scheduled · waiting for a GPU", its run says which GPUs it waits for in the Overview, and Job → Stop
  runs… stops it (the job stays Scheduled). It starts when the GPUs are free, also when cryo-savanna is
  closed. A run takes nothing while an input file of its first job is not there yet ("waiting for input"). It
  gives up, and says why in its log, once that input's job has ended (succeeded, failed or aborted) without
  writing it and nothing on this machine runs that job again or is queued to. The job stays Scheduled.
  The locks are files in `/tmp/cryo-savanna-gpu-locks/` (else in
  `~/.cache/cryo-savanna/`), released when the run's processes end, so nothing is left to clean up.
- **Local thread queue** (Preferences, on by default): jobs that run on this machine (not sent to a queue)
  and have "Number of MPI procs" or "Number of threads" take MPI procs × threads of a limit (all logical CPUs of
  the machine by default; Preferences → Local thread queue → Limit). A run of several jobs takes what its
  biggest job takes. Started while too few threads are free, a job waits: it shows "Scheduled · waiting for
  threads" (or "waiting for GPU/threads" when it also waits for GPUs: it takes both at once, or neither), its
  run says how many threads it waits for in the Overview, and Job → Stop runs… stops it. In use are the threads
  other runs of cryo-savanna took (of anyone on the machine, in any project) and those of RELION jobs started
  without it (RELION's own GUI, a script, an older cryo-savanna), counted from their command lines: `--j N` of
  each process of a RELION job, one per MPI rank of a `relion_*_mpi` program without `--j`. Jobs with neither
  option (Import, Subset selection, Join star files…) never wait. A job that asks for more threads than the limit
  waits until no RELION job runs on this machine, then starts and oversubscribes it: cryo-savanna warns when it
  is started, and its run.out says so. The threads are held by a `threads-<pid>.lock` file next to the GPU locks,
  released when the run's relion_pipeliner ends (processes its jobs leave behind count only by their own `--j`).
- **Threads, GPUs and RAM in use** (Preferences → Status bar, on by default): the status bar shows, next to
  "updated HH:MM:SS", the threads RELION jobs use on this machine out of the thread queue's limit, and how many
  of its GPUs are in use (locked by a run of the queue, or with a RELION job on them in nvidia-smi), looked at
  every 10 s, and the machine's RAM in use (by every program, not only RELION) of its total, as
  "RAM 12.34/64.00 GB (19%)" (GB of 1024³ bytes).
  Its tooltip says which runs hold the threads and GPUs.

## Box sizes

Some box sizes make the FFTs, and so a job and every job that uses its particles, much faster than others
(128 px is almost twice as fast as 122 px). Under a box size in pixels that is not on
[EMAN2's list of good box sizes](https://blake.bcm.edu/emanwiki/doku.php?id=eman2:boxsize), the job editor
warns and gives the closest good sizes below and above it, and Run / Schedule ask before going on. The list is cited in NOTICE.md.

## MPI processes, threads and pooled particles

Under the compute options (the GPUs on the Compute tab, the threads on the Running tab) the job editor
suggests the number of MPI processes, threads and pooled particles for what the job will run on, with
**Apply** to put them in. Below it,
in orange, the values in the form that RELION will refuse or that waste the machine: VDAM with MPI, an even
MPI count for 3D auto-refine, more MPI × threads than there are CPUs, GPU ids the machine does not have,
more followers than may fit in GPU memory or RAM.

## Why a job failed

For a failed job, the Overview shows **Likely cause** under its status, and the tree its first one in the
card's tooltip: known messages at the end of run.err and run.out (RELION 5.1.1's own errors, CUDA, MPI,
SLURM, and cryo-savanna's runners), each with a one-line hint and a link to the log line it comes from:
GPU or RAM out of memory, wrong GPU ids, the queue's time limit, a failed node, a full disk, permission
denied, too few MPI processes, a mask or pixel size that does not fit, no particles left, a missing input
file, a missing Python module, a crash, a particle with all-zero weights (see
[Split off zero-weight particles](#split-off-zero-weight-particles)). When none matches, it shows RELION's
own error message.

## Disk usage

**Project → Disk usage…** measures the project in the background, as `du` does: the space files take on
disk, links not followed (the movies an Import job links to are not counted) and hard-linked files
counted once. On a large project on a network file system this takes a while; the window stays usable
meanwhile, and **Refresh** measures again.

- **Jobs**: each job of the pipeline with its size and number of files, and what a **gentle** or
  **harsh** clean would move. These follow RELION's own rules (`relion_pipeliner --gentle_clean` /
  `--harsh_clean`): only jobs that finished successfully are cleaned, and some types never are (Import,
  ManualPick, Select, MaskCreate, JoinStar, LocalRes; "—" in the table). Class2D, Class3D, Refine3D,
  InitialModel and MultiBody lose every iteration but the last one and those the pipeline uses;
  MotionCorr's gentle clean takes its logs and harsh its micrographs; Extract's harsh clean takes the
  particle stacks, so the jobs that use them cannot run again. Select jobs and **Clean (gentle)** or
  **Clean (harsh)** cleans them, one after another, through `relion_pipeliner`. A job with a
  `NO_HARSH_CLEAN` file is left out of harsh cleaning, as RELION's own "clean all" does. Double-click a
  job to select it in the main window.
- **By type**: the same, added up per job type, with Trash/ and the other files, as a share of the
  project.
- **Trash**: what is in Trash/, one entry per job: a deleted job (it can be undeleted), the earlier run
  of an overwritten job, or the files cleaned from a job.
- **Other files**: everything that is neither a job of the pipeline nor in Trash/ (job folders run
  outside the pipeline, links, files at the top of the project).

RELION does not delete what it cleans: it moves it to Trash/, where it takes as much space as before.
The space comes free only when Trash/ is emptied: select entries on the Trash tab and **Empty
selected…**, or **Empty Trash/…** for all of them. This deletes them for good. The confirmation lists
what goes, and names the deleted jobs that can then no longer be undeleted. With `--readonly` the
window only shows.

## Results

Each job gets the tabs that fit what it made:

| Tab | For | What |
|---|---|---|
| Micrographs / Movies | Import, MotionCorr, CtfFind, Select | List with per-micrograph values (sort, filter); the image, zoomable to full detail; CTF spectrum, motion track |
| Picks / On micrographs | AutoPick, ManualPick, Extract, and any job with particles (Class2D, Class3D, InitialModel, Refine3D, Select, CtfRefine, Polish, ...) | Particles as circles; FOM threshold, circle size; for particles of several classes, which classes to show (any set of them, each in its own colour); Polish also draws each particle's track over the movie frames, magnified (×20 by default) |
| Frame weights | Polish | The B-factor and the scale (Guinier intercept) of each movie frame, from bfactors.star |
| CTF / Motion plots | CtfFind, MotionCorr | Histograms or scatter; a clicked point shows its micrograph |
| Classes | Class2D, Class3D, InitialModel, Select | Class averages (or central sections) per iteration; sort, size, select |
| Particles | any particle file | Paged grid |
| Maps | InitialModel … LocalRes, Subtract (its mask on the map), any map | Three sections or projections, 3D surface (drag to rotate as in ChimeraX), mask outline, local-resolution colours, Open in ChimeraX; while a 3D job runs, its latest iteration's maps, updated as new iterations are written; the Iteration menu shows any earlier iteration |
| FSC | Refine3D, MultiBody, PostProcess, tomography Reconstruct particle | Gold-standard FSC of the half maps; PostProcess also the Guinier plot; Reconstruct particle: the FSC of its half maps without a mask, computed by cryo-savanna, with its 0.143 resolution |
| Local resolution | LocalRes | Histogram of the local resolution inside the mask (RELION or ResMap), with its median and 5–95% range |
| Flexibility | MultiBody (flexibility analysis) | Variance explained by each principal component (and cumulative), and the histogram of the particles' projections on each of the first six |
| Components | MultiBody (flexibility analysis) | The maps relion_flex_analyse made along the first components (analyse_component*_bin*.mrc) |
| Convergence | Class2D, Class3D, InitialModel, Refine3D, MultiBody | Resolution, class occupancy, accuracies and changes per iteration |
| Angular distribution | Refine3D, Class3D, InitialModel, MultiBody | The particles' viewing directions as a 2D map (tilt against rot), and in 3D: the map's surface with RELION's .bild cylinders around it (longer and redder: more particles), for the final map or any iteration and class; drag to rotate, wheel to zoom |
| CTF refinement | CtfRefine | What the job fitted; mean, spread and range of the particles' defocus, astigmatism, B-factor and scale changes; per optics group beam tilt, magnification anisotropy and overall magnification (flagged when it changes the pixel size) and the Zernike coefficients, before and after; Open logfile.pdf |
| Per-particle CTF | CtfRefine | Histograms or scatter of the new values and of their changes from the input particles; the particles of a micrograph at their positions, coloured by a value (as RELION's per-micrograph plots); the mean change on every micrograph (click one to show it) |
| Aberrations | CtfRefine | Per optics group, the phase differences in Fourier space for beam tilt and trefoil, 4th-order aberrations and the magnification displacements: observed, fitted and residuals, at ±1 rad or ±π |
| Tilt series | tomography Import … AlignTiltSeries, CtfRefine, Polish | Tilt series, their tilts and values, the tilt image and CTF spectrum, values against tilt angle; tomography CtfRefine and Polish also show how much each tilt's defocus, shifts and angles changed from the job's input (per tilt, against the tilt angle, and the median per tilt series), and the CTF scale |
| Tomograms / Picks | ReconstructTomograms, Denoise, Pick, Extract, Class3D | Z slab with side views, denoised and raw side by side, particles where the slab cuts them (of the classes chosen) |
| Scores | pytom template matching | Every tomogram's status (pending, running, done, failed), that of its extraction, run time and pytom's search statistics, updated as the job goes; the score histogram of the tomogram chosen (with the score Gaussian noise passes once) and the maximum projection of its score map along z |
| Tomograms | pytom template matching | The tomograms and their score maps, Z slab and side views, one beside the other |
| Thresholds | pytom extraction | The threshold of each tomogram (or one for all, or for all the same fraction of each one's automatic cut-off), as a line to drag on the histogram of its candidates' scores, with the particles above it on the tomogram, for the tomograms extracted so far; also the maximum number of particles of each tomogram, for a continue of the job; Save rewrites particles.star (and the job's options) |
| pytom plots | pytom extraction | pytom's own SVG plots (extraction histograms, tophat filter, ROC) |
| Masks | Tomogram masks | The mask of each tomogram drawn on it: a polygon on the XY slab, through all Z or between two (tilted) planes dragged in the side views; one mask for all tomograms, or each its own; Save rewrites the masks |
| Tomograms, Tilt series, AreTomo3 | AreTomo3 | The tomograms and the aligned tilt series done so far, updated as the job goes; the AreTomo3 tab plots each tilt series' thickness, tilt axis, dark tilts and CTF resolution, with its status |
| Files | every job | Every file: STAR tables (with plots), images, stacks, volumes, text |

"Open in napari" starts RELION's own `relion_python_tomo_view`; "Open in ChimeraX" starts
ChimeraX (from PATH, Preferences, or `$CRYO_SAVANNA_CHIMERAX`).

### Downloading files to your own machine

- In the Files tab: the button under the file list, or the list's right-click menu, for the files and
  folders selected (Ctrl+click, Shift+click for several; a folder comes whole); with none selected, the
  job's folder.
- For a whole job: its right-click menu in the list or the tree, or Job → Copy download command.

The command comes from Preferences → Download command. By default
`rsync -avP {user}@{host}:{path} .`, with your login name and this machine's name. Symbolic links are
followed. On XQuartz, the X11 clipboard reaches the
Mac's when "Enable syncing" is on (XQuartz → Settings → Pasteboard, the default).

Paths with a space, a quote or other characters a shell treats specially are quoted for your terminal,
but rsync older than 3.2.4 (macOS's own rsync too) and scp in legacy mode hand `host:path` to the
cluster's shell, which reads such a path again: the copy fails, or, with `$`, `` ` ``, `;` and the like in a
file name, runs part of it as a command there. cryo-savanna warns before it copies such a command.

## Selecting classes and tilt images

The interactive steps of two RELION jobs can be done in cryo-savanna. In the job editor, the Running
tab's "Selection window" chooses cryo-savanna's selector (the default) or RELION's own relion_display /
napari tool for Run now; scheduled jobs always run RELION's tool:

- **Select** (interactive, on a Class2D/Class3D/InitialModel optimiser or model file): click classes
  to select them, as in relion_display; sort them, select all/none/invert, recenter class averages,
  regroup particles. Start it with "Select classes…" on a job's Classes tab, or with Run in the
  editor for an interactive Select job.
- **Exclude tilt images**: ↑/↓ moves through the tilts (sorted by tilt angle), Enter or Space keeps
  or excludes one, [ and ] change tilt series. Start it with "Exclude tilt images…" on a Tilt series
  tab, or with Run in the editor.

**Save selection** (Ctrl+S) adds the job through relion_pipeliner, writes the files RELION's tools
write (Select: particles.star, class_averages.star, backup_selection.star; Exclude tilt images:
selected_tilt_series.star and tilt_series/*.star) and marks the job finished, so later jobs use it
as any RELION job.

**Select on tomography particles** (interactive or not, run here or by RELION) also gets an
`optimisation_set.star` (`optimisation_set_split<N>.star` for each subset), which RELION's Select does
not write.

The job's **Selection** tab shows what it chose, in the same view as the selection window but
read-only: all classes with the selected ones highlighted (and how many particles they hold), or
every tilt image with its Keep mark, excluded ones red and as lines in the plots. Clicks there change
nothing. **Change selection…** (top right of that tab), or Continue, opens the selection window
again and rewrites the job's files; the tab follows. Selections saved by relion_display or napari
show the same way.

## Aditional external jobs 

### pytom template matching

[pytom-match-pick](https://github.com/SBC-Utrecht/pytom-match-pick) finds particles in tomograms by
template matching on GPUs. cryo-savanna runs its programs as one RELION External job, from
**Additional external jobs → pytom: template matching and extraction**: each tomogram is extracted as
soon as it is matched. pytom does not come with cryo-savanna; install it in a conda environment
of its own, and give the environment's name (or path) in the job's
Compute tab. Its programs then run with `conda run -n <environment>`; leave the name empty when they
are on the PATH already. `$CRYO_SAVANNA_PYTOM_ENV` sets the default name, and a new job
takes the environment of the project's last pytom job.

**Template matching** (`pytom_match_template.py`):

- *Inputs and template*: the tomograms.star of a Reconstruct tomograms or Denoise job. For each tomogram the job writes pytom's inputs from it and
  its tilt-series STAR files, in `inputs/<tomogram>/`: tilt angles (nominal or aligned), accumulated
  dose and defocus per tilt, voltage, Cs, amplitude contrast and the voxel size. The template can be
  prepared (`pytom_create_template.py`: final pixel size, by default the tomogram's; final box;
  contrast inverted; mirrored; low-pass). The mask is either made (`pytom_create_mask.py`: a sphere or
  an ellipsoid with a soft edge, in the template's box) or read from a file, which can be prepared
  too (final pixel size and box, mirrored: mirror it when the template is mirrored, or they no
  longer match).
- *Weighting and CTF*: per-tilt weighting, dose, CTF, phase shift, how the tomograms were
  CTF-corrected, defocus handedness, spectral whitening, band-pass filters.
- *Picking*: particle diameter or angular search, z-axis symmetry, non-spherical mask,
  random-phase correction, half precision, volume split,
  search ranges, the tomogram masks folder (a folder with `<rlnTomoName>_mask.mrc` for each tomogram,
  e.g. a [Tomogram masks](#tomogram-masks-for-pytom) job's `masks/`, chosen with **…**; a path with
  `{name}` for each tomogram also works), more pytom arguments.
- *Compute*: the GPU ids, separated by colons as in RELION (`0:1:2:3`), and how several GPUs are used: one tomogram per GPU at a time or each
  tomogram over all GPUs. Tomograms already done are skipped when the job is run
  again (Continue), so after a failure only the rest run.
- *CUDA module*: loaded with `module load` before pytom runs, so that pytom (CuPy) finds CUDA. The
  default is the CUDA module loaded where cryo-savanna runs, else the default CUDA module that
  `module avail` lists (`$CRYO_SAVANNA_CUDA_MODULE` overrides it). With no CUDA modules the field
  is empty: nothing is loaded and pytom uses the CUDA on the job's PATH. New pytom jobs take it,
  with the conda environment, from the project's last pytom job.
- *Running*: as for any job, locally or through the queue (RELION_QSUB_*). On a cluster, ask for
  the GPUs in your submission template. The threads (XXXthreadsXXX in a queue script) are the most
  programs the job runs at once: one per GPU for the matching, the rest for extractions (at least one).
  As an extraction takes far less time than a search, 2 per GPU is plenty (2 for one GPU, 8 for four).

The job writes `pytom_match.star` (one row per tomogram: the tomograms.star columns, the score map,
the status of its matching and of its extraction) as tomograms finish, so its Scores and Tomograms
tabs show the results while it runs.

*Extraction* (`pytom_extract_candidates.py`, on each tomogram as soon as it is matched; switch it off
with "Extract candidates?" to only match, and continue the job with it on later to extract what was
matched): pytom's automatic cut-off (from the number of false positives allowed) or a fixed one,
optionally with the tophat filter, the matching's tomogram masks, other ones or none, and
`pytom_estimate_roc.py`. The extraction's options are checked before the matching starts. With "Keep
candidates below the cut-off", the peaks down to a fraction of each tomogram's cut-off are kept as
candidates, and the **Thresholds** tab sets the threshold of each tomogram (or one for all, or for all
tomograms the same fraction of each one's automatic cut-off, e.g. 0.8 ×) on the histogram of their
scores, showing the particles above it on the tomogram; **Save** rewrites particles.star. The tab
fills as tomograms are extracted, so thresholds can be chosen while the rest is still matched: the job
keeps them when it adds the next tomograms. There too, the maximum number of particles of the tomogram
shown can be raised or lowered: Save writes it into the job's options ("Max. particles of some
tomograms"), and **Continue** extracts again only the tomograms whose maximum changed, without matching
anything again; the others keep their candidates, and every tomogram keeps the threshold chosen for it.
Changing another extraction setting (e.g. "Candidates down to") extracts every tomogram again, with its
new cut-off as threshold; so does matching a tomogram again (its scores are new). A tomogram whose
extraction fails is extracted again on Continue (the others are kept).
Candidate extraction jobs made by earlier cryo-savannas (a job of their own then) keep their
Thresholds, Picks and plots tabs, and their thresholds can still be saved, but they cannot run again:
continue the template matching job with "Extract candidates?" on instead.
pytom extracts from the score maps in the job's `tm/` (through a copy of each tomogram's `job.json`
with the folder as an absolute path, so a project that was moved or copied still extracts). The output
is RELION 5's: `particles.star` (rlnTomoName, rlnCenteredCoordinate[XYZ]Angst,
the angles as rlnAngleRot/Tilt/Psi or rlnTomoSubtomogramRot/Tilt/Psi, rlnLCCmax and
rlnAutopickFigureOfMerit) and `optimisation_set.star` with the tomograms, for Extract subtomos.
The centred coordinates are computed by cryo-savanna rather than by pytom's `--relion5-compat`,
exactly as RELION 5 reads them back: (voxel × the tomogram's binning − rlnTomoSize / 2) × rlnTomoTiltSeriesPixelSize. If a tomogram's size does not fit its rlnTomoSize
at its binning, the job log warns and the coordinates are centred on the tomogram itself.
Every tomogram is extracted as soon as it is matched, as many at once as the threads leave beside the
matching (a Continue that extracts tomograms matched before runs as many at once as there are threads,
or fewer while it still matches). pytom's programs need CUDA
even to extract, which is mostly CPU work: each extraction sees only the GPU its tomogram was matched
on (`CUDA_VISIBLE_DEVICES`; tomograms matched before take the job's GPUs in turn), so it shares the
job's GPUs with the matching and touches no other GPU of the machine.

### Tomogram masks (for pytom)

**Additional external jobs → Tomogram masks (for pytom)** makes a mask per tomogram of a tomogram set,
for pytom's tomogram mask: pytom searches (and extracts) only where the mask is above 0, e.g. to leave
out the volume above and below a lamella, or ice and carbon at its edges.

The job (an External job, run like any other) writes a starting mask for each tomogram, the whole
tomogram or a slab around its middle, as `masks/<rlnTomoName>_mask.mrc` in the job: binary (int8),
with the tomogram's size and voxel size. Draw the masks in the job's **Masks** tab:

- Choose a tomogram in the table. On the XY slab, drag the corners of the polygon or the whole polygon. Click
  an edge to add a corner, and right-click a corner to remove it. What lies outside the mask at the
  slab's Z is shaded.
- *Z*: **All Z** leaves Z unmasked: the polygon goes through the whole tomogram, so tomograms of
  other thicknesses are not cut. **Between two planes** keeps only the slab between a bottom and a top
  plane, shown as lines in the XZ and YZ views. Drag a line to move its plane, or drag one end to tilt
  it (along x in XZ, along y in YZ) to follow a tilted lamella.
- **Same mask for all tomograms** gives every tomogram the mask of the one shown. While it is on,
  each edit goes to all of them. Switch it off to edit the tomograms one by one from there. Corners
  and planes are kept relative to each tomogram's centre, so a shared mask stays centred in
  tomograms of another size.
- **Undo** (Ctrl+Z) takes the last edit back, for every tomogram it changed; **Redo** (Ctrl+Shift+Z)
  makes it again. Edits can be taken back until the masks are read again (the job run again).
- **Save masks** rewrites the masks that changed. Identical masks are written once: the others are
  symbolic links to that file. **Reset** goes back to the whole tomogram.

Give the job's `masks/` folder to template matching (*Picking → Tomogram masks folder*), or to
its extraction only (*Extraction → Tomogram mask → Other mask(s)*, *Extraction masks folder*). The pytom job then appears under the mask job in the
pipeline. pytom stops with a message if a tomogram has no mask in the folder or its mask is not the
tomogram's size: draw the masks on the tomograms pytom searches. Running the mask job again
(Continue) keeps the masks already drawn and adds the new tomograms. The geometry is kept in
`masks.json`, and the list of masks in `tomogram_masks.star` (the job's output).

### AreTomo3: tilt-series alignment and reconstruction

[AreTomo3](https://github.com/czimaginginstitute/AreTomo3) aligns tilt series and reconstructs
tomograms on GPUs. **Additional external jobs → AreTomo3: align and reconstruct tilt series** runs it
on a RELION 5 tilt-series set, as a RELION External job. AreTomo3 does not come with cryo-savanna:
give its executable on the *Compute* tab (`$CRYO_SAVANNA_ARETOMO3` sets the default, else
`AreTomo3` on the PATH), and the module(s) it needs (CUDA, or AreTomo3's own module), which are
loaded with `module load` first. A new job takes both from the project's last AreTomo3 job.

- *Input*: the tilt_series.star of MotionCorr, CtfFind or Exclude tilt images (the job needs the
  motion-corrected images, `rlnMicrographName`). For each tilt series the job stacks its images,
  sorted by tilt angle, into `inputs/<name>/<name>.mrc` (float32, deleted when the tilt series is
  done unless kept), with `<name>_TLT.txt`: tilt angle, acquisition order and dose of each image
  (from `rlnMicrographPreExposure`). Pixel size, voltage, Cs and amplitude contrast come from the
  tilt-series set. With *Odd/even tomograms* the odd and even images (`rlnMicrographNameEven/Odd`,
  MotionCorr's "Save images for denoising?") are stacked too and reconstructed as half tomograms.
- *Alignment*: **Align with AreTomo3** (`-Cmd 1`: CTF estimation, alignment, CTF correction and
  reconstruction): tilt axis (refine the nominal `rlnTomoNominalTiltAxisAngle`, keep it, or search),
  alignment thickness, local alignment patches, tilt-angle offset, dark-image tolerance, phase
  plate. Or **Use the alignment of the input** (`-Cmd 2`, reconstruction only) with the tilt series
  of an alignment job: RELION's own (IMOD or AreTomo2), or an earlier AreTomo3 job, whose local
  alignment and measured thickness are kept when the tilts are still the same. The input's CTF
  values go to AreTomo3 for the CTF correction. With an alignment that is not AreTomo3's, give the
  tomogram thickness.
- *Reconstruction*: binning (up to three: the second and third give further tomograms in
  `aretomo/<name>/`), thickness (empty: the measured sample thickness plus the extra thickness),
  SART or WBP, CTF correction (local, phase flip, none, or CTF multiplication for template
  matching), tilt range, layout of the tomogram (`-FlipVol 1` or `2`), contrast, more AreTomo3
  arguments.
- *Rotate the tilt axis by 180°* (on the *Reconstruction* tab), for tilt series whose tomograms or
  subtomogram averages have the wrong hand: AreTomo3 `-Cmd 4` (AreTomo3 2.0.10 or later) turns the
  tilt axis of the alignment by 180° and reconstructs again. Everything follows: `rlnTomoZRot` in
  `aligned_tilt_series.star` and the per-tilt STAR files, AreTomo3's `.aln` and `_CTF.txt` (defocus
  handedness 1), and the tomograms (halves, further binnings, `-OutImod` files). The CTF is not estimated
  again. It is set for the whole job, or per tilt series in *Rotate the tilt axis of some tilt series*
  (`TS_01=1 TS_07=1`; `=0` leaves one out when the job rotates all) or in the Tomograms tab. When AreTomo3
  aligns, it aligns without a tomogram first (`-Cmd 1 -VolZ 0`), then rotates. AreTomo3's own
  alignment is kept as `inputs/<name>/<name>_Cmd1.aln`. To correct a job already done, set the
  rotation and **Continue** it: only the tilt series whose rotation changed run `-Cmd 4` and are
  reconstructed again, without aligning them again. Unsetting it turns them back the same way. Or
  make a new job with **Use the alignment of the input** on the earlier job's
  `aligned_tilt_series.star`: it runs `-Cmd 4` instead of `-Cmd 2` (with the earlier job's local
  alignment), and also writes `aligned_tilt_series.star`. *Also flip rlnTomoHand?* (default No)
  multiplies RELION's defocus handedness by -1 for the rotated tilt series.
- For tomograms to pick particles in (template matching with pytom), keep the defaults
  `-FlipVol 1` and `-TiltCor 0`: these tomograms are oriented as RELION's reconstructions of the
  aligned tilt series. `-FlipVol 2` flips them in z relative to RELION's, and `-TiltCor 1` levels them,
  which the alignment written for RELION does not include, so picks from either may land in the wrong
  place when RELION extracts subtomograms. The job log warns when either is used.
- *Compute*: GPU ids separated by colons (`0:1:2:3`): one tilt series per GPU at a time (or more,
  with *Tilt series per GPU*). Tilt series already done are skipped when the job runs again
  (Continue), so after a failure only the rest run.
- *Alignment thickness of one tilt series*: in the job's **Tomograms** tab, the bar above the tomogram
  shows the alignment thickness (`-AlignZ`, tilt-series pixels; *Measured*: AreTomo3's own) of the
  tilt series chosen, and the table shows the thickness AreTomo3 measured, the one each tilt series
  was aligned with, and the tilt axis angle of its alignment (AreTomo3's refined one, the mean over the
  tilts in its `.aln`, in degrees). Change it for the tilt series whose alignment is poor and **Save**: it goes into
  the job's *Alignment thickness of some tilt series* (`TS_01=1200 ...`). Continuing the job then
  aligns and reconstructs again only the tilt series whose thickness is not the one they were aligned
  with, while the others keep their alignment and tomogram. The same bar has *Rotate tilt axis 180°*
  for the tilt series chosen (saved into *Rotate the tilt axis of some tilt series*), and the table
  shows each tilt series' rotation (`no → yes` until the job is continued).

The job writes, as tilt series finish (so that its tabs show them while it runs):

- `aligned_tilt_series.star`, with per-tilt STAR files in `tilt_series/`, the alignment in RELION's
  convention as RELION's own AreTomo wrapper writes it (`rlnTomoXTilt` 0, `rlnTomoYTilt`,
  `rlnTomoZRot`, `rlnTomoX/YShiftAngst`). Tilts AreTomo3 found dark are left out. It is an input for
  RELION's **Reconstruct tomograms** and the rest of RELION's tomography pipeline. AreTomo3's
  defocus per tilt goes into it when the input has none (before CtfFind), always, or never.
- `tomograms.star`: AreTomo3's tomograms (`aretomo/<name>/<name>_Vol.mrc`, the halves as
  `rlnTomoReconstructedTomogramHalf1/2`), their size and binning, for the Tomograms tab, template
  matching and denoising.
- `aretomo3.star`: one row per tilt series, with status, run time, tilt axis, sample thickness, tilt
  offsets, dark tilts, CTF resolution, the alignment thickness it was aligned with and whether its tilt
  axis is rotated by 180°. AreTomo3's own output (`.aln`, `_CTF.txt`, logs) is in
  `aretomo/<name>/`; each tilt series' log is in `logs/`.

AreTomo3's tomograms are AreTomo3's reconstructions, not RELION's. Before you use particles picked
on them for subtomogram averaging in RELION, check that their hand and centre match a RELION
reconstruction of `aligned_tilt_series.star` (choose the other *Tomogram layout* if the hand is
inverted).

### Defocus handedness (rlnTomoHand) from CTF patches

RELION 5 gives each particle, in each tilt, the tilt's defocus plus `rlnTomoHand` × pixel size ×
`rlnTomoDefocusSlope` × its depth, the depth coming from the alignment's geometry. `rlnTomoHand` (+1 or
−1, one per tilt series) is the *defocus* handedness: whether a point deeper in the tilt series' geometry
is more or less underfocused.

**Additional external jobs → Defocus handedness (rlnTomoHand) from CTF patches** measures it. Its input is
an aligned tilt-series set (`aligned_tilt_series.star` of an alignment job, or a `tomograms.star`). For each
tilted image beyond *Use tilts beyond* (15° by default), it cuts a grid of patches and has CTFFIND fit the
defocus of each one. *Patches per row* (4 by default) cuts the shorter side of the image; the longer side
gets as many patches of the same size as fit (a 4096 × 5760 image: 4 × 5 patches of 1024 px). The patches
tile the image whatever its binning: fewer, larger patches give CTFFIND more signal each, more give more
points to fit. *Patch size* overrides the size; empty by default. CTFFIND's box is at most the patch size.
The search is
centred on the tilt's own defocus when the input has one from CtfFind. The specimen is taken to be a plane
through the tomogram's centre, so each patch's depth follows from the alignment alone. Per tilt series, the
patch defocus is fitted as an offset per tilt plus a slope × depth, and outliers are dropped. With *Fit the
specimen slant* the plane's slant is fitted too (a lamella not levelled in the tomogram). It is kept only
when it lowers the residual clearly, otherwise the specimen stays flat. The slope divided
by pixel size × `rlnTomoDefocusSlope` is `rlnTomoHand`. 

A tilt series has a clear estimate only when the sign is clear: |t| of the slope at least 5, its size
between 0.5 and 2 times the expected one, and at least 12 patches in 4 tilts. Otherwise it is *unclear*.

Only a few tilt series are measured: *Tilt series to fit* of them (5 by default;
0 for all), spread evenly over the set, or over those named in *Only these tilt series*. Every tilt series
of the set then gets the hand most of them have with a clear estimate, including the unclear ones and those
not measured. The log names the tilt series measured.

A majority needs at least two tilt series with a clear estimate of the same sign, and more of that sign than
of the other. Without one (no clear estimate, a single one, or as many +1 as −1), the job leaves
`rlnTomoHand` as it was in the input (−1, as RELION's import gives it, where there was none), for every
tilt series, and warns. If there are tilt series left to measure, the
warning says to continue the job with a larger *Tilt series to fit* (an odd number avoids a tie). A larger
number keeps the tilt series a smaller one took, so the continue fits only the new ones. If all of them
were measured, check their alignments and the CTFFIND settings. Leave out patches with poor CTF fits
with *Use patches fit to* (15 Å by default). Fits at the edge of the defocus search are left out as
well.

The job writes:

- the input tilt-series set under its own name (e.g. `aligned_tilt_series.star`), with `rlnTomoHand` set
  to the majority's hand, or as in the input without one. This is the job's output node, for RELION's
  Reconstruct tomograms, extraction and refinement. Its per-tilt STAR files are the input's: RELION 5
  keeps `rlnTomoHand` only in the set's table.
- the other tilt-series sets in the input's job folder that list the same tilt series, under their own
  names: for example the `tomograms.star` an AreTomo3 job writes beside its `aligned_tilt_series.star`,
  so that particles picked in those tomograms get the same hand. They are output nodes too. Tilt series that the input does not list keep their own hand.
- `defocus_handedness.star`: per tilt series (`data_global`) the estimate, the input's hand, how it
  compares, the hand written to the output, the slope as a multiple of the expected one, its t, the
  patches and tilts used, how many tilts agree on the sign, and the specimen slant. Per tilt series
  (`data_<rlnTomoName>`), each patch: its tilt, centre, depth (Å), defocus, fit resolution, residual and
  whether it was used.
- `patches/<rlnTomoName>/`: CTFFIND's results per patch. The patches and CTFFIND's diagnostic images are
  deleted; the logs of patches CTFFIND failed on are kept.

The job's **Handedness** results tab shows its tilt series in a table: estimate, hand written, slope as a
multiple of the expected one, t, patches used and fitted. The tab follows the job while it runs: the job
rewrites `defocus_handedness.star` as CTFFIND finishes each tilt. For the tilt series
selected, three plots:

- *Defocus with depth*: each patch's defocus minus its tilt's offset against its depth, coloured by tilt
  angle: green for negative, yellow for positive, paler near zero. Patches left out are grey crosses. The
  plot also has the fitted slope and the lines RELION's model draws for `rlnTomoHand` +1 (blue) and −1
  (orange). A clear hand puts the patches along one of those lines.
- *Slope of each tilt*: each tilt's own slope against its tilt angle. They should sit on the same line,
  at +1 or −1, on both sides of zero tilt.
- *All tilt series*: each one's slope with its error, coloured by its estimate. Click a point to select it.

A continue fits only the patches without a result. If the patch or CTFFIND settings changed, it fits all
of that tilt series again. *Threads* on the Running tab is the number of CTFFIND processes at once (one
tilted image each). Tilt series from one microscope and one alignment program should all get the same
hand: the job warns when they do not. Data with a phase plate is not supported: CTFFIND fits no phase
shift here.

### miss-alignment: deep-learning tilt-series alignment

[miss-alignment](https://github.com/warpem/miss-alignment) refines the alignment of tilt series. It comes as two jobs, both RELION External jobs:

- **Additional external jobs → miss-alignment: align tilt series (pretrained models)** (`miss-alignment
  infer`) aligns with models made before: easymode's pretrained models (downloaded the first time, then
  cached), or those of a training job.
- **Additional external jobs → miss-alignment: train models and align tilt series** (`miss-alignment
  train`) trains the models on the data set itself: each iteration trains a model, then aligns the tilt
  series with it.

miss-alignment does not come with cryo-savanna. Give its conda environment on the *Compute* tab
(`miss-alignment` then runs with `conda run -n <environment>`; leave it empty when `miss-alignment` is on the
PATH; `$CRYO_SAVANNA_MISSALIGN_ENV` sets the default, else `miss-alignment`).

**Input.** miss-alignment works on Warp's tilt series, which the job keeps in its own folder,
`warp_tiltseries/`. Either input works:

- *RELION tilt series*: a RELION 5 tilt-series set with an alignment, the `aligned_tilt_series.star` of an
  alignment job (AreTomo3, IMOD, RELION's) or a `tomograms.star`. miss-alignment refines the alignment. Each tilt series becomes a Warp XML with the same projection, its motion-corrected
  images (`rlnMicrographName`) are linked as Warp's averages, and miss-alignment stacks them at *Stack
  pixel size* (10 Å by default). After the last iteration the alignment is written back as a RELION 5
  tilt-series set, `aligned_tilt_series.star` with `tilt_series/<rlnTomoName>.star`: the job's output, for
  Reconstruct tomograms and what follows. Warp's tomogram is RELION's mirrored in Z, as when both import
  the same AreTomo or IMOD alignment: Warp's tilt angles are RELION's. `rlnTomoHand` +1 becomes Warp's
  *AreAnglesInverted*, −1 not inverted, as Warp's own RELION export has it. miss-alignment only uses the CTF and the hand with *Apply CTF?*.
- *Warp tilt series*: a WarpTools `warp_tiltseries/` folder. Its XMLs are copied (the folder is never
  changed); the stacks in its `tiltstack/` are used as they are, or, with a *Stack pixel size*, made again
  from Warp's averages in the job's folder. The aligned XMLs in the job's `warp_tiltseries/` are the result,
  for WarpTools (`ts_ctf`, then `ts_reconstruct`).

RELION 5 keeps one shift per tilt. An iteration with a local alignment (`AxB`: a grid of shifts over each
image) goes into the shift as its mean over the image. What is left (its RMS per tilt, column
`savannaMissAlignWarpRms` of the per-tilt STAR files) is lost, and a volume warp (`AxBxCxD`) is not carried
over. For those, use the Warp tilt series.

The other options of the *Input* tab: only some tilt series (`rlnTomoName`s, or the XMLs' names), the size
and thickness of the volume miss-alignment samples (empty: the tomogram's size in the set, else the image's),
and a cross-correlation pre-alignment (`--preprocess`).

**Iterations.** *Iteration schedule* is one `<downsample>:<alignment>` per iteration, separated by spaces:
the alignment is `anchoring`, `global`, a grid `AxB` (image warp) or `AxBxCxD` (volume warp). The training
job's default is miss-alignment's own (`3:anchoring 2:anchoring 1:global 1:global` then `1:3x3` four
times). An inference job takes the schedule of its models when it is left empty: that of the training job,
or the 8 iterations of the pretrained models; a schedule given has at most as many iterations as there are
models. *Base config file* is a miss-alignment `config.yaml` whose settings the form's override (merged with
PyYAML from miss-alignment's environment). The job writes the config it runs with as `config.yaml`.

- *Training* (training job): the model architecture, an initial model (checkpoint), the loss margin,
  learning rate and its schedule, the epochs per iteration, the batch and patch sizes.
- *Shifts* (training job): the misalignments the training adds to tilt series (trajectories, jitter,
  outliers, fractures): how often and how large.
- *Alignment*: the patch size, overlap and batch size of the alignment.
- *Compute*: *GPUs to use* (`0:1:2:3`, the local GPU queue's too). A training job trains on *Training
  GPUs* and reconstructs on *Reconstruction workers*, both by the same numbers, and they may be the same
  GPUs. With several training GPUs, *Disable NCCL peer-to-peer?* helps GPUs that hang in NCCL. Each
  process runs one thread (`OMP_NUM_THREADS=1`). *Temporary folder* is miss-alignment's `TMPDIR`.
- *Cluster*: *Cluster workers* reconstruct on SLURM jobs miss-alignment submits itself, with its
  `MISS_CLUSTER_CONFIG` (*Cluster config*), `MISS_CLUSTER_SCRIPT` (*Cluster worker script*) and
  `MISS_CLUSTER_VAR_<name>` (*Cluster script variables*, `name=value` separated by spaces).

**Results.** Each iteration leaves its XMLs in `warp_tiltseries/iterN/`. The job writes
`miss_alignment.star` as iterations finish: the iterations, their status and mean final loss, and the final
loss of each tilt series in each; the job's **Losses** tab plots them. A training job also writes
`miss_alignment_models.star` (its models and their schedule), the input of an inference job. A Continue
starts after the last iteration finished (or at *Start at iteration*), so after a failure only the rest run. miss-alignment's log is
`miss_alignment.log`.

### MemBrain-seg: membrane segmentation

[MemBrain-seg](https://github.com/teamtomo/membrain-seg) segments membranes in tomograms on GPUs.
**Additional external jobs → MemBrain-seg: segment membranes** runs it on the tomograms of a RELION 5
tomogram set, as a RELION External job. MemBrain-seg does not
come with cryo-savanna. Give both in the job: the environment on the
*Compute* tab (its `membrain` then runs with `conda run -n <environment>`. Leave it empty when `membrain` is
on the PATH; `$CRYO_SAVANNA_MEMBRAIN_ENV` sets the default, else `membrain`), the checkpoint on the
*Segmentation* tab (`$CRYO_SAVANNA_MEMBRAIN_CKPT` sets the default). A new job takes both, with the CUDA
module and the conda command, from the project's last MemBrain-seg job.

- *Input*: the tomograms.star, which tomogram of each row (reconstructed, denoised, a half), only some
  tomograms, and the voxel size (empty: `rlnTomoTiltSeriesPixelSize` × `rlnTomoTomogramBinning`, else the
  MRC header), given to MemBrain-seg as `--in-pixel-size`.
- *Segmentation* (`membrain segment`): the checkpoint, rescaling of the patches to the model's pixel size
  (10 Å; on by default, so tomograms of another voxel size work as they are: the segmentation keeps the
  tomogram's size), test-time augmentation, the segmentation threshold, the sliding window (a multiple of
  32; smaller ones need less GPU memory), and optionally the score maps before the
  threshold, the uncertainty maps of the test-time augmentation, and connected components (each membrane
  its own label, the smallest left out).
- *Skeletons* (`membrain skeletonize`, after each tomogram's segmentation): 3D-NMS or 2D-skimage, and the
  batch size.
- *Compute*: the GPU ids (`0:1:2:3`: one tomogram per GPU at a time, or a few with *Tomograms per GPU*). Tomograms already done are skipped when the
  job runs again (Continue), so after a failure only the rest run. A tomogram that only lacks its
  skeleton is only skeletonized.

Each tomogram is linked as `inputs/<rlnTomoName>.mrc`, and what MemBrain-seg writes is renamed, in
`segmentations/`: `<rlnTomoName>_segmented.mrc`, `_scores.mrc`, `_uncertainty.mrc` and `_skeleton.mrc`
(names that do not depend on the checkpoint). The job writes `membrain_seg.star` (one row per tomogram: the
tomograms.star columns, its files and its status) as tomograms finish, so its **Membranes** tab shows the
segmentations while it runs, with the raw tomogram beside them ("Raw beside it"); `tomograms.star` (the
tomograms done, with the columns of their files) is the job's output for later jobs. Each tomogram's log is
in `logs/`.

**Scores and thresholds.** MemBrain-seg's scores are its network's raw output (logits): a voxel is membrane
when its score is above the *Segmentation threshold* (0 by default, a probability of 0.5). With *Store score maps?* on, the job's **Scores** tab shows, for the tomogram
chosen, the tomogram with the voxels above a threshold shaded over its slab (the scores averaged over the
slab's sections), or the scores as a heatmap, and the histogram of its scores with the threshold as a line to
drag (or typed), the threshold its segmentation was made with (dashed) and the part of the tomogram above
it. Each tomogram can have its own threshold, or one for all ("Same threshold for all tomograms"; "Job's
threshold" goes back to the job's). **Save** writes them into the job's options (*Threshold of some
tomograms*, `<rlnTomoName>=<threshold>`), and **Continue** thresholds again only the tomograms whose
threshold changed, from their score maps (`membrain thresholds`: no GPU segmentation), then makes their
connected components (`membrain components`) and skeletons again. Score maps are float32 volumes as large as the tomograms: once the thresholds are
applied, **Delete score maps…** deletes them (it refuses while a new threshold is still to be applied) and
switches *Store score maps?* off in the job, so that a Continue does not segment everything again to write
them.

### Select tomograms / tilt series

**Additional external jobs → Select tomograms / tilt series** 
Select tilt series or tomograms using the tomogram or tilt series viewer.

### Split off zero-weight particles

relion_refine (3D auto-refine, 3D and 2D classification, initial model) stops when a particle image gets
no weight in any orientation:

```
A particle image was compared to the reference and resulted in all-zero
weights (for all orientations). ...
```

(or "The number of contributing orientations for an image was found to be zero", "The sum of weights
for all orientations was found to be zero", "zero sum of weights" without GPUs). The Overview's
*Likely cause* says so. **Additional external jobs → Split off zero-weight particles (of a failed
refinement)** takes the failed job's folder (*Failed job*: the selected job when it is a failed
refinement, else the newest one) and works out the rest:

- the particles: the ones run.err names (the `fn_img=` line RELION writes before the error; with a
  scratch disk, the name of the copy there, `opticsgroupN_particles.mrcs`, which is traced back to the
  particle; without GPUs, its `part_id=`). run.err keeps what every attempt of the job wrote, so the
  particles of all of them are split off at once;
- the input: the failed job's particles (its job.star; for tomography the particles of its optimisation
  set, or of its direct entries; else the command in note.txt).
- *Reject their whole tomograms?* (tomography only): Yes rejects every particle of the
  tomograms (`rlnTomoName`) the named particles are in.
- *Reject their whole micrographs?* (SPA only, No to start with): Yes rejects every particle of the
  micrographs (`rlnMicrographName`) the named particles are in.

The job writes `accepted_particles.star` and `rejected_particles.star`, and for tomography an `optimisation_set.star`.

### CryoSPARC particles to RELION (pyem csparc2star)

**Additional external jobs → CryoSPARC particles to RELION (pyem csparc2star)** converts a CryoSPARC particle
set into a `particles.star` in the RELION project, with [pyem](https://github.com/asarnow/pyem)'s
`csparc2star.py`. pyem does not come with cryo-savanna: it runs from the conda environment named on the
*csparc2star* tab (`$CRYO_SAVANNA_PYEM_ENV` sets the default, else `pyem`; empty: `csparc2star.py` is on the
PATH). A new job takes the environment and the CryoSPARC project folder from the project's last such job.

- *Input*: the particle `.cs` file (e.g. `J45/J45_008_particles.cs` of a refinement, or an exported set) and
  its passthrough `.cs` files. When none are given, the job's `J45_passthrough_particles.cs` beside it is
  added. The stacks are found from the paths in the `.cs` files, whichever job wrote them (Extract,
  Downsample, Restack, ...), in the *CryoSPARC project folder*. When that is empty, the folders above the
  `.cs` file are searched.
- *Particles for RELION*:
  - **Use the stacks directly**: each CryoSPARC stack is linked into the job as `Stacks/<its CryoSPARC
    path>.mrcs`, and `rlnImageName` points at the links. The links are absolute symbolic links; nothing in
    the CryoSPARC project is copied or changed. The optics groups are CryoSPARC's exposure groups, with the
    stacks' pixel size and box, so downsampled particles work too.
  - **Re-extract in RELION**: the particles are put on *RELION micrographs* of this project (e.g. CtfFind's
    `micrographs_ctf.star`, made from the same movies). They get its micrograph names, coordinates in its
    pixels (scaled by the micrographs' sizes, for binning or downsampled micrographs) and its optics
    groups. run.out then gives the settings for Extract: "Re-extract refined particles?" Yes with this
    `particles.star`, "Re-center refined coordinates?" Yes when the particles have 3D poses, and the box
    size in the micrographs' pixels. *Keep CryoSPARC's CTF?* No leaves CryoSPARC's defocus out, so Extract
    takes CtfFind's.
  - Micrographs are matched by name: CryoSPARC's without its UID, extension and motion-correction suffix
    (`_patch_aligned_doseweighted`, ...). Particles whose micrograph is not in the RELION micrographs are
    left out of a re-extraction, with a warning. With the stacks used directly, the RELION micrographs are
    optional; when given, the particles are put on them too (for the Picks view and CTF refinement).
- *Y axis of the coordinates*, as in pyem's wiki:
  - *pyem's default* (the default): coordinates for RELION, on micrographs the same way up as CryoSPARC's.
    Re-extracted, the particles are CryoSPARC's own images, so the poses and the CTF stay as they are.
  - *--inverty*: CryoSPARC's own coordinate values, to import the particles into CryoSPARC again.
  - *Upside-down micrographs*: the RELION micrographs are upside-down against CryoSPARC's (e.g.
    CryoSPARC's Patch Motion against RELION's motion correction or MotionCor3). This passes `--inverty`
    and, to re-extract, `--flipy`, which also mirrors the poses and the defocus angle. Stacks used
    directly keep their poses.

  Check the job's **Picks** tab: the picks should sit on the particles.
- *csparc2star*: pyem's options (classes, minimum class posterior, refinement box size, swaps and
  inversions of the axes, transform, copied coordinates, ...) and more arguments.

## Preferences (Ctrl+,)

Help → Keyboard shortcuts (F1) lists every key.

### Theme

Light (the default) or dark. cryo-savanna does not follow the system's dark mode: Qt can only tell
it on some desktops.

### Where the job editor opens

Docked in the main window, the default, or its own window. (Its default was its own window: a value
saved before is set back to docked once.)

### Job overview and results

A window of its own for each job double-clicked, the default, or docked on the right of the main window
for the selected job (with its logs below), as before.

### Job tree thumbnails

Always (the default), Automatic or Never. Automatic shows them on a local display and leaves them out
over a remote X11 display (`ssh -X`: `DISPLAY` names another host).

### Polling interval

At least 0.5 s.

### SLURM polling

At least 5 s, or none.

### Size of the image cache

For all projects together in `$CRYO_SAVANNA_CACHE`, else `$XDG_CACHE_HOME/cryo-savanna`, i.e.
`~/.cache/cryo-savanna`. There is an option to empty it (only cryo-savanna's own files there are
deleted).

### ChimeraX path

The ChimeraX that "Open in ChimeraX" starts; empty, the one on PATH. A `$CRYO_SAVANNA_CHIMERAX` set
in the shell wins over this preference.

### Download command

The command Copy download command puts on the clipboard (see "Downloading files to your own
machine"). Placeholders:

- `{path}`: the absolute path. With several files, the word holding it is repeated once per file:
  `rsync -avP {user}@{host}:{path} .` gives `rsync -avP me@login1:/a me@login1:/b .`.
- `{user}`: the login name cryo-savanna runs as.
- `{host}`: the name of the machine cryo-savanna runs on.

Without `{path}`, the paths go at the end. If you reach the machine through a jump host, or by a name
from your `~/.ssh/config`, write that name instead of `{host}`, e.g. `rsync -avP cluster:{path} .` or
`scp -r me@login.example.org:{path} ~/Downloads/`. Empty: `rsync -avP {user}@{host}:{path} .`.

### Local GPU queue

On by default: runs of jobs that use GPUs of this machine wait until those GPUs are free (see
[Running jobs](#running-jobs)). Off: they start at once, as in RELION's GUI.

### Local thread queue

On by default: runs of jobs that compute on this machine wait until enough of its threads are free (see
[Running jobs](#running-jobs)). **Limit**: the threads RELION jobs may take together; "all logical CPUs" (0)
counts them on each machine cryo-savanna runs on. Off: they start at once, as in RELION's GUI.

### Status bar: threads, GPUs and RAM in use

On by default: the status bar shows the threads (of the thread queue's limit) and GPUs RELION jobs use on this
machine, and its RAM in use of the total. Off: they are not looked at.

### Continue jobs that hit the SLURM time limit

Off by default. On: relion_refine jobs (Class2D, Class3D, InitialModel, Refine3D, MultiBody) that SLURM ended
at their time limit are continued from their last iteration, at most 3 times per run of the job (see
[Running jobs](#running-jobs)).

### Scratch directory

The default of "Copy particles to scratch directory" for new jobs, as `$RELION_SCRATCH_DIR` would
set it. A `$RELION_SCRATCH_DIR` set in the shell wins over this preference.

### Scratch subdirectory of its own when the directory is in use

Off by default: the directory is used as typed, as in RELION's GUI. RELION wipes
`<scratch>/relion_volatile/` when a job starts and ends, so two jobs running at the same time with
one scratch directory destroy each other's copies, and one of them can crash. If set to on, a job
gets a subdirectory of its own, `savanna_NNN` (a random 3-digit number not on disk yet and not used
by another running job), only when its scratch directory is already in use. Otherwise it uses the
directory as typed.

The directory counts as in use when:

- a process on this machine has it as its `--scratch_dir`.
- a job of this project that runs on this machine has it selected.

This is checked each time a job starts. Jobs submitted to a queue (Slurm) are never changed, nor
are jobs with `--reuse_scratch` or `--keep_scratch` in their additional arguments. The status line says when a
job got a `savanna_NNN` instead.

The caveat with this is that RELION removes only `relion_volatile/` of a job that finishes ok, so
the copies of failed, aborted or killed jobs stay until you delete them (with one shared directory,
the next job would have wiped them). The "Wipe savanna folders…" button deletes them: it lists every
`savanna_NNN` folder directly in the scratch directory (`$RELION_SCRATCH_DIR` from the shell, else
the one in Preferences), with full paths, and deletes them only after you confirm. Jobs running with
their scratch in one of them crash, so use it only when no job using scratch is running.

## Installing

With conda or mamba, from a clone of the cryo-savanna repository:

```bash
mamba env create -f environment.yml                         # for yourself: an environment "cryo-savanna"
mamba env create -f environment.lock.yml -p /opt/cryo-savanna    # for everyone: the tested versions, a fixed path
mamba env create -f environment-pyqt5.yml -p /opt/cryo-savanna-qt5   # login nodes with glibc < 2.28
mamba env update -f environment.yml -n cryo-savanna         # after a git pull, to update to the new version
```

The environment holds Python, Qt, the viewers' libraries and cryo-savanna itself, with its two
commands `cryo-savanna` and `savanna` in its `bin/`; RELION comes from its own module. On a cluster,
put only those two commands on PATH, not the whole `bin/`: its `python3`, `pip` and Qt tools would
otherwise come first for everything started from that shell, RELION jobs included (they inherit
PATH), so an External job's `#!/usr/bin/env python3` script would run in cryo-savanna's Python.

```bash
mkdir /opt/cryo-savanna/commands
ln -s ../bin/cryo-savanna ../bin/savanna /opt/cryo-savanna/commands/
```

```lua
whatis("cryo-savanna: an alternative GUI for RELION 5.1 projects (load a RELION 5.1 module too)")
prepend_path("PATH", "/opt/cryo-savanna/commands")
```

## When something is wrong

- *relion_pipeliner not found*: load the RELION 5.1 module before starting cryo-savanna.
- *⚠ RELION x (made for 5.1.1)* in the status bar: the loaded RELION is another release. Jobs are
  still added and run by its own relion_pipeliner, but the job forms show RELION 5.1.1's options,
  and aliases, mark finished/failed, delete/undelete and the Select / Exclude tilt images files
  are written by cryo-savanna the way 5.1.1 does. Check them, or use RELION's own GUI for these.
  [other_relion_versions.md](other_relion_versions.md) describes how to move cryo-savanna to
  another release (untested).
- *A program started from cryo-savanna fails with Qt or OpenGL errors* (napari, ChimeraX,
  relion_display): cryo-savanna gives them the environment you started it with, without its own Qt
  settings; check that they start from the same shell.
- *Thumbnails look stale*: Preferences → empty the image cache.
- *Slow over ssh -X*: make the window smaller (images are drawn at window size), or use
  `ssh -X -C` for compression.
