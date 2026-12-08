# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
# Derived from RELION (Sjors H.W. Scheres, MRC Laboratory of Molecular Biology; GPL-2.0-or-later): see NOTICE.md.
# RELION's notice, kept as it asks:
#   Author: "Sjors H.W. Scheres"
#   MRC Laboratory of Molecular Biology
#
#   This program is free software; you can redistribute it and/or modify
#   it under the terms of the GNU General Public License as published by
#   the Free Software Foundation; either version 2 of the License, or
#   (at your option) any later version.
#
#   This program is distributed in the hope that it will be useful,
#   but WITHOUT ANY WARRANTY; without even the implied warranty of
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#   GNU General Public License for more details.
#
#   This complete copyright notice must be included in any revised version of the
#   source code. Additional authorship citations may be added, but existing
#   author citations must be preserved.
#
#   The XMIPP code in RELION's src/filename.cpp (GPL-2.0-or-later):
#   Authors: Carlos Oscar S. Sorzano (coss@cnb.csic.es)
#   Unidad de Bioinformatica of Centro Nacional de Biotecnologia, CSIC
"""Job editor: every option of a job type, laid out like RELION's job window.

Tabs, rows and on/off groups come from the job definitions extracted from RELION 5.1.1. A
yes/no option greys out the rows it controls, as in RELION, and in continue mode only the options
RELION lets you change stay editable. Changed values are marked; hovering or focusing an option
shows its help. The result is a JobStar with exactly the options RELION writes.

"Additional arguments:" has a tab of its own, "Advanced parameters", with every flag of the program that gets
them that the job does not set itself (flag_panel.py). A 3D classification can start from several reference
maps, one class each (project/references.py).
"""

from __future__ import annotations

import fnmatch
import html
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

from qtpy.QtCore import QEvent, QObject, QPoint, Qt, QThreadPool, Signal
from qtpy.QtGui import QColor, QFont, QPalette
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QDialog,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTabWidget,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from cryo_savanna.env.machine import Specs, SpecsCache
from cryo_savanna.env.relion_env import RelionEnv, RelionEnvError
from cryo_savanna.jobdefs import box_sizes
from cryo_savanna.jobdefs import compute_advice as advice_rules
from cryo_savanna.jobdefs.cli_tools import CliVariant
from cryo_savanna.jobdefs.flags import (ADVANCED_TAB, Flag, FlagSource, has_advanced_tab, job_flags, option_flags,
                                        program_for)
from cryo_savanna.jobdefs.model import JobVariant, OptionDef, Row
from cryo_savanna.jobdefs.pytom_jobs import PytomVariant
from cryo_savanna.project import references
from cryo_savanna.project.jobstar import JobStar
from cryo_savanna.project.pipeline import Pipeline
from cryo_savanna.project.presets import PresetError, PresetStore, is_input
from cryo_savanna.project.scratch import SCRATCH_KEY
from cryo_savanna.project.scratch import base_dir as scratch_base_dir
from cryo_savanna.project.selection import interactive_kind
from cryo_savanna.ui.flag_panel import AdvancedPanel, FlagsTask
from cryo_savanna.ui.job_drag import dragged_job
from cryo_savanna.ui.pacing import pace_splitters
from cryo_savanna.ui.presets_dialog import ManagePresetsDialog, SavePresetDialog

MODE_NEW, MODE_CONTINUE, MODE_OVERWRITE = "new", "continue", "overwrite"
EXTRA_ARGS = "other_args"
# job types whose interactive step cryo-savanna can do itself, and RELION's own tool for it
RELION_SELECTORS = {"relion.select": "relion_display", "relion.excludetilts": "napari"}
# the rows the compute suggestion is shown under (the last of them on each tab)
HINT_KEYS = (advice_rules.MPI, advice_rules.THREADS, advice_rules.CLI_THREADS, advice_rules.POOL,
             advice_rules.GPU_IDS)
PARTICLES_TTL_S = 60.0
SPECS = SpecsCache()  # one for the whole session: this machine is looked at once in a while


def qt_file_filter(pattern: str) -> str:
    """RELION's file pattern ('STAR files (*.star) \\t Maps (*.{mrc,map})') -> a Qt name filter."""
    out = []
    for part in (p.strip() for p in pattern.split("\t")):
        if not part:
            continue

        def expand(m: re.Match) -> str:
            stem, alts = m.group(1), m.group(2).split(",")
            return " ".join(stem + a for a in alts)

        part = re.sub(r"([^\s(]*)\{([^}]*)\}", expand, part)
        out.append(part if "(" in part else f"{part} ({part})")
    out.append("All files (*)")
    return ";;".join(out)


def pattern_globs(pattern: str) -> list[str]:
    """The file name globs of RELION's file pattern ([]: any file)."""
    globs = [g for part in qt_file_filter(pattern).split(";;")[:-1]
             for m in [re.search(r"\(([^)]*)\)", part)] if m for g in m.group(1).split()]
    return [] if "*" in globs else globs


def _before_nth(label: str, n: int) -> str:
    """FileName::beforeNthOf('.', n): the label up to its n-th dot (all of it if it has fewer)."""
    parts = label.split(".")
    return ".".join(parts[:n]) if n < len(parts) else label


def node_matches(node_label: str, node_depth: int, wanted: str, depth: int) -> bool:
    """Whether a pipeline node shows up in RELION's browser for an input asking for ``wanted``.

    RELION files every node under .Nodes/<kind>/, and nodes with a deeper type also under
    .Nodes/<label up to that depth>/; an input browses .Nodes/<wanted up to its depth>/.
    """
    if not wanted:
        return False
    if wanted == "*":  # CLI tools: any file of the pipeline
        return True
    if depth <= 1:
        return node_label.split(".", 1)[0] == wanted.split(".", 1)[0]
    return node_depth > 1 and _before_nth(node_label, node_depth) == _before_nth(wanted, depth)


def _name_matches(name: str, pattern: str) -> bool:
    """A pattern naming a file ("pytom match (*pytom_match.star)") also limits the nodes listed; the
    usual ones (*.star, *.mrc) do not."""
    globs = re.findall(r"\(([^)]*)\)", pattern)
    specific = [g for part in globs for g in part.split() if not re.fullmatch(r"\*\.[\w{},]+", g)]
    return not specific or any(fnmatch.fnmatch(os.path.basename(name), g) for g in specific)


# ---------------------------------------------------------------------------- option widgets

class OptionWidget(QWidget):
    changed = Signal()

    def __init__(self, opt: OptionDef, editor: "JobEditor"):
        super().__init__()
        self.opt = opt
        self.editor = editor
        self.layout_ = QHBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.layout_.setSpacing(4)

    def value(self) -> str:
        raise NotImplementedError

    def set_value(self, v: str) -> None:
        raise NotImplementedError

    def focus_target(self) -> QWidget:
        return self


class ChoiceWidget(OptionWidget):
    """Yes/No options and RELION's radio menus. A value not in the list (e.g. a Schemes $$variable) is kept."""

    def __init__(self, opt: OptionDef, editor: "JobEditor"):
        super().__init__(opt, editor)
        self.combo = QComboBox()
        self.combo.addItems(["Yes", "No"] if opt.kind == "boolean" else list(opt.choices))
        self.combo.currentTextChanged.connect(lambda _: self.changed.emit())
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.layout_.addWidget(self.combo)
        self.layout_.addStretch(1)

    def value(self) -> str:
        return self.combo.currentText()

    def set_value(self, v: str) -> None:
        if self.combo.findText(v) < 0:
            self.combo.addItem(v)
        self.combo.setCurrentText(v)

    def focus_target(self) -> QWidget:
        return self.combo


class TextWidget(OptionWidget):
    def __init__(self, opt: OptionDef, editor: "JobEditor"):
        super().__init__(opt, editor)
        self.edit = QLineEdit()
        self.edit.textChanged.connect(lambda _: self.changed.emit())
        self.layout_.addWidget(self.edit, 1)

    def value(self) -> str:
        return self.edit.text()

    def set_value(self, v: str) -> None:
        if self.edit.text() != v:
            self.edit.setText(v)

    def focus_target(self) -> QWidget:
        return self.edit


class SliderWidget(TextWidget):
    """A number with a slider over RELION's range. Typed text is kept exactly (RELION allows values
    outside the slider range)."""

    STEPS_MAX = 1000

    def __init__(self, opt: OptionDef, editor: "JobEditor"):
        super().__init__(opt, editor)
        self.edit.setMaximumWidth(110)
        self.slider = None
        self._syncing = False
        self.range: tuple[float, float] | None = None  # (min, max) of the slider; None: no slider
        lo, hi = opt.min, opt.max
        if lo is not None and hi is not None and hi > lo:
            self.range = (lo, hi)
            step = opt.step if opt.step and opt.step > 0 else (hi - lo) / 100
            self.n = max(1, min(self.STEPS_MAX, round((hi - lo) / step)))
            self.slider = QSlider(Qt.Horizontal)
            self.slider.setRange(0, self.n)
            self.slider.valueChanged.connect(self._from_slider)
            self.layout_.addWidget(self.slider, 1)
            self.edit.textChanged.connect(self._to_slider)
        else:
            self.layout_.addStretch(1)

    def _from_slider(self, i: int) -> None:
        if self._syncing or self.range is None:
            return
        lo, hi = self.range
        v = lo + (hi - lo) * i / self.n
        step = self.opt.step or 0
        if step >= 1 and float(step).is_integer() and float(lo).is_integer():
            text = str(int(round(v)))
        else:
            text = f"{v:.6g}"
        self._syncing = True
        self.edit.setText(text)
        self._syncing = False

    def _to_slider(self, text: str) -> None:
        if self._syncing or self.slider is None or self.range is None:
            return
        try:
            v = float(text)
        except ValueError:
            return
        lo, hi = self.range
        self._syncing = True
        self.slider.setValue(round((min(max(v, lo), hi) - lo) / (hi - lo) * self.n))
        self._syncing = False

    def set_value(self, v: str) -> None:
        super().set_value(v)
        self._to_slider(v)


if TYPE_CHECKING:  # a mixin of OptionWidgets: what it uses of them
    _DropBase = OptionWidget
else:
    _DropBase = object


class DropTarget(_DropBase):
    """An input field that takes a job dragged from the list or the tree (ui/job_drag.py): one of the job's outputs
    that fits it (JobEditor.drop_choices), chosen from a menu when several do. While a job is dragged, the fields
    it fits are tinted (JobEditor.show_drag)."""

    TINT, HOVER = 0.35, 0.6  # how much of the highlight colour: a field the job fits, the one it is over

    def _init_drops(self) -> None:
        self.setAcceptDrops(True)  # the line edit and the combo box pass on drags of a job (no text in them)
        self._mark = 0.0

    def takes_drops(self) -> bool:
        """In use and editable (a reference map set from a list of several is not)."""
        return self.isEnabled() and self.focus_target().isEnabled()

    def _event_job(self, e) -> str | None:
        job = dragged_job(e.mimeData())
        return job if job is not None and self.takes_drops() and self.editor.drop_choices(self.opt.key, job) else None

    def dragEnterEvent(self, e) -> None:
        if self._event_job(e) is None:
            e.ignore()
            return
        e.acceptProposedAction()
        self.set_drop_mark(self.HOVER)

    def dragMoveEvent(self, e) -> None:
        if self._event_job(e) is None:
            e.ignore()
            return
        e.acceptProposedAction()

    def dragLeaveEvent(self, e) -> None:
        self.set_drop_mark(self.TINT if self.editor.dragging else 0.0)

    def dropEvent(self, e) -> None:
        job = self._event_job(e)
        if job is None:
            e.ignore()
            return
        e.acceptProposedAction()
        self.set_drop_mark(0.0)
        pos = e.position().toPoint() if hasattr(e, "position") else e.pos()
        self.editor.drop_job(self.opt.key, job, self.mapToGlobal(pos))

    def set_drop_mark(self, amount: float) -> None:
        """Tint the field's box with this much of the highlight colour (0: as it was)."""
        if amount == self._mark:
            return
        self._mark = amount
        target = self.focus_target()
        if not amount:
            target.setPalette(QPalette())  # the window's again
            return
        pal = target.palette()
        base, hi = self.palette().color(QPalette.Base), self.palette().color(QPalette.Highlight)
        mix = QColor.fromRgbF(*(a + (b - a) * amount for a, b in zip(base.getRgbF()[:3], hi.getRgbF()[:3])))
        for role in (QPalette.Base, QPalette.Button):
            pal.setColor(role, mix)
        target.setPalette(pal)


class FileWidget(DropTarget, TextWidget):
    def __init__(self, opt: OptionDef, editor: "JobEditor"):
        super().__init__(opt, editor)
        self.browse = QToolButton()
        self.browse.setText("…")
        self.browse.setToolTip("Browse")
        self.browse.clicked.connect(self._browse)
        self.layout_.addWidget(self.browse)
        self._init_drops()

    def _start_dir(self) -> Path:
        proj = self.editor.project_dir
        d = self.opt.directory
        if d == "CURRENT_ODIR" and self.editor.job:
            return proj / self.editor.job
        if d and (proj / d).is_dir():
            return proj / d
        current = self.value()
        if current and (proj / current).parent.is_dir():
            return (proj / current).parent
        return proj

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, self.opt.label.rstrip(": "), str(self._start_dir()),
                                              qt_file_filter(self.opt.pattern) if self.opt.pattern else "")
        if path:
            self.set_value(self.editor.relative(path))


class FolderWidget(FileWidget):
    """A folder, chosen with the system's folder dialog (or typed)."""

    def __init__(self, opt: OptionDef, editor: "JobEditor"):
        super().__init__(opt, editor)
        self.browse.setToolTip("Choose a folder")

    def _start_dir(self) -> Path:
        proj = self.editor.project_dir
        current = self.value()
        if current and "{" not in current and (proj / current).is_dir():
            return proj / current
        return super()._start_dir()

    def _browse(self) -> None:
        path = QFileDialog.getExistingDirectory(self, self.opt.label.rstrip(": "), str(self._start_dir()))
        if path:
            self.set_value(self.editor.relative(path))


class NodeWidget(FileWidget):
    """Input node: outputs of earlier jobs with the right node type (newest first), or any file."""

    def __init__(self, opt: OptionDef, editor: "JobEditor"):
        OptionWidget.__init__(self, opt, editor)
        self.combo = QComboBox()
        self.combo.setEditable(True)
        self.combo.setInsertPolicy(QComboBox.NoInsert)
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(30)
        self.combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.edit = self.combo.lineEdit()
        self.edit.textChanged.connect(lambda _: self.changed.emit())
        self.layout_.addWidget(self.combo, 1)
        self.browse = QToolButton()
        self.browse.setText("…")
        self.browse.setToolTip("Browse")
        self.browse.clicked.connect(self._browse)
        self.layout_.addWidget(self.browse)
        self._init_drops()
        self.fill(editor.pipeline)

    def fill(self, pipeline: Pipeline | None) -> None:
        current = self.value()
        self.combo.blockSignals(True)
        self.combo.clear()
        if pipeline is not None:
            nodes = [n for n in pipeline.nodes.values() if n.producer and node_matches(
                n.type_label, n.type_depth, self.opt.node_type, self.opt.node_type_depth)
                and _name_matches(n.name, self.opt.pattern)]
            for n in reversed(nodes):  # newest jobs first
                pr = pipeline.processes.get(n.producer) if n.producer else None
                alias = f"   ({pr.alias.rstrip('/')})" if pr is not None and pr.has_alias else ""
                self.combo.addItem(n.name + alias, n.name)
        self.combo.setCurrentIndex(-1)
        self.combo.blockSignals(False)
        self.set_value(current)

    def value(self) -> str:
        i = self.combo.currentIndex()
        text = self.edit.text()
        if i >= 0 and text == self.combo.itemText(i):
            return self.combo.itemData(i)  # shown with its alias, stored as the node name
        return text

    def set_value(self, v: str) -> None:
        i = self.combo.findData(v)
        if i >= 0:
            self.combo.setCurrentIndex(i)
        else:
            self.combo.setCurrentIndex(-1)
            self.edit.setText(v)

    def focus_target(self) -> QWidget:
        return self.combo


_JOB_DIR = re.compile(r"(?:\./)?([^/\s]+/[^/\s]+/)")  # Type/jobNNN/ (or Type/alias/) at the start of a path


def _input_job(value: str, pipeline: Pipeline, dirs: dict[str, str], project: str) -> str | None:
    """The job of the pipeline an input field's value comes from (JobEditor.input_jobs), or None.
    ``dirs``: job directory or alias directory -> job; ``project``: the project's path, with a slash."""
    v = value.strip()
    if not v:
        return None
    if v.startswith(project):
        v = v[len(project):]
    node = pipeline.nodes.get(v)
    if node is not None and node.producer:
        return node.producer
    m = _JOB_DIR.match(v)
    return dirs.get(m.group(1)) if m else None


def make_widget(opt: OptionDef, editor: "JobEditor") -> OptionWidget:
    if opt.kind in ("boolean", "radio"):
        return ChoiceWidget(opt, editor)
    if opt.kind == "slider":
        return SliderWidget(opt, editor)
    if opt.kind == "inputnode":
        return NodeWidget(opt, editor)
    if opt.kind == "filename":
        return FileWidget(opt, editor)
    if opt.kind == "folder":
        return FolderWidget(opt, editor)
    return TextWidget(opt, editor)


# ---------------------------------------------------------------------------- editor

class _HelpFilter(QObject):
    """Shows an option's help in the editor's help box when it gets focus or the mouse."""

    def __init__(self, editor: "JobEditor", key: str):
        super().__init__(editor)
        self.editor, self.key = editor, key

    def eventFilter(self, obj, ev):
        if ev.type() in (QEvent.FocusIn, QEvent.Enter):
            self.editor.show_help(self.key)
        return False


def _scratch_base(values: dict[str, str]) -> None:
    """Show the scratch directory chosen, not a savanna_NNN a job got in it (whether one is needed is
    decided again when the job starts)."""
    if SCRATCH_KEY in values:
        values[SCRATCH_KEY] = scratch_base_dir(values[SCRATCH_KEY])


class JobEditor(QWidget):
    """Edit a new job or continue an existing one. Emits ``submit`` with the job.star to use."""

    submit = Signal(object, str, bool)  # JobStar, alias, schedule_only
    submit_many = Signal(object, bool)  # [(JobStar, alias, values)] of Variations…, schedule_only
    closed = Signal()
    inputs_changed = Signal(object)  # {job: [labels of the fields that take its outputs]} (input_jobs)
    _specs_ready = Signal()  # emitted from a lookup thread: the machine, a queue node or particles are known

    def __init__(self, env: RelionEnv, type_names: dict[str, str], parent=None, flag_source: FlagSource | None = None,
                 presets: PresetStore | None = None, relion_version: str = ""):
        super().__init__(parent)
        self.presets = presets if presets is not None else PresetStore()  # the user's setting presets
        self.relion_version = relion_version  # of the job definitions: saved with a preset
        self.loaded_preset: str | None = None  # the preset loaded into the form, for "Update"
        self.env = env
        self.type_names = type_names
        self.flag_source = flag_source or FlagSource()
        self.advanced: AdvancedPanel | None = None  # the "Advanced parameters" tab (flag_panel.py)
        self.advanced_tab = -1  # its index
        self.flags_program: str | None = None
        self.source_job: str | None = None  # the job a new one is cloned from
        # several reference maps of a 3D classification (project/references.py): their list, the button that
        # chooses them and the line under "Reference map:" that names them
        self.references: list[str] = []
        self.refs_button: QToolButton | None = None
        self.refs_line: QLabel | None = None
        self._flags_pool = QThreadPool(self)
        self._flags_pool.setMaxThreadCount(1)
        self._flag_tasks: set[FlagsTask] = set()
        self.project_dir = Path(".")
        self._project_prefix = ""  # the project's absolute path with a slash (set_project)
        self.pipeline: Pipeline | None = None
        self.variant: JobVariant | None = None
        self.options: dict[str, OptionDef] = {}
        self.widgets: dict[str, OptionWidget] = {}
        self.labels: dict[str, QLabel] = {}
        self.markers: dict[str, QLabel] = {}
        # rows with box sizes: (row, its box-size keys, the warning under it, the row's label)
        self.box_warnings: list[tuple[Row, list[str], QLabel, QLabel]] = []
        # the compute suggestion (jobdefs/compute_advice.py): (the line under a row, that row's label)
        self.compute_hints: list[tuple[QLabel, QLabel]] = []
        self.advice: advice_rules.Advice | None = None
        self.submit_preview_link: QLabel | None = None  # under "Standard submission script", while it is sent to a queue
        self.specs_cache = SPECS
        self._specs_ready.connect(lambda: self._update_compute_hints())
        self.rows: list[tuple[int, Row, list[QWidget]]] = []  # (tab index, row, widgets to show/hide)
        self.selector: QComboBox | None = None  # "Selection window" of jobs cryo-savanna can do itself
        self.mode = MODE_NEW
        self.job: str | None = None  # the job being continued
        self.readonly = False
        self.can_run = True
        self._reason = ""  # why jobs cannot run (set_permissions), shown in the status line
        self.own_scratch = False  # each job a savanna_NNN of its scratch directory (Preferences)
        self._inputs: dict[str, list[str]] = {}  # input_jobs, as last told (inputs_changed)
        self.dragging: str | None = None  # a job dragged from the list or the tree (show_drag)

        self.title = QLabel()
        f = QFont(self.font())
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() * 1.15)
        self.title.setFont(f)
        self.subtitle = QLabel()
        self.subtitle.setWordWrap(True)
        self.alias = QLineEdit()
        self.alias.setPlaceholderText("optional")
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find option")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._apply_search)
        self.only_changed = QCheckBox("Only changed")
        self.only_changed.toggled.connect(lambda _: self._apply_search())
        self.reset = QPushButton("Defaults")
        self.reset.setToolTip("Set every option to RELION's default (with this shell's RELION_* settings and "
                              "the scratch directory of the preferences)")
        self.reset.clicked.connect(self._reset_defaults)
        self.presets_btn = QPushButton("Setting presets")
        self.presets_btn.setToolTip("Named settings of this job type, saved by you for every project: load one, "
                                    "save the current settings as one, or edit them")
        self.presets_menu = QMenu(self.presets_btn)
        self.presets_menu.aboutToShow.connect(self._fill_presets_menu)
        self.presets_btn.setMenu(self.presets_menu)
        self.presets_btn.setEnabled(False)  # until a job type is chosen

        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        self.help = QTextBrowser()
        self.help.setOpenExternalLinks(True)  # the sources a help cites (EMAN2's box sizes)
        self.help.setMinimumHeight(60)

        self.run_btn = QPushButton("Run now")
        self.run_btn.setDefault(True)
        self.schedule_btn = QPushButton("Schedule")
        self.variations_btn = QPushButton("Variations…")
        self.variations_btn.setToolTip("Several jobs from this form: choose options and their values, one job "
                                       "for every combination (each with its own alias)")
        self.variations_btn.clicked.connect(lambda: self.open_variations())
        self.close_btn = QPushButton("Close")
        self.close_btn.setToolTip("Hide the job editor (Esc); Ctrl+E shows it again, as it was filled in")
        self.run_btn.clicked.connect(lambda: self._submit(False))
        self.schedule_btn.clicked.connect(lambda: self._submit(True))
        self.close_btn.clicked.connect(self.closed.emit)
        self.status = QLabel()
        self.status.setWordWrap(True)

        top = QGridLayout()
        top.addWidget(self.title, 0, 0, 1, 4)
        top.addWidget(self.subtitle, 1, 0, 1, 4)
        self.alias_label = QLabel("Alias:")
        top.addWidget(self.alias_label, 2, 0)
        top.addWidget(self.alias, 2, 1)
        top.addWidget(self.search, 2, 2)
        top.addWidget(self.only_changed, 2, 3)
        top.addWidget(self.reset, 2, 4)
        top.addWidget(self.presets_btn, 2, 5)
        top.setColumnStretch(1, 1)
        top.setColumnStretch(2, 1)

        buttons = QHBoxLayout()
        buttons.addWidget(self.status, 1)
        buttons.addWidget(self.close_btn)
        buttons.addWidget(self.variations_btn)
        buttons.addWidget(self.schedule_btn)
        buttons.addWidget(self.run_btn)

        split = QSplitter(Qt.Vertical)
        split.addWidget(self.tabs)
        split.addWidget(self.help)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        pace_splitters(split)

        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(split, 1)
        lay.addLayout(buttons)

    # ------------------------------------------------------------------ loading
    def set_project(self, project_dir: Path, pipeline: Pipeline | None) -> None:
        self.project_dir = Path(project_dir)
        self._project_prefix = os.path.abspath(self.project_dir).rstrip("/") + "/"  # input_jobs: once, not per key
        self.update_pipeline(pipeline)

    def update_pipeline(self, pipeline: Pipeline | None) -> None:
        """Refresh the input-node lists (keeps what is typed or chosen)."""
        self.pipeline = pipeline
        for w in self.widgets.values():
            if isinstance(w, NodeWidget):
                w.fill(pipeline)
        if self.references and self.mode == MODE_NEW and self.widgets[references.KEY].value() != self._refs_path():
            self.widgets[references.KEY].set_value(self._refs_path())  # the directory the new job gets moved on
        self._update_inputs()

    def new_job(self, variant: JobVariant, values: dict[str, str] | None = None, note: str = "",
                source_job: str | None = None) -> None:
        """Edit a new job of this type. ``values`` overrides the defaults (remembered settings, a clone
        of ``source_job``)."""
        self.mode, self.job, self.source_job = MODE_NEW, None, source_job
        self._build(variant)
        start = variant.default_values(self.env)
        for k, v in (values or {}).items():
            if k in start:
                start[k] = v
        if self.own_scratch:
            _scratch_base(start)
        self._set_values(start)
        name = self._type_name(variant)
        self.title.setText(f"New job: {name}" + (" (tomo)" if variant.is_tomo else ""))
        self.subtitle.setText(note)
        self.alias.clear()
        self._update_mode_widgets()

    def continue_job(self, job: str, jobstar: JobStar, variant: JobVariant) -> None:
        """Edit the continue-mode options of an existing job."""
        self.mode, self.job, self.source_job = MODE_CONTINUE, job, job
        self._build(variant)
        values, ignored = variant.values_from_jobstar(jobstar, self.env)
        self._set_values(values)
        name = self._type_name(variant)
        self.title.setText(f"Continue {job.rstrip('/')}: {name}")
        note = "Only the options RELION allows to change when continuing can be edited."
        if ignored:
            note += f" Dropped options unknown to RELION 5.1: {', '.join(ignored)}."
        self.subtitle.setText(note)
        self._update_mode_widgets()

    def overwrite_job(self, job: str, jobstar: JobStar, variant: JobVariant, alias: str = "") -> None:
        """Edit every option of an existing job, to run it again in its own directory."""
        self.mode, self.job, self.source_job = MODE_OVERWRITE, job, job
        self._build(variant)
        values, ignored = variant.values_from_jobstar(jobstar, self.env)
        if self.own_scratch:
            _scratch_base(values)  # it runs again in a scratch directory of its own
        self._set_values(values)
        name = self._type_name(variant)
        self.title.setText(f"Overwrite {job.rstrip('/')}: {name}")
        note = (f"Runs as a new job in {job.rstrip('/')}: the current job and its files go to Trash/ first. "
                "Jobs that used its outputs stay, but their results come from the old run.")
        if ignored:
            note += f" Dropped options unknown to RELION 5.1: {', '.join(ignored)}."
        self.subtitle.setText(note)
        self.alias.setText(alias)
        self._update_mode_widgets()

    def _type_name(self, variant: JobVariant) -> str:
        if isinstance(variant, PytomVariant):  # pytom, AreTomo3, tomogram masks (jobdefs/external_jobs.py)
            return f"{variant.program} (runs as an External job)"
        if isinstance(variant, CliVariant):
            return f"{variant.program} (CLI tool, runs as an External job)"
        return self.type_names.get(variant.label, variant.dirname)

    def set_permissions(self, readonly: bool, can_run: bool, reason: str = "") -> None:
        """Asked again at every new snapshot of the project: only a change does something, so what the status
        line says ("Class2D/job019 scheduled.") stays until there is something new to say."""
        if (readonly, can_run, reason) == (self.readonly, self.can_run, self._reason):
            return
        old, self._reason = self._reason, reason
        self.readonly, self.can_run = readonly, can_run
        self._update_mode_widgets(clear_status=False)
        if reason:
            self.status.setText(reason)
        elif old and self.status.text() == old:  # the reason shown before is gone
            self.status.setText("")

    def _update_mode_widgets(self, clear_status: bool = True) -> None:
        is_new = self.mode != MODE_CONTINUE  # a new job, or one that replaces an old one
        self.alias.setVisible(is_new)
        self.alias_label.setVisible(is_new)
        self.schedule_btn.setVisible(is_new)
        self.variations_btn.setVisible(self.mode == MODE_NEW)
        self.run_btn.setText({MODE_NEW: "Run now", MODE_CONTINUE: "Continue now",
                              MODE_OVERWRITE: "Overwrite now"}[self.mode])
        enabled = not self.readonly and self.can_run and self.variant is not None
        self.presets_btn.setEnabled(self.variant is not None and self.mode != MODE_CONTINUE)
        self.run_btn.setEnabled(enabled)
        self.schedule_btn.setEnabled(enabled)
        self.variations_btn.setEnabled(enabled)
        if clear_status:
            self.status.setText("")
        self._update_states()

    def _build(self, variant: JobVariant) -> None:
        options = variant.resolved_options(self.env)  # first: a bad RELION_* value leaves the editor as it was
        self.variant, self.options = variant, options
        self.loaded_preset = None
        self.widgets.clear()
        self.labels.clear()
        self.markers.clear()
        self.rows.clear()
        self.box_warnings.clear()
        self.compute_hints.clear()
        self.advice = None
        self.submit_preview_link = None
        box_keys = box_sizes.box_options(variant.key)
        advised = advice_rules.covered(variant.key, options)
        self.advanced, self.advanced_tab = None, -1
        self.flags_program = None
        self.selector = None
        self.references, self.refs_button, self.refs_line = [], None, None
        while self.tabs.count():
            w = self.tabs.widget(0)
            self.tabs.removeTab(0)
            w.deleteLater()
        advanced = has_advanced_tab(variant)
        extra_row: Row | None = None  # "Additional arguments:", for the Advanced parameters tab
        for ti, tab in enumerate(variant.resolved_tabs(self.env)):
            page = QWidget()
            grid = QGridLayout(page)
            grid.setColumnStretch(1, 1)
            grid.setVerticalSpacing(4)
            r = 0
            hint_rows = [i for i, rw in enumerate(tab.rows) if advised and any(k in HINT_KEYS and k in options
                                                                                for k in rw.keys)]
            if tab.label == "Running" and variant.label in RELION_SELECTORS:
                grid.addWidget(QLabel("Selection window:"), r, 0, Qt.AlignRight | Qt.AlignVCenter)
                grid.addWidget(self._make_selector(RELION_SELECTORS[variant.label]), r, 1)
                r += 1
            for ri, row in enumerate(tab.rows):
                keys = [k for k in row.keys if k in self.options]
                if not keys:
                    continue
                if advanced and keys == [EXTRA_ARGS]:
                    extra_row = row
                    continue
                label, field, marker = self._row_parts(ti, row, keys)
                grid.addWidget(label, r, 0)
                grid.addWidget(field, r, 1)
                grid.addWidget(marker, r, 2)
                r += 1
                boxes = [k for k in keys if k in box_keys]
                if boxes:  # a line under the field, shown when the size is not a good one
                    warn = QLabel()
                    warn.setWordWrap(True)
                    warn.setTextFormat(Qt.RichText)
                    warn.setOpenExternalLinks(True)
                    warn.hide()
                    grid.addWidget(warn, r, 1, 1, 2)
                    self.box_warnings.append((row, boxes, warn, label))
                    r += 1
                if hint_rows and ri == hint_rows[-1]:  # the suggested MPI, threads, pool and GPUs
                    hint = QLabel()
                    hint.setWordWrap(True)
                    hint.setTextFormat(Qt.RichText)
                    hint.linkActivated.connect(self._on_hint_link)
                    grid.addWidget(hint, r, 1, 1, 2)
                    self.compute_hints.append((hint, label))
                    r += 1
                if "qsubscript" in keys:  # the script RELION would write, before it does
                    link = QLabel("<a href='preview'>Preview submission script…</a>")
                    link.setToolTip("The run_submit.script RELION writes when it sends the job, from these settings, "
                                    "and what may be wrong with it (partition, time limit, GPUs, empty fields)")
                    link.linkActivated.connect(lambda _href: self.preview_submission())
                    grid.addWidget(link, r, 1, 1, 2)
                    self.submit_preview_link = link
                    r += 1
                if keys == [references.KEY] and references.supported(variant.label):
                    grid.addWidget(self._make_references(), r, 1, 1, 2)
                    r += 1
            grid.setRowStretch(r, 1)
            self._add_tab(page, tab.label)
        if extra_row is not None:
            self.advanced_tab = self.tabs.count()
            panel = AdvancedPanel(lambda opt: make_widget(opt, self))
            panel.place_box(*self._row_parts(self.advanced_tab, extra_row, [EXTRA_ARGS]))
            panel.edited.connect(self.widgets[EXTRA_ARGS].set_value)
            panel.flag_focused.connect(self.show_flag_help)
            self.advanced = panel
            self._add_tab(panel, ADVANCED_TAB)
        self.search.clear()
        self.only_changed.setChecked(False)
        self.help.setHtml("<p style='color:gray'>Point at an option to see its help.</p>")

    def _add_tab(self, page: QWidget, label: str) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(page)
        self.tabs.addTab(scroll, label)

    def _row_parts(self, ti: int, row: Row, keys: list[str]) -> tuple[QLabel, QWidget, QLabel]:
        """The label, field(s) and changed-marker of one row of tab ``ti``, kept in self.rows."""
        if len(keys) == 1:
            label = QLabel(self.options[keys[0]].label.strip())
            field: QWidget = self._field(keys[0])
        else:  # RELION's place2/place3: several options on one line
            label = QLabel(row.label.strip() or self.options[keys[0]].label.strip())
            field = QWidget()
            h = QHBoxLayout(field)
            h.setContentsMargins(0, 0, 0, 0)
            for k in keys:
                h.addWidget(QLabel(self.options[k].label.strip()))
                h.addWidget(self._field(k), 1)
        label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        label.setToolTip(self._tooltip(keys))
        marker = QLabel()
        marker.setFixedWidth(12)
        for k in keys:
            self.labels[k], self.markers[k] = label, marker
        self.rows.append((ti, row, [label, field, marker]))
        return label, field, marker

    def _make_selector(self, tool: str) -> QComboBox:
        self.selector = QComboBox()
        self.selector.addItems(["cryo-savanna's selector", f"RELION's ({tool})"])
        self.selector.setToolTip(
            "Where you make the selection when the job runs now. cryo-savanna's selector writes the same files "
            f"as {tool}.\nOnly for an interactive selection; scheduled jobs always run RELION's {tool}.")
        return self.selector

    @property
    def native_selector(self) -> bool:
        """Run now should open cryo-savanna's own selection window instead of RELION's tool."""
        return self.selector is not None and self.selector.currentIndex() == 0

    def _update_flags_program(self) -> None:
        """Show the flags of the program that gets the extra arguments with the current options."""
        if self.advanced is None or self.variant is None:
            return
        program = program_for(self.variant.label, self.values())
        if program == self.flags_program:
            return
        self.flags_program = program
        loading = self.flag_source.needs_run(program)
        self.advanced.set_program(program, job_flags(self.variant.label), self._option_name, loading)
        if loading:
            task = FlagsTask(self.flag_source, program)
            task.signals.done.connect(self._on_flags_ready)
            self._flag_tasks.add(task)
            self._flags_pool.start(task)
        else:
            self.advanced.set_flags(program, self.flag_source.flags(program))
            self._apply_search()

    def _on_flags_ready(self, program: str, flags) -> None:
        self._flag_tasks = {t for t in self._flag_tasks if t.program != program}
        if self.advanced is not None and program == self.flags_program:
            self.advanced.set_flags(program, flags)
            self._apply_search()

    def wait_flags(self) -> None:
        """Wait for --help runs in progress (tests)."""
        self._flags_pool.waitForDone()
        QApplication.processEvents()

    def _option_name(self, key: str) -> str:
        """An option as the form names it ("Number of iterations")."""
        o = self.options.get(key)
        return (o.label.strip().rstrip(":").strip() or key) if o is not None else key

    # ------------------------------------------------------------------ several references (3D classification)
    def _make_references(self) -> QLabel:
        """The "Several…" button of "Reference map:", and the line under it that names the maps chosen."""
        w = self.widgets[references.KEY]
        btn = QToolButton()
        btn.setText("Several…")
        btn.setToolTip("Start from more than one reference map, one class each: cryo-savanna writes their list "
                       f"to {references.FILE} in the job's directory, and this field names that file")
        btn.clicked.connect(lambda: self.open_references())
        w.layout_.addWidget(btn)
        line = QLabel()
        line.setWordWrap(True)
        line.setTextFormat(Qt.RichText)
        line.linkActivated.connect(self._on_refs_link)
        line.hide()
        self.refs_button, self.refs_line = btn, line
        return line

    def _refs_path(self) -> str:
        """The list of references of the job in the form: in the directory it will get (or has)."""
        return references.path_in(self.job_dir())

    def _sync_references(self) -> None:
        """Whether "Reference map:" names a list of references (that of a job cloned, overwritten, continued, or
        of the last job of this type), and if so take its maps; a new job writes its own list, in its own
        directory."""
        if self.refs_line is None:
            self.references = []
            return
        w = self.widgets[references.KEY]
        if self.references and w.value() == self._refs_path():
            maps = self.references  # still the list chosen (a preset, Defaults keep the inputs)
        else:
            maps = self.references = references.read(self.project_dir, w.value()) or []
            if maps and self.mode != MODE_CONTINUE:
                w.set_value(self._refs_path())
        if maps and self.mode != MODE_CONTINUE:  # (also after a preset with its own number of classes)
            self.widgets[references.NR_CLASSES].set_value(str(len(maps)))

    def _locked_by_references(self, key: str) -> str:
        """Why an option is set from the list of references ("": it is not)."""
        if not self.references:
            return ""
        n = len(self.references)
        if key == references.KEY:
            return f"names the list of the {n} reference maps (Several…)"
        if key == references.NR_CLASSES:
            return f"one class for each of the {n} reference maps"
        return ""

    def _update_refs_line(self) -> None:
        line = self.refs_line
        if line is None:
            return
        row_shown = references.KEY in self.labels and not self.labels[references.KEY].isHidden()
        if not self.references or not row_shown:
            line.hide()
            return
        dim = self.palette().color(QPalette.PlaceholderText).name()
        maps = "; ".join(f"{i}. <tt>{html.escape(m)}</tt>" for i, m in enumerate(self.references, start=1))
        links = (" <a href='edit'>Change…</a> · <a href='single'>Use one map</a>"
                 if self.refs_button is not None and self.refs_button.isEnabled() else "")
        where = ("read from the file above" if self.mode == MODE_CONTINUE
                 else "written to the file above when the job is added")
        line.setText(f"<b>{len(self.references)} reference maps</b>, one class each: {maps}.{links}"
                     f"<br><span style='color:{dim}'>{where}</span>")
        line.show()

    def _on_refs_link(self, href: str) -> None:
        if href == "edit":
            self.open_references()
        elif href == "single":
            self.set_references(self.references[:1])

    def open_references(self, dialog_hook=None) -> bool:
        """Choose the reference maps (ui/references_dialog.py). ``dialog_hook(dlg)``: instead of showing it
        (tests), its answer the dialog's."""
        from cryo_savanna.ui.references_dialog import ReferencesDialog
        w = self.widgets.get(references.KEY)
        if not isinstance(w, NodeWidget):
            return False
        current = list(self.references)
        if not current and w.value().strip() not in ("", "None"):
            current = [w.value().strip()]
        nodes = [(w.combo.itemData(i), w.combo.itemText(i)) for i in range(w.combo.count())]
        opt = self.options[references.KEY]
        dlg = ReferencesDialog(self, current, nodes, str(w._start_dir()), self.relative,
                               qt_file_filter(opt.pattern) if opt.pattern else "")
        accepted = dialog_hook(dlg) if dialog_hook is not None else dlg.exec() == QDialog.Accepted
        if accepted:
            self.set_references(dlg.maps())
        return bool(accepted)

    def set_references(self, maps: list[str]) -> None:
        """Two maps or more: the job starts from them, one class each; one: that map is the reference."""
        maps = [m for m in dict.fromkeys(m.strip() for m in maps) if m]
        w = self.widgets[references.KEY]
        if len(maps) >= 2:
            self.references = maps  # first: the field's change then keeps them
            w.set_value(self._refs_path())
            self.widgets[references.NR_CLASSES].set_value(str(len(maps)))
        else:
            self.references = []
            w.set_value(maps[0] if maps else "")
        self._update_states()

    def reference_maps(self) -> list[str]:
        """The maps of the job's list of references, to write when it is added ([]: one map, as RELION has it)."""
        w = self.widgets.get(references.KEY)
        return list(self.references) if self.references and w is not None and w.value() == self._refs_path() else []

    def _field(self, key: str) -> OptionWidget:
        w = make_widget(self.options[key], self)
        w.changed.connect(lambda k=key: self._on_changed(k))
        w.setToolTip(self._tooltip([key]))
        filt = _HelpFilter(self, key)
        for target in {w, w.focus_target()}:
            target.installEventFilter(filt)
        self.widgets[key] = w
        return w

    def _tooltip(self, keys: list[str]) -> str:
        o = self.options[keys[0]]
        tip = f"{', '.join(keys)}   (default: {o.default or '—'})"
        if o.help:
            tip += "\n\n" + o.help.strip()[:600]
        return tip

    # ------------------------------------------------------------------ values
    def refresh_defaults(self) -> None:
        """The defaults changed (Preferences): a new job's options left at the old default take the new one."""
        if self.variant is None:
            return
        try:
            options = self.variant.resolved_options(self.env)
        except RelionEnvError:
            return
        if options.keys() != self.options.keys():
            return  # other queue fields: shown the next time the editor opens
        vals = self.values()
        old, self.options = self.options, options
        if self.mode == MODE_NEW:
            for k in self.widgets:
                if vals[k] == old[k].default and options[k].default != old[k].default:
                    vals[k] = options[k].default
        self._set_values(vals)

    def _set_values(self, values: dict[str, str]) -> None:
        self._loading = True
        for k, w in self.widgets.items():
            w.set_value(values.get(k, self.options[k].default))
        self._sync_references()
        self._loading = False
        if self.advanced is not None:
            self.advanced.set_text(self.widgets[EXTRA_ARGS].value())
        self._update_states()
        self._update_flags_program()

    def values(self) -> dict[str, str]:
        """All options, as RELION writes them to job.star."""
        return {k: (self.widgets[k].value() if k in self.widgets else o.default) for k, o in self.options.items()}

    def jobstar(self, job_dir: str | None = None, values: dict[str, str] | None = None) -> JobStar:
        """The job.star to submit (of these values instead of the form's: Variations…). A CLI tool job needs
        its directory (outputs go there): the job being continued or overwritten, else the one the next new
        job will get."""
        v = self._variant
        vals = dict(values if values is not None else self.values())
        if self.references and vals.get(references.KEY) == self._refs_path():
            if job_dir:
                vals[references.KEY] = references.path_in(job_dir)  # (Pipeliner.add_job checks it again)
            vals[references.NR_CLASSES] = str(len(self.references))  # one class each, also in Variations…
        if self.is_cli:
            assert isinstance(v, (CliVariant, PytomVariant))  # the forms of their own (is_cli)
            return v.make_jobstar(vals, self.mode == MODE_CONTINUE, job_dir or self.job_dir(), self.pipeline)
        return JobStar(type_label=v.label, is_continue=self.mode == MODE_CONTINUE, is_tomo=v.is_tomo,
                       options=dict(vals))

    @property
    def _variant(self) -> JobVariant:
        """The form's job type (asked only once one is chosen)."""
        assert self.variant is not None, "no job type chosen yet"
        return self.variant

    @property
    def is_cli(self) -> bool:
        return getattr(self.variant, "is_cli", False)

    def job_dir(self) -> str:
        """The directory a new job will get, from the latest snapshot's job counter (no read here, on
        the GUI thread: a slow file system would freeze the window). A job added meanwhile makes the
        guess wrong; job_actions then writes the job.star again for the directory the job did get."""
        if self.job and self.mode != MODE_NEW:
            return self.job
        counter = self.pipeline.job_counter if self.pipeline is not None else 1
        return f"{self._variant.dirname}/job{counter:03d}/"

    def changed_options(self) -> dict[str, tuple[str, str]]:
        """key -> (default, value) for every option that differs from RELION's default."""
        vals = self.values()
        return {k: (o.default, vals[k]) for k, o in self.options.items() if vals[k] != o.default}

    def _on_changed(self, key: str) -> None:
        if getattr(self, "_loading", False):
            return
        if key == EXTRA_ARGS and self.advanced is not None:  # first: the counts of the search include its rows
            self.advanced.set_text(self.widgets[key].value())
        if key == references.KEY and not self.references:  # a list of references typed or browsed
            self._sync_references()
        self._update_states()
        self._update_flags_program()
        if self.only_changed.isChecked():
            self._apply_search()

    def _reset_defaults(self) -> None:
        if self.variant is None:
            return
        keep = {k: self.widgets[k].value() for k in self.widgets
                if self.mode == MODE_CONTINUE and not self._editable(k, self.values())}
        vals = self.variant.default_values(self.env)
        vals.update(keep)
        self._set_values(vals)

    # ------------------------------------------------------------------ setting presets
    def _fill_presets_menu(self) -> None:
        m = self.presets_menu
        m.clear()
        if self.variant is None:
            return
        names = self.presets.names(self.variant.key)
        for n in names:
            a = m.addAction(n)
            a.setToolTip(f"Load “{n}”: its options, RELION's defaults for the rest; the inputs stay")
            a.triggered.connect(lambda _=False, n=n: self.load_preset(n))
        if not names:
            m.addAction("No presets for this job type yet").setEnabled(False)
        m.addSeparator()
        m.addAction("Save current settings as…").triggered.connect(lambda _=False: self.save_preset_as())
        if self.loaded_preset in names:
            m.addAction(f"Update “{self.loaded_preset}” with the current settings").triggered.connect(
                lambda _=False: self.update_preset())
        m.addAction("Manage presets…").triggered.connect(lambda _=False: self.manage_presets())
        m.setToolTipsVisible(True)

    def load_preset(self, name: str) -> bool:
        """Set the preset's options; every other option back to RELION's default, but the inputs as they are
        (a preset that holds an input sets it). Not when continuing: only some options can change then."""
        v = self.variant
        if v is None or self.mode == MODE_CONTINUE:
            return False
        p = self.presets.get(v.key, name)
        if p is None:
            self.status.setText(f"There is no preset “{name}” any more.")
            return False
        current = self.values()
        try:
            vals = v.default_values(self.env)
        except RelionEnvError as e:
            self.status.setText(f"⚠ {e}")
            return False
        if self.own_scratch:
            _scratch_base(vals)
        vals.update({k: current[k] for k, o in self.options.items() if is_input(o)})
        vals.update({k: val for k, val in p.options.items() if k in self.options})
        self._set_values(vals)
        self.loaded_preset = name
        skipped = [k for k in p.options if k not in self.options]
        n = len(p.options) - len(skipped)
        self.status.setText(f"Preset “{name}” loaded: {n} option{'s' if n != 1 else ''}"
                            + (f"; not in this form (skipped): {', '.join(skipped)}" if skipped else "") + ".")
        if self.only_changed.isChecked():
            self._apply_search()
        return True

    def save_preset_as(self) -> str | None:
        """Ask for a name and the options to save (changed ones ticked, inputs not); the name saved."""
        v = self.variant
        if v is None:
            return None
        dlg = SavePresetDialog(self, v, self.options, self.values(), self.presets.names(v.key),
                               self.loaded_preset or "")
        if dlg.exec() != QDialog.Accepted:
            return None
        name = dlg.name.text()
        try:
            self.presets.save(v.key, name, dlg.chosen(), self.relion_version)
        except PresetError as e:
            self.status.setText(f"⚠ {e}")
            return None
        self.loaded_preset = name
        self.status.setText(f"Preset “{name}” saved ({len(dlg.chosen())} options).")
        return name

    def update_preset(self) -> bool:
        """The loaded preset's options, with the values in the form now (the same options as before)."""
        v, name = self.variant, self.loaded_preset
        if v is None or name is None:
            return False
        p = self.presets.get(v.key, name)
        if p is None:
            self.status.setText(f"There is no preset “{name}” any more.")
            return False
        vals = self.values()
        try:
            self.presets.set_options(v.key, name, {k: vals.get(k, old) for k, old in p.options.items()})
        except PresetError as e:
            self.status.setText(f"⚠ {e}")
            return False
        self.status.setText(f"Preset “{name}” updated.")
        return True

    def manage_presets(self) -> None:
        v = self.variant
        if v is None:
            return
        ManagePresetsDialog(self, self.presets, v.key, self._type_name(v), self.options,
                            select=self.loaded_preset).exec()
        if self.loaded_preset not in self.presets.names(v.key):  # renamed or deleted
            self.loaded_preset = None

    def _editable(self, key: str, values: dict[str, str]) -> bool:
        return self._variant.enabled_for_mode(self.options[key], self.mode == MODE_CONTINUE)

    def _update_states(self) -> None:
        if self.variant is None:
            return
        vals = self.values()
        pal = self.palette()
        dim = pal.color(QPalette.PlaceholderText).name()
        accent = pal.color(QPalette.Highlight).name()
        editable_now: dict[str, bool] = {}
        for _, row, _parts in self.rows:
            active = self.variant.group_active(row.group, vals)
            for k in row.keys:
                if k not in self.widgets:
                    continue
                editable = editable_now[k] = active and self._editable(k, vals) and not self.readonly
                locked = self._locked_by_references(k)  # set from the list of references
                w = self.widgets[k]
                if k == references.KEY and isinstance(w, NodeWidget):  # its Several… button stays usable
                    w.setEnabled(editable)
                    w.combo.setEnabled(not locked)
                    w.browse.setEnabled(not locked)
                else:
                    w.setEnabled(editable and not locked)
                changed = vals[k] != self.options[k].default
                self.markers[k].setText(f"<span style='color:{accent}'>●</span>" if changed else "")
                self.markers[k].setToolTip((f"changed from the default ({self.options[k].default or 'empty'})"
                                            if changed else "") + (f"\n{locked}" if locked else ""))
                lab = self.labels[k]
                f = lab.font()
                f.setBold(changed)
                lab.setFont(f)
                lab.setStyleSheet("" if active else f"color:{dim}")
        if self.advanced is not None:
            self.advanced.set_editable(editable_now.get(EXTRA_ARGS, False))
        if self.refs_button is not None:
            self.refs_button.setEnabled(editable_now.get(references.KEY, False))
        self._update_refs_line()
        if self.selector is not None:
            self.selector.setEnabled(not self.readonly and interactive_kind(self.variant.label, vals) is not None)
        if self.submit_preview_link is not None:
            self.submit_preview_link.setVisible(vals.get("do_queue") == "Yes")
        self._update_box_warnings(vals)
        self._update_compute_hints(vals)
        self._update_inputs(vals)

    # ------------------------------------------------------------------ the jobs it takes inputs from
    def input_jobs(self, vals: dict[str, str] | None = None) -> dict[str, list[str]]:
        """The jobs whose outputs the form takes as inputs: {job: [labels of those fields]}, in the form's order.
        Only fields that count (their on/off group is on) and that name a job of the pipeline: one of its
        output nodes, or a file in its directory (by name, alias or a path in the project). The job being
        continued or overwritten is left out (its own files)."""
        p = self.pipeline
        if self.variant is None or p is None:
            return {}
        vals = self.values() if vals is None else vals
        dirs = {name: name for name in p.processes}
        dirs.update({pr.alias.rstrip("/") + "/": name for name, pr in p.processes.items() if pr.has_alias})
        project = self._project_prefix or os.path.abspath(self.project_dir).rstrip("/") + "/"
        out: dict[str, list[str]] = {}
        for _, row, _parts in self.rows:
            if not self.variant.group_active(row.group, vals):
                continue
            for k in row.keys:
                if k not in self.widgets or not is_input(self.options[k]):
                    continue
                label = self.options[k].label.strip().rstrip(":").strip() or k
                given = self.references if k == references.KEY and self.references else [vals[k]]
                for value in given:  # several reference maps: the job of each
                    job = _input_job(value, p, dirs, project)
                    if job is None or job == self.job:
                        continue
                    if label not in out.setdefault(job, []):
                        out[job].append(label)
        return out

    # ------------------------------------------------------------------ jobs dropped on input fields
    def drop_choices(self, key: str, job: str) -> list[tuple[str, str]]:
        """What a field takes from ``job`` dropped on it: [(value, what it is)], in the pipeline's order. An input
        node: the job's output nodes of the field's type; a file: its output files the field's pattern takes; a
        folder: the job's directory. None from the job being continued or overwritten (its own files)."""
        opt, p = self.options.get(key), self.pipeline
        if opt is None or p is None or job not in p.processes or job == self.job or not is_input(opt):
            return []
        if opt.kind == "folder":
            return [(job, "the job's directory")]
        outputs = [n for n in p.nodes.values() if n.producer == job]
        if opt.kind == "inputnode":
            fits = [n for n in outputs if node_matches(n.type_label, n.type_depth, opt.node_type, opt.node_type_depth)
                    and _name_matches(n.name, opt.pattern)]
        else:
            globs = pattern_globs(opt.pattern) if opt.pattern else []
            fits = [n for n in outputs
                    if not globs or any(fnmatch.fnmatch(os.path.basename(n.name), g) for g in globs)]
        return [(n.name, n.type_label) for n in fits]

    def show_drag(self, job: str | None) -> None:
        """A job is being dragged from the list or the tree (None: dropped or given up): tint the fields it fits."""
        self.dragging = job
        for key, w in self.widgets.items():
            if isinstance(w, DropTarget):
                fits = job is not None and w.takes_drops() and bool(self.drop_choices(key, job))
                w.set_drop_mark(DropTarget.TINT if fits else 0.0)

    def drop_job(self, key: str, job: str, global_pos: QPoint | None = None) -> bool:
        """``job`` dropped on the field ``key``: the output that fits, or the one chosen from a menu when several
        do. Whether the field was filled."""
        choices = self.drop_choices(key, job)
        w = self.widgets.get(key)
        if not choices or not isinstance(w, DropTarget) or not w.takes_drops():
            return False
        value = choices[0][0] if len(choices) == 1 else self.choose_output(key, choices, global_pos)
        if value is None:
            return False
        w.set_value(value)
        w.focus_target().setFocus()
        label = self.options[key].label.strip().rstrip(":").strip() or key
        self.status.setText(f"{label} ← {value}")
        return True

    def choose_output(self, key: str, choices: list[tuple[str, str]], global_pos: QPoint | None) -> str | None:
        """The output a field takes, of several that fit it (drop_job): chosen from a menu where it was dropped."""
        menu = QMenu(self)
        label = self.options[key].label.strip().rstrip(":").strip() or key
        menu.addSection(f"{label} ←")
        for value, kind in choices:
            a = menu.addAction(f"{os.path.basename(value.rstrip('/'))}    ({kind})")
            a.setData(value)
            a.setToolTip(value)
        menu.setToolTipsVisible(True)
        chosen = menu.exec(global_pos if global_pos is not None else self.mapToGlobal(self.rect().center()))
        return chosen.data() if chosen is not None else None

    def _update_inputs(self, vals: dict[str, str] | None = None) -> None:
        inputs = self.input_jobs(vals)
        if inputs != self._inputs:
            self._inputs = inputs
            self.inputs_changed.emit(inputs)

    # ------------------------------------------------------------------ compute suggestion
    def preview_submission(self, dialog_hook=None):
        """Show the submission script RELION would write for the job now in the editor (ui/submit_preview.py).
        ``dialog_hook(dlg)`` (tests) instead of showing it; returns the dialog."""
        from cryo_savanna.project.gpu_queue import job_gpu_ids
        from cryo_savanna.project.submit_script import preview
        from cryo_savanna.ui.submit_preview import SubmitPreviewDialog
        if self.variant is None:
            return None
        vals, job, project = self.values(), self.job_dir(), self.project_dir
        gpus = job_gpu_ids(self.jobstar(job), queued=True)
        extras = max((ex.index for ex in self.env.qsub_extras()), default=0)
        template = (vals.get("qsubscript") or "").strip()
        dlg = SubmitPreviewDialog(job, lambda: preview(template, vals, job, extras, project, gpus), self)
        if dialog_hook is not None:
            dialog_hook(dlg)
        else:
            dlg.show()
        return dlg

    def _job_specs(self, vals: dict[str, str]) -> Specs | str | None:
        """What the job runs on: this machine, or a node of the queue (SLURM) it is submitted to; a text
        when that cannot be told; None while it is being looked up."""
        ready = self._specs_ready.emit
        if vals.get("do_queue") == "Yes":
            template = (vals.get("qsubscript") or "").strip()
            if not template:
                return "no submission script is given"
            path = Path(template) if os.path.isabs(template) else self.project_dir / template
            return self.specs_cache.for_queue(str(path), vals, ready)
        return self.specs_cache.local(ready)

    def _job_particles(self, vals: dict[str, str]) -> advice_rules.Particles | None:
        """Box size and number of the input particles of a refinement (None: none given, or not read yet)."""
        if self.variant is None or advice_rules.base_key(self.variant.key) not in advice_rules.REFINE:
            return None
        star = advice_rules.input_star(self.variant.key, vals)
        if not star:
            return None
        project = self.project_dir
        found = self.specs_cache.get(("particles", str(project.resolve()), star), PARTICLES_TTL_S,
                                     lambda: advice_rules.read_particles(project, star) or "",
                                     self._specs_ready.emit)
        return found if isinstance(found, advice_rules.Particles) else None

    def _update_compute_hints(self, vals: dict[str, str] | None = None) -> None:
        """Under the compute options: the suggested values for what the job runs on, with Apply, and what is
        wrong with the values in the form."""
        if self.variant is None or not self.compute_hints:
            return
        vals = vals if vals is not None else self.values()
        specs = self._job_specs(vals)
        self.advice = None
        if specs is None:
            text = "<span style='color:gray'>Looking at what the job will run on…</span>"
        elif isinstance(specs, str):
            text = f"<span style='color:gray'>No suggestion for MPI and threads: {html.escape(specs)}.</span>"
        else:
            try:
                limit: int | None = self.env.error_local_mpi
            except RelionEnvError:
                limit = None
            self.advice = advice_rules.advise(self.variant.key, self.options, vals, specs,
                                              self._job_particles(vals), limit)
            text = self._hint_html(self.advice, vals) if self.advice is not None else ""
        for hint, row_label in self.compute_hints:
            hint.setText(text)
            hint.setToolTip(self._hint_tooltip())
            hint.setVisible(bool(text) and not row_label.isHidden())

    def _hint_html(self, a: advice_rules.Advice, vals: dict[str, str]) -> str:
        dim = self.palette().color(QPalette.PlaceholderText).name()
        basis = html.escape(a.basis)
        settable = [k for k in a.values if k in self.widgets and self.widgets[k].isEnabled()]
        if not a.values:
            out = ""
        elif not a.differs(vals):
            out = f"<span style='color:{dim}'>✓ As suggested for {basis}.</span>"
        else:
            apply = " <a href='apply'>Apply</a>" if settable and not self.readonly else ""
            out = (f"Suggested: <b>{html.escape(a.short())}</b>{apply} "
                   f"<span style='color:{dim}'>— for {basis}</span>")
        if a.warnings:
            out += ("<br>" if out else "") + "<br>".join(
                f"<span style='color:#d9861c'>⚠ {html.escape(w)}</span>" for w in a.warnings)
        return out

    def _hint_tooltip(self) -> str:
        a = self.advice
        if a is None or not a.why:
            return ""
        return "Why:\n" + "\n".join("• " + w for w in a.why) + "\n\nRules of thumb, not measurements: check the " \
            "first iterations (GPU memory in nvidia-smi, the time per iteration)."

    def _on_hint_link(self, href: str) -> None:
        if href == "apply":
            self.apply_advice()

    def apply_advice(self) -> bool:
        """Put the suggested values into the form (those that can be changed). False: nothing to apply."""
        a = self.advice
        if a is None or self.readonly:
            return False
        changed = []
        for k, v in a.values.items():
            w = self.widgets.get(k)
            if w is not None and w.isEnabled() and w.value() != v:
                w.set_value(v)
                changed.append(f"{self.options[k].label.strip().rstrip(':')} {v}")
        if changed:
            self.status.setText("Set " + ", ".join(changed) + ".")
        self._update_states()
        return bool(changed)

    def compute_hint(self) -> str:
        """The text of the compute suggestion as shown ("": none; tests)."""
        return next((h.text() for h, _ in self.compute_hints if not h.isHidden()), "")

    def _update_box_warnings(self, vals: dict[str, str] | None = None) -> None:
        """Under each box size in use (its group active, its row not hidden by the search) that is not a good
        one: the closest good ones (jobdefs/box_sizes.py, after EMAN2)."""
        if self.variant is None or not self.box_warnings:
            return
        vals = vals if vals is not None else self.values()
        for row, keys, warn, row_label in self.box_warnings:
            texts = [] if row_label.isHidden() or not self.variant.group_active(row.group, vals) else \
                [t for t in (box_sizes.warning(box_sizes.as_size(vals[k])) for k in keys) if t]
            if texts:
                warn.setText(f"<span style='color:#d9861c'>⚠ {html.escape(' '.join(texts))}</span> "
                             f"<a href='{box_sizes.SOURCE}'>{box_sizes.SOURCE_NAME}</a>")
            warn.setVisible(bool(texts))

    def box_problems(self) -> list[str]:
        """The box sizes in use that are not good ones and can still be changed ("‹option›: why"): asked about at
        Run / Schedule. Also those of rows the search hides."""
        if self.variant is None:
            return []
        vals, out = self.values(), []
        for row, keys, _, _ in self.box_warnings:
            if not self.variant.group_active(row.group, vals):
                continue
            for k in keys:
                text = box_sizes.warning(box_sizes.as_size(vals[k]))
                if text and self.widgets[k].isEnabled():
                    out.append(f"{self.options[k].label.strip().rstrip(':')}: {text}")
        return out

    def box_warning(self, key: str) -> str:
        """The box-size warning shown under this option ("": none; tests)."""
        return next((w.text() for _, keys, w, _ in self.box_warnings if key in keys and not w.isHidden()), "")

    # ------------------------------------------------------------------ search and help
    def _apply_search(self) -> None:
        text = self.search.text().strip().lower()
        only_changed = self.only_changed.isChecked()
        vals = self.values() if only_changed else {}
        counts = [0] * self.tabs.count()
        flags_shown = 0  # the flag rows of the Advanced parameters tab that match
        if self.advanced is not None:
            flags_shown = self.advanced.apply_filter(text, only_changed)
            counts[self.advanced_tab] += flags_shown
        for ti, row, parts in self.rows:
            keys = [k for k in row.keys if k in self.options]
            hay = " ".join([row.label] + [f"{k} {self.options[k].label} {self.options[k].help}" for k in keys]).lower()
            flags_match = keys == [EXTRA_ARGS] and flags_shown > 0 and bool(text)  # the box the flags go in
            show = (not text or text in hay or flags_match) and \
                (not only_changed or any(vals[k] != self.options[k].default for k in keys))
            for w in parts:
                w.setVisible(show)
            counts[ti] += show
        filtering = bool(text) or only_changed
        for ti in range(self.tabs.count()):
            base = self.tabs.tabText(ti).split("  (")[0]
            self.tabs.setTabText(ti, f"{base}  ({counts[ti]})" if filtering else base)
            self.tabs.setTabEnabled(ti, counts[ti] > 0 or not filtering)
        self._update_box_warnings()  # a row hidden by the search hides its warning too
        self._update_compute_hints()
        self._update_refs_line()
        if filtering and counts and counts[self.tabs.currentIndex()] == 0:
            first = next((i for i, c in enumerate(counts) if c), None)
            if first is not None:
                self.tabs.setCurrentIndex(first)

    def show_help(self, key: str) -> None:
        o = self.options.get(key)
        if o is None:
            return
        extra = []
        if o.kind == "slider" and o.min is not None:
            extra.append(f"range {o.min:g} – {o.max:g}" + (f", step {o.step:g}" if o.step else ""))
        if o.kind == "inputnode" and o.node_type:
            extra.append(f"input node type {o.node_type}")
        env = ", ".join(var for _, var in o.env)
        if env:
            extra.append(f"default from {env}" + (" or Preferences" if "RELION_SCRATCH_DIR" in env else ""))
        if key == SCRATCH_KEY and self.own_scratch:
            extra.append("a local job gets a savanna_NNN subdirectory of it when another job uses it as it starts")
        if self.variant is not None and not self.is_cli:
            flags = option_flags(self.variant.label).get(key)
            if flags:
                extra.append("command line: " + " ".join(flags))
        name = "" if o.label.strip() == key else html.escape(key) + " · "
        box = ""
        if self.variant is not None and key in box_sizes.box_options(self.variant.key):
            box = ("<p>Some box sizes make the FFTs, and so the job and those that use its particles, much faster "
                   "than others (128 px almost twice as fast as 122 px): cryo-savanna warns when the size is not "
                   "on " f"<a href='{box_sizes.SOURCE}'>{box_sizes.SOURCE_NAME}</a> (EMAN wiki, “Particle Box "
                   "Size”), gives the closest good ones, and asks before the job is run or scheduled.</p>")
        if key == references.KEY and self.refs_button is not None:
            box += ("<p>cryo-savanna: <b>Several…</b> chooses more than one reference map. Each starts one class, "
                    "in the order of the list, and Number of classes is set to how many there are. cryo-savanna "
                    f"writes them to <tt>{references.FILE}</tt> in the job's directory when the job is added, and "
                    "this field names that file (relion_refine reads a STAR file of references as one class per "
                    "map; no other option is needed).</p>")
        if self.compute_hints and key in HINT_KEYS + (advice_rules.DEDICATED,):
            box += ("<p>cryo-savanna suggests MPI processes, threads, pooled particles and GPUs for what the job "
                    "runs on: this machine (its CPUs, RAM and the GPUs nvidia-smi lists), or, when the job is "
                    "submitted to the queue, a node of the SLURM partition its submission script asks for (sinfo). "
                    "For refinements it reads the box size of the input particles to see how many processes fit "
                    "in GPU memory and RAM. Apply puts the values in; point at the suggestion for why.</p>")
        self.help.setHtml(
            f"<b>{html.escape(o.label.strip())}</b> <span style='color:gray'>{name}default "
            f"{html.escape(o.default or '—')}{' · ' + html.escape(' · '.join(extra)) if extra else ''}</span>"
            f"<p style='white-space:pre-wrap'>{html.escape(o.help.strip())}</p>{box}")

    def show_flag_help(self, flag: Flag) -> None:
        bits = [f"flag of {self.flags_program}", flag.section]
        if flag.is_switch:
            bits.append("on/off switch")
        else:
            bits.append(f"default {flag.default}" if flag.default is not None else "no default")
        self.help.setHtml(f"<b>{html.escape(flag.name)}</b> <span style='color:gray'>"
                          f"{html.escape(' · '.join(b for b in bits if b))}</span>"
                          f"<p style='white-space:pre-wrap'>{html.escape(flag.help)}</p>"
                          "<p style='color:gray'>Changed from its default, it is added to the additional arguments "
                          "at the top of this tab.</p>")

    # ------------------------------------------------------------------ submit
    def relative(self, path: str) -> str:
        """A chosen file relative to the project, as RELION's GUI gives it. Symlinks inside the project
        (a Movies/ link to the raw data) are kept: only the project's own path is resolved."""
        p = Path(os.path.abspath(path))
        for project in (self.project_dir, self.project_dir.resolve()):
            try:
                return str(p.relative_to(Path(os.path.abspath(project))))
            except ValueError:
                pass
        try:
            return str(p.resolve().relative_to(self.project_dir.resolve()))
        except ValueError:
            return str(p)

    def open_variations(self, dialog_hook=None) -> bool:
        """Variations…: the options to vary and their values, then one new job per combination (submit_many).
        ``dialog_hook``: called with the dialog instead of showing it (tests); its answer is the dialog's."""
        from cryo_savanna.ui.presets_dialog import tab_of
        from cryo_savanna.ui.variations_dialog import VariationsDialog
        v = self.variant
        if v is None or self.mode != MODE_NEW:
            return False
        vals = self.values()
        if interactive_kind(v.label, vals) is not None:
            self.status.setText("A selection job is made in its selection window, one at a time: no variations.")
            return False
        base = self.alias.text().strip() or getattr(v, "program", "") or v.dirname
        dlg = VariationsDialog(self, self._type_name(v), self.options, vals, base, self.pipeline, v.dirname, tab_of(v))
        accepted = dialog_hook(dlg) if dialog_hook is not None else dlg.exec() == QDialog.Accepted
        if not accepted or not dlg.jobs():
            return False
        counter = self.pipeline.job_counter if self.pipeline is not None else 1
        jobs = []
        for i, (combo, alias) in enumerate(dlg.jobs()):
            values = {**vals, **combo}
            # a CLI tool's outputs go to its directory: the one it will get if nothing else is added meanwhile
            # (job_actions writes its job.star again for the one it did get)
            js = self.jobstar(job_dir=f"{v.dirname}/job{counter + i:03d}/", values=values)
            jobs.append((js, alias, values))
        self.submit_many.emit(jobs, dlg.schedule_only)
        return True

    def _submit(self, schedule_only: bool) -> None:
        if self.variant is None:
            return
        problems = self.box_problems()
        if problems:
            verb = "Schedule" if schedule_only else self.run_btn.text().removesuffix(" now")
            if QMessageBox.question(self, "Box size", "\n\n".join(problems) + f"\n\n{verb} the job anyway?") \
                    != QMessageBox.Yes:
                return
        self.submit.emit(self.jobstar(), self.alias.text().strip() if self.mode != MODE_CONTINUE else "", schedule_only)
