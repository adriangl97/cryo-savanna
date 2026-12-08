# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""The Selection view of a tilt-series / tomogram selection job (jobdefs/tomoselect_jobs.py).

The job's input set is shown as the tomogram viewer shows tomograms (XY slab, XZ and YZ side views), or, for
tilt series without tomograms, as the tilt-series viewer shows them (their tilts, images and values), with a
Keep column first: discarded tilt series are red (✗). Enter, Space or a double click keeps or discards the one
chosen and goes on to the next; Keep all, Discard all and Invert change all of them. "Save selection" writes
the job's selection.star and its output set again (tomoselect_runner.save_selection), once the job has run.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from qtpy.QtCore import QEvent, Qt
from qtpy.QtGui import QBrush, QKeySequence
from qtpy.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QShortcut,
    QVBoxLayout,
    QWidget,
)

from cryo_savanna import runner_common as C
from cryo_savanna import tomoselect_runner as S
from cryo_savanna.results.tomo import has_tomograms
from cryo_savanna.stamps import stamp as _stamp
from cryo_savanna.ui import style
from cryo_savanna.viewers.tasks import TaskError, Tasks
from cryo_savanna.viewers.tomo_viewer import TiltSeriesViewer, TomogramViewer

KEEP = "_keep"
HELP = ("Enter, Space or a double click keeps or discards the tilt series chosen (and goes on to the next); the "
        "discarded ones are red. Save writes the job's output again without them.")


class _Tomograms(TomogramViewer):
    """The tomogram viewer, telling the selection view when its set was read."""

    after_loaded: Callable[[], None] | None = None

    def _on_loaded(self, result) -> None:
        super()._on_loaded(result)
        if self.after_loaded is not None and not isinstance(result, TaskError):
            self.after_loaded()


class _TiltSeries(TiltSeriesViewer):
    """The tilt-series viewer, telling the selection view when its set was read."""

    after_loaded: Callable[[], None] | None = None

    def _on_loaded(self, result) -> None:
        super()._on_loaded(result)
        if self.after_loaded is not None and not isinstance(result, TaskError):
            self.after_loaded()


class TomoSelectionView(QWidget):
    def __init__(self, project_dir: Path, job: str, cache=None, parent=None):
        super().__init__(parent)
        self.project_dir, self.job, self.cache = Path(project_dir), job, cache
        self.job_dir = self.project_dir / job
        self.tasks = Tasks(self)
        self.source: str | None = None  # the input set, as selection.star names it
        self.kept: dict[str, bool] = {}  # the choice shown
        self.saved: dict[str, bool] = {}  # as selection.star has it
        self.dirty = False
        self.saving = False
        self._stamp: object = None
        self.viewer: _Tomograms | _TiltSeries | None = None

        self.toggle_btn = QPushButton("Keep / discard (Enter)")
        self.toggle_btn.setToolTip("Keep or discard the tilt series chosen in the table, and go on to the next")
        self.toggle_btn.clicked.connect(self.toggle_current)
        self.all_btn = QPushButton("Keep all")
        self.all_btn.clicked.connect(lambda: self.set_all(True))
        self.none_btn = QPushButton("Discard all")
        self.none_btn.clicked.connect(lambda: self.set_all(False))
        self.invert_btn = QPushButton("Invert")
        self.invert_btn.clicked.connect(self.invert)
        self.save_btn = QPushButton("Save selection")
        self.save_btn.setToolTip("Write the job's selection.star and its output set again (Ctrl+S)")
        self.save_btn.clicked.connect(lambda: self.save())
        self.save_btn.setEnabled(False)
        for key, fn in (("Return", self._key_toggle), ("Enter", self._key_toggle), ("Space", self._key_toggle),
                        (QKeySequence.Save, lambda: self.save())):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)  # only while this view has the keyboard
            sc.activated.connect(fn)
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        for w in (self.toggle_btn, self.all_btn, self.none_btn, self.invert_btn):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(self.save_btn)
        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        self.help = QLabel(HELP)
        self.help.setWordWrap(True)
        self.info = QLabel("Reading…")
        self.info.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(bar)
        lay.addLayout(self.body, 1)
        lay.addWidget(self.help)
        lay.addWidget(self.info)
        self._enable()
        self.load()

    # ------------------------------------------------------------------ loading
    def refresh(self) -> None:
        if not self.dirty and not self.saving and _stamp(self.job_dir / S.SELECTION) != self._stamp:
            self.load()
        elif self.viewer is not None:
            self.viewer.refresh()

    def load(self) -> None:
        self._stamp = _stamp(self.job_dir / S.SELECTION)
        if self._stamp is None:
            self.info.setText(f"The selection can be made once the job has run ({S.SELECTION} in the job).")
            return
        job, project = self.job, str(self.project_dir)
        self.tasks.run(lambda: S.read_selection(job, project), self._on_loaded, channel="load")

    def _on_loaded(self, result) -> None:
        if isinstance(result, TaskError):
            self.info.setText(f"⚠ {result}")
            return
        star, saved = result
        self.saved, self.kept, self.dirty = dict(saved), dict(saved), False
        if not star or not (self.project_dir / star).is_file():
            self.info.setText(f"⚠ The input of the selection is not there: {star}")
            return
        if self.viewer is not None and star != self.source:  # the job ran again on another set
            self.viewer.setParent(None)
            self.viewer.deleteLater()
            self.viewer = None
        self.source = star
        if self.viewer is None:
            if has_tomograms(self.project_dir / star):
                self.viewer = _Tomograms(self.project_dir, star, cache=self.cache)
            else:
                self.viewer = _TiltSeries(self.project_dir, star, cache=self.cache)
            self.viewer.after_loaded = self._decorate
            self._table().doubleClicked.connect(lambda _: self.toggle_current())
            self.body.addWidget(self.viewer, 1)
        elif self.viewer.set is not None:
            self._decorate()
        self._changed()

    # ------------------------------------------------------------------ the viewer's table
    def _model(self):
        v = self.viewer
        return v.model if isinstance(v, TomogramViewer) else v.series_model if v is not None else None

    def _proxy(self):
        v = self.viewer
        return v.proxy if isinstance(v, TomogramViewer) else v.series_proxy if v is not None else None

    def _table(self):
        v = self.viewer
        return v.table if isinstance(v, TomogramViewer) else v.series_view if v is not None else None

    def names(self) -> list[str]:
        v = self.viewer
        return list(v.set.names) if v is not None and v.set is not None else []

    def _decorate(self) -> None:
        """The Keep column and the red rows, on the set as the viewer read it."""
        model = self._model()
        names = self.names()
        if model is None or model.table is None:
            return
        for n in names:  # new in the input since the job ran: kept, as the runner keeps them
            self.kept.setdefault(n, True)
        model.set_extra(KEEP, "Keep", ["✓" if self.kept[n] else "✗" for n in names], position=0)
        self._paint_rows()
        self._changed()

    def changeEvent(self, ev) -> None:
        super().changeEvent(ev)
        if ev.type() == QEvent.PaletteChange and hasattr(self, "viewer"):  # Preferences → Theme
            self._paint_rows()

    def _paint_rows(self) -> None:
        model = self._model()
        if model is None or model.table is None:
            return
        red = QBrush(style.excluded_row_color(self.palette()))
        model.row_brushes = {i: red for i, n in enumerate(self.names()) if not self.kept.get(n, True)}
        model.dataChanged.emit(model.index(0, 0), model.index(model.rowCount() - 1, model.columnCount() - 1))

    def _show(self) -> None:
        model = self._model()
        if model is None or model.table is None:
            return
        model.set_extra(KEEP, "Keep", ["✓" if self.kept.get(n, True) else "✗" for n in self.names()])
        self._paint_rows()
        self._changed()

    # ------------------------------------------------------------------ choosing
    def current(self) -> str | None:
        table, proxy, names = self._table(), self._proxy(), self.names()
        if table is None or proxy is None:
            return None
        idx = table.currentIndex()
        if not idx.isValid():
            return None
        row = proxy.mapToSource(idx).row()
        return names[row] if 0 <= row < len(names) else None

    def _key_toggle(self) -> None:
        """Enter or Space: not while a field of the viewer is being typed in (its contrast, its slab)."""
        if not isinstance(QApplication.focusWidget(), (QAbstractSpinBox, QLineEdit, QComboBox)):
            self.toggle_current()

    def toggle_current(self) -> None:
        name = self.current()
        table, proxy = self._table(), self._proxy()
        if name is None or table is None or proxy is None:
            return
        here = table.currentIndex()
        self.kept[name] = not self.kept.get(name, True)
        self._show()
        nxt = proxy.index(here.row() + 1, 0)  # on to the next one, as the tilt-image excluder does
        if nxt.isValid():
            table.setCurrentIndex(nxt)

    def set_all(self, keep: bool) -> None:
        for n in self.names():
            self.kept[n] = keep
        self._show()

    def invert(self) -> None:
        for n in self.names():
            self.kept[n] = not self.kept.get(n, True)
        self._show()

    def counts(self) -> tuple[int, int]:
        names = self.names()
        return sum(1 for n in names if self.kept.get(n, True)), len(names)

    def _changed(self) -> None:
        names = self.names()
        self.dirty = any(self.kept.get(n, True) != self.saved.get(n, True) for n in names) or \
            any(n not in self.saved for n in names)
        self._enable()
        if not names:
            return
        kept, total = self.counts()
        edited = sum(1 for n in names if self.kept.get(n, True) != self.saved.get(n, True))
        state = f"   ·   {edited} changed, not saved" if edited else \
            "   ·   not saved yet (new in the input)" if self.dirty else ""
        out = self.job + S.output_name(self.source or "")
        self.info.setText(f"{kept} of {total} tilt series kept{state}   ·   {self.source} → {out}")

    def _enable(self) -> None:
        has = bool(self.names())
        for b in (self.toggle_btn, self.all_btn, self.none_btn, self.invert_btn):
            b.setEnabled(has and not self.saving)
        self.save_btn.setEnabled(has and self.dirty and not self.saving and self._writable())

    # ------------------------------------------------------------------ saving
    def _writable(self) -> bool:
        d = self.job_dir
        finished = any((d / f).exists() for f in (C.SUCCESS, C.FAILURE, C.ABORTED))
        return finished and (d / S.SELECTION).is_file()

    def users(self) -> list[str]:
        """Jobs that read this job's output (they ran on the selection as it was)."""
        from cryo_savanna.project.pipeline import Pipeline
        try:
            p = Pipeline.read(self.project_dir)
            return [c for c in p.children(self.job) if c != self.job]
        except (OSError, ValueError, KeyError):
            return []

    def save(self, ask: bool = True) -> bool:
        if not self.dirty or self.saving or not self.names():
            return False
        if not self._writable():
            QMessageBox.warning(self, "Save selection", "The selection can be saved once the job has finished "
                                "running.")
            return False
        if self.counts()[0] == 0:
            QMessageBox.warning(self, "Save selection", "Every tilt series is discarded: keep at least one.")
            return False
        users = self.users()
        if ask and users:
            text = ("These jobs already used this job's output, which will change:\n  " + "\n  ".join(
                u.rstrip("/") for u in users) + "\n\nSave the new selection anyway? (Run them again to have it "
                "used: they are then out of date.)")
            if QMessageBox.question(self, "Save selection", text) != QMessageBox.Yes:
                return False
        kept = {n: self.kept.get(n, True) for n in self.names()}
        job, project = self.job, str(self.project_dir)
        self.saving = True
        self._enable()
        self.info.setText("Writing the selection…")
        # the project is named: this process's working directory is wherever cryo-savanna was started
        self.tasks.run(lambda: (S.save_selection(job, kept, project), kept), self._on_saved, channel="save")
        return True

    def _on_saved(self, result) -> None:
        self.saving = False
        if isinstance(result, TaskError):
            QMessageBox.warning(self, "Save selection", f"Could not write the selection: {result}")
            self._changed()
            return
        (n, total), kept = result
        self.saved = dict(kept)
        self._stamp = _stamp(self.job_dir / S.SELECTION)
        self._changed()
        self.info.setText(f"Saved: {n} of {total} tilt series kept   ·   {self.job}{S.output_name(self.source or '')}")
