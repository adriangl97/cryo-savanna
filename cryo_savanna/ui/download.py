# Copyright (C) 2026 Adrián González-López
# SPDX-License-Identifier: GPL-2.0-or-later
"""Copy download command: a command that fetches files of the project to the machine you sit at, put on the
clipboard (the one thing an X11 connection carries back), to paste into a terminal there.

The command comes from a template (Preferences → Download command) with placeholders:

- ``{path}``: the absolute path of a file or folder. With several, the word holding ``{path}`` is repeated, once
  per path, so ``rsync -avP {user}@{host}:{path} .`` gives ``rsync -avP me@cl:/a me@cl:/b .``.
- ``{user}``: the login name cryo-savanna runs as.
- ``{host}``: the name of the machine cryo-savanna runs on. Behind a jump host, or under another name in your
  ~/.ssh/config, write that name in the template instead.

Anything else in the template, braces included, is kept as written. A path is quoted for the shell the command is
pasted into, as the template has it there: bare, inside '...' or inside "...".

Unsafe paths. In ``host:{path}`` the path is read by a shell a second time, on the other machine, by rsync older
than 3.2.4 (macOS's own, openrsync, too) and by scp in its legacy mode: a space splits it there, and ``$(...)``,
backticks or ``;`` in a file name would run as a command on the cluster. Newer rsync and scp (SFTP) take the path
as it is, so no one quoting is right for both. Paths of only SAFE characters are the same for every shell; for any
other, copy_command asks first (unsafe_paths, warning).
"""

from __future__ import annotations

import getpass
import os
import re
import shlex
import socket
from collections.abc import Iterable

DEFAULT_TEMPLATE = "rsync -avP {user}@{host}:{path} ."
_WORD = re.compile(r"\S*\{path\}\S*")
SAFE = re.compile(r"[A-Za-z0-9_./+,=@%:-]*\Z")  # needs no quoting in any shell (sh, bash, zsh, csh)
_COMMAND_CHARS = re.compile(r"[$`;|&<>()\n]")  # what a shell would run something on

_template = ""  # the preference (preferences.apply_environment); empty: DEFAULT_TEMPLATE


def set_template(template: str) -> None:
    global _template
    _template = template.strip()


def template() -> str:
    return _template or DEFAULT_TEMPLATE


def detected_user() -> str:
    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return os.environ.get("USER", "")


def detected_host() -> str:
    return socket.gethostname()


def _quoted(path: str, inside: str) -> str:
    """A path as a shell reads it at a place of the template: bare (``inside`` ""), or inside '...' or "..."."""
    if inside == "'":
        return path.replace("'", "'\"'\"'")  # close, a quoted ', open again
    if inside == '"':
        return re.sub(r'([\\"$`])', r"\\\1", path)
    return shlex.quote(path)


def _fill(word: str, path: str) -> str:
    """A word of the template with each {path} in it replaced by ``path``, quoted for where it stands."""
    out, inside, i = [], "", 0
    while i < len(word):
        if word.startswith("{path}", i):
            out.append(_quoted(path, inside))
            i += len("{path}")
            continue
        c = word[i]
        if c == "\\" and inside != "'" and i + 1 < len(word):
            out.append(word[i:i + 2])
            i += 2
            continue
        if c in "'\"" and inside in ("", c):
            inside = "" if inside else c
        out.append(c)
        i += 1
    return "".join(out)


def command(paths: Iterable[str | os.PathLike], tmpl: str | None = None) -> str:
    """The download command for these files or folders (absolute, symbolic links followed, so a link's file
    comes and not the link)."""
    real = [os.path.realpath(p) for p in paths]
    t = tmpl.strip() if tmpl is not None and tmpl.strip() else template()
    t = t.replace("{user}", detected_user()).replace("{host}", detected_host())
    if "{path}" not in t:
        t += " {path}"
    return _WORD.sub(lambda m: " ".join(_fill(m.group(0), p) for p in real), t)


def unsafe_paths(paths: Iterable[str | os.PathLike]) -> list[str]:
    """The paths (absolute, links followed) with characters a shell treats specially: the other machine's shell may
    read them again (see the module's docstring)."""
    return [r for r in (os.path.realpath(p) for p in paths) if not SAFE.match(r)]


def warning(unsafe: list[str]) -> str:
    """What to tell before copying a command with these paths."""
    shown = "\n".join(unsafe[:5]) + ("\n..." if len(unsafe) > 5 else "")
    text = (f"{len(unsafe)} path(s) have characters that a shell treats specially (a space, a quote, ...):\n\n"
            f"{shown}\n\nThey are quoted for the terminal you paste into. But rsync older than 3.2.4 (also "
            "macOS's own rsync) and scp in legacy mode give \"host:path\" to the shell of the machine the files are "
            "on, which splits or expands such a path again: the copy fails, or fetches something else.")
    if any(_COMMAND_CHARS.search(u) for u in unsafe):
        text += ("\n\nSome have $, `, ;, |, &, <, >, ( or ) in them: there, the shell would run part of the name as a "
                 "command, as you. Rename the files, or use rsync 3.2.4 or later, or scp (SFTP, OpenSSH 9 or later).")
    else:
        text += "\n\nUse rsync 3.2.4 or later (or -s with rsync 3.x), or scp (SFTP, OpenSSH 9 or later)."
    return text


def confirm(parent, text: str) -> bool:
    """Ask whether to copy a command with unsafe paths all the same."""
    from qtpy.QtWidgets import QMessageBox
    box = QMessageBox(QMessageBox.Warning, "Copy download command", text, QMessageBox.Cancel, parent)
    copy = box.addButton("Copy anyway", QMessageBox.AcceptRole)
    box.setDefaultButton(QMessageBox.Cancel)
    box.exec()
    return box.clickedButton() is copy


def copy_command(paths: Iterable[str | os.PathLike], parent=None) -> str | None:
    """Put the download command on the clipboard (and the X11 selection, for a middle click); returns it. Paths a
    shell treats specially are copied only once the user has read why they may not work (None: not copied)."""
    from qtpy.QtGui import QClipboard
    from qtpy.QtWidgets import QApplication
    paths = list(paths)
    unsafe = unsafe_paths(paths)
    if unsafe and not confirm(parent, warning(unsafe)):
        return None
    text = command(paths)
    clip = QApplication.clipboard()
    clip.setText(text)
    if clip.supportsSelection():
        clip.setText(text, QClipboard.Selection)
    return text
