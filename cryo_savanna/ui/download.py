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

Anything else in the template, braces included, is kept as written.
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


def command(paths: Iterable[str | os.PathLike], tmpl: str | None = None) -> str:
    """The download command for these files or folders (absolute, symbolic links followed, so a link's file
    comes and not the link)."""
    quoted = [shlex.quote(os.path.realpath(p)) for p in paths]
    t = tmpl.strip() if tmpl is not None and tmpl.strip() else template()
    t = t.replace("{user}", detected_user()).replace("{host}", detected_host())
    if "{path}" not in t:
        t += " {path}"
    return _WORD.sub(lambda m: " ".join(m.group(0).replace("{path}", q) for q in quoted), t)


def copy_command(paths: Iterable[str | os.PathLike]) -> str:
    """Put the download command on the clipboard (and the X11 selection, for a middle click); returns it."""
    from qtpy.QtGui import QClipboard
    from qtpy.QtWidgets import QApplication
    text = command(paths)
    clip = QApplication.clipboard()
    clip.setText(text)
    if clip.supportsSelection():
        clip.setText(text, QClipboard.Selection)
    return text
