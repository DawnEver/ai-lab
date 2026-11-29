"""Where each agent CLI lives: PATH first, then the agent's declared default install dirs.

A console opened before an agent was installed has a PATH without its install dir (agy's installer adds
``%LOCALAPPDATA%/agy/bin`` to the user PATH only for consoles opened later), so PATH alone is not the answer.
When the binary is nowhere, the refusal names every place looked and the door.
"""

from __future__ import annotations

import shutil
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

from ai_lab import hostenv
from ai_lab.errors import Unsupported

__all__ = ['AgentNotFound', 'install_dirs', 'locate']


class AgentNotFound(Unsupported):
    """No agent binary on PATH nor in its install dirs."""


def install_dirs(name: str, *, env: Mapping[str, str], platform: str, home: Path) -> list[Path]:
    """*name*'s default install dirs on *platform*, in search order (``[]`` for an agent with none known)."""
    local_bin = home / '.local' / 'bin'
    if platform == 'win32':
        appdata, localappdata = env.get('APPDATA'), env.get('LOCALAPPDATA')
        dirs = {
            'agy': [Path(localappdata) / 'agy' / 'bin'] if localappdata else [],
            'claude': [local_bin],
            'codex': [Path(appdata) / 'npm'] if appdata else [],
        }
    else:
        dirs = {'agy': [local_bin], 'claude': [local_bin], 'codex': []}
    return dirs.get(name, [])


def locate(
    name: str, *, env: Mapping[str, str] | None = None, platform: str = sys.platform, home: Path | None = None,
    which: Callable[..., str | None] = shutil.which,
) -> Path:  # fmt: skip
    """The *name* binary: on PATH, else in its install dirs; :class:`AgentNotFound` naming where it looked."""
    env = hostenv.environment() if env is None else env
    home = Path.home() if home is None else home
    path = env.get('PATH') or env.get('Path') or ''
    if found := which(name, path=path):
        return Path(found)
    dirs = install_dirs(name, env=env, platform=platform, home=home)
    for d in dirs:
        if found := which(name, path=str(d)):
            return Path(found)
    looked = ', '.join(['PATH', *(str(d) for d in dirs)])
    msg = (f'{name!r} is not installed on this host (looked in {looked}); install it, or if it was installed '
           f'after this console opened, reopen the console or add its bin dir to PATH')  # fmt: skip
    raise AgentNotFound(msg)
