"""The harnesses' own local facts: who is logged in, and where Antigravity's quota probe runs.

- Claude: a config dir's ``.claude.json`` ``oauthAccount`` (the base dir ``~/.claude`` keeps it in the home).
- Antigravity (agy): its login from its own log (``applyAuthResult: email=``), and its zero-token quota probe
  ``agy -p /quota --output-format json`` (``num_turns: 0``).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

__all__ = ['AGY_DIR', 'agy_email', 'claude_account', 'locate_agy', 'probe_agy']

#: agy's own state dir (cli.log, log/, brain/).
AGY_DIR: Final = Path.home() / '.gemini' / 'antigravity-cli'
_LOG_TAIL: Final = 512 * 1024
_EMAIL: Final = re.compile(r'applyAuthResult: email=([^\s,]+@[^\s,]+)')
_PROBE_TIMEOUT_S: Final = 20


def claude_account(config_dir: Path, home: Path | None = None) -> dict | None:
    """A Claude config dir's login ``{email, org, orgUuid, tier}``, or ``None`` when not on a subscription."""
    home = Path.home() if home is None else home
    base = config_dir.resolve() == (home / '.claude').resolve()
    try:
        raw = json.loads(((home if base else config_dir) / '.claude.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    a = raw.get('oauthAccount') if isinstance(raw, Mapping) else None
    if not isinstance(a, Mapping) or not a.get('emailAddress'):
        return None
    return {'email': a['emailAddress'], 'org': a.get('organizationName'), 'orgUuid': a.get('organizationUuid'),
            'tier': a.get('seatTier')}  # fmt: skip


def _tail_email(file: Path) -> str | None:
    try:
        with file.open('rb') as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - _LOG_TAIL))
            tail = f.read().decode('utf-8', 'replace')
    except OSError:
        return None
    found = _EMAIL.findall(tail)
    return found[-1] if found else None


def agy_email(agy_dir: Path = AGY_DIR) -> str | None:
    """The login agy last applied: ``cli.log``, else the newest five ``log/cli-*.log``."""
    if email := _tail_email(agy_dir / 'cli.log'):
        return email
    try:
        logs = sorted((agy_dir / 'log').glob('cli-*.log'), key=lambda p: p.stat().st_mtime, reverse=True)[:5]
    except OSError:
        return None
    return next((e for log in logs if (e := _tail_email(log))), None)


def locate_agy(*, env: Mapping[str, str] | None = None, platform: str = sys.platform,
               home: Path | None = None, exists: Callable[[Path], bool] = Path.is_file) -> Path | None:  # fmt: skip
    """The agy binary: on PATH, else where its installer puts it (``%LOCALAPPDATA%/agy/bin``, ``~/.local/bin``)."""
    env = os.environ if env is None else env
    home = Path.home() if home is None else home
    names = ['agy.exe', 'agy.cmd'] if platform == 'win32' else ['agy']
    dirs = [Path(d) for d in (env.get('PATH') or env.get('Path') or '').split(os.pathsep) if d]
    if platform == 'win32':
        dirs += [Path(env['LOCALAPPDATA']) / 'agy' / 'bin'] if env.get('LOCALAPPDATA') else []
    else:
        dirs.append(home / '.local' / 'bin')
    return next((d / n for d in dirs for n in names if exists(d / n)), None)


def probe_agy(agy: Path, *, run: Callable = subprocess.run) -> dict:
    """Run agy's quota probe: its JSON, or ``{'error': {cause, door}}`` naming why it failed."""
    cmd = [str(agy), '-p', '/quota', '--output-format', 'json']
    if agy.suffix.lower() == '.cmd':
        cmd = ['cmd.exe', '/d', '/s', '/c', subprocess.list2cmdline(cmd)]
    try:
        done = run(cmd, capture_output=True, text=True, timeout=_PROBE_TIMEOUT_S, check=False,
                   env={**os.environ, 'CC_CONFIG_AGY_SMOKE': '1', 'CC_CONFIG_AGY_QUOTA_POLL': '1'})  # fmt: skip
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'error': {'cause': f'agy /quota failed: {str(error).splitlines()[0][:160]}',
                          'door': f'run `{agy} -p /quota` by hand to see why'}}  # fmt: skip
    if done.returncode:
        first = (done.stderr or done.stdout or '').strip().splitlines()
        return {'error': {'cause': f'agy /quota exited {done.returncode}: {(first or [""])[0][:160]}',
                          'door': f'run `{agy} -p /quota` by hand to see why'}}  # fmt: skip
    try:
        parsed = json.loads(done.stdout.strip())
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        return {'error': {'cause': 'agy /quota printed no JSON object',
                          'door': 'update agy: `--output-format json` is its measured contract'}}  # fmt: skip
    return parsed
