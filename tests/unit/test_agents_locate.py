"""``ai_lab.agents.locate``: PATH first, then the agent's install dirs; nowhere names every place and the door."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ai_lab import session
from ai_lab.agents import AgentNotFound, install_dirs, locate


def _which(present: Path):
    return lambda name, path: str(present) if str(present.parent) in path.split(os.pathsep) else None


def test_path_wins_then_the_install_dir_of_a_console_opened_before_the_install(tmp_path):
    on_path = tmp_path / 'p' / 'agy.exe'
    env = {'PATH': str(on_path.parent), 'LOCALAPPDATA': str(tmp_path / 'L')}
    assert locate('agy', env=env, platform='win32', home=tmp_path, which=_which(on_path)) == on_path
    installed = tmp_path / 'L' / 'agy' / 'bin' / 'agy.exe'
    env = {'PATH': str(tmp_path / 'nowhere'), 'LOCALAPPDATA': str(tmp_path / 'L')}
    assert locate('agy', env=env, platform='win32', home=tmp_path, which=_which(installed)) == installed
    assert install_dirs('agy', env={}, platform='linux', home=tmp_path) == [tmp_path / '.local' / 'bin']
    assert install_dirs('claude', env={}, platform='win32', home=tmp_path) == [tmp_path / '.local' / 'bin']
    assert install_dirs('codex', env={'APPDATA': 'A'}, platform='win32', home=tmp_path) == [Path('A') / 'npm']


def test_nowhere_names_every_place_looked_and_the_door(tmp_path):
    env = {'PATH': '', 'LOCALAPPDATA': str(tmp_path / 'L')}
    with pytest.raises(AgentNotFound) as caught:
        locate('agy', env=env, platform='win32', home=tmp_path, which=lambda name, path: None)
    text = str(caught.value)
    assert 'PATH' in text
    assert str(tmp_path / 'L' / 'agy' / 'bin') in text
    assert 'reopen the console' in text


def test_the_session_launcher_refuses_with_the_locator_wall(monkeypatch, capsys):
    def nowhere(name, env):
        msg = f'{name!r} is not installed on this host (looked in PATH); reopen the console'
        raise AgentNotFound(msg)

    monkeypatch.setattr('ai_lab.agents.locate', nowhere)
    assert session._run(['agy'], {}) == 127
    assert 'reopen the console' in capsys.readouterr().err
