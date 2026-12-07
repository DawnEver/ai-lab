"""``ai_lab.serve``: a keyless local provider's server is started on demand, from the user's ``serve.toml``."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_lab import serve
from ai_lab.budget import state_dir
from ai_lab.client import Provider
from ai_lab.errors import Unsupported
from ai_lab.serve import argv, contention, ensure, models_of, preset, release, serve_file, specs, watch

ROW = Provider(name='llamacpp', wire='openai_chat', url='http://127.0.0.1:8080', auth='local', openai_path='/v1')


def test_argv_appends_host_and_port_from_the_catalogue_url():
    assert argv(ROW, {'command': ['llama-server', '-m', 'm.gguf']}) == [
        'llama-server', '-m', 'm.gguf', '--host', '127.0.0.1', '--port', '8080',
    ]  # fmt: skip


def test_argv_refuses_a_command_that_names_its_own_host_or_port():
    with pytest.raises(Unsupported, match='--port'):
        argv(ROW, {'command': ['llama-server', '--port', '9000']})


def test_a_running_server_is_not_started_again():
    spawned = []
    assert ensure(ROW, {'command': ['x']}, probe=lambda _: True, spawn=lambda c: spawned.append(c) or 1) == 'running'
    assert spawned == []


def test_a_down_server_is_spawned_and_waited_for():
    state = iter([False, False, True])
    spawned = []
    out = ensure(
        ROW,
        {'command': ['x']},
        probe=lambda _: next(state),
        spawn=lambda c: spawned.append(c) or 1,
        sleep=lambda _: None,
    )
    assert out == 'started'
    assert spawned == [['x', '--host', '127.0.0.1', '--port', '8080']]


def test_a_server_that_never_answers_is_reported_with_its_log():
    with pytest.raises(Unsupported, match='not healthy'):
        ensure(ROW, {'command': ['x']}, probe=lambda _: False, spawn=lambda _: None, sleep=lambda _: None, timeout=3)


def test_an_api_row_is_refused():
    row = Provider(name='p', wire='openai_chat', url='https://p.example', auth='api', openai_path='/v1')
    with pytest.raises(Unsupported, match='local'):
        ensure(row, {'command': ['x']}, probe=lambda _: True, spawn=lambda _: None)


def test_specs_names_the_file_when_a_provider_has_none(tmp_path):
    path = tmp_path / 'serve.toml'
    path.write_text('[other]\ncommand = ["x"]\n', encoding='utf-8')
    assert specs(path) == {'other': {'command': ['x']}}
    assert specs(tmp_path / 'absent.toml') == {}


# A server ai_lab.serve started is held by the sessions that ensured it and stopped when the last lets go.


def _started(tmp_path, holder):
    answers = iter([False, True])
    return ensure(
        ROW, {'command': ['x']}, probe=lambda _: next(answers), spawn=lambda _: 4242,
        sleep=lambda _: None, holder=holder, state=tmp_path, watcher=lambda *_: None,
    )  # fmt: skip


def test_the_last_holder_to_release_stops_the_server_it_started(tmp_path):
    assert _started(tmp_path, 100) == 'started'
    assert ensure(ROW, {'command': ['x']}, probe=lambda _: True, holder=200, state=tmp_path) == 'running'
    stopped = []
    alive = {100, 200, 4242}.__contains__
    assert release(ROW, 100, alive=alive, stop=stopped.append, state=tmp_path) == 'held'
    assert stopped == []
    assert release(ROW, 200, alive=alive, stop=stopped.append, state=tmp_path) == 'stopped'
    assert stopped == [4242]


def test_a_dead_holder_never_keeps_the_server_up(tmp_path):
    _started(tmp_path, 100)
    ensure(ROW, {'command': ['x']}, probe=lambda _: True, holder=200, state=tmp_path)
    stopped = []
    assert release(ROW, 100, alive={100, 4242}.__contains__, stop=stopped.append, state=tmp_path) == 'stopped'
    assert stopped == [4242], 'holder 200 died without releasing'


def test_a_server_serve_did_not_start_is_never_stopped(tmp_path):
    ensure(ROW, {'command': ['x']}, probe=lambda _: True, holder=100, state=tmp_path)
    stopped = []
    assert release(ROW, 100, alive=lambda _: True, stop=stopped.append, state=tmp_path) == 'not-ours'
    assert stopped == []


def test_the_watcher_stops_the_server_once_every_holder_is_gone_even_without_release(tmp_path):
    # A closed terminal kills the launcher before it can release: the watcher sees no live holder and stops.
    _started(tmp_path, 100)
    living = {100, 4242}
    ticks = []

    def sleep(_):
        ticks.append(1)
        if len(ticks) == 2:
            living.discard(100)  # the window is closed

    stopped = []
    assert watch(ROW, alive=living.__contains__, stop=stopped.append, sleep=sleep, state=tmp_path) == 'stopped'
    assert stopped == [4242]
    assert not (tmp_path / 'serve-llamacpp.pid').exists()


def test_the_watcher_leaves_when_the_server_is_released_or_gone(tmp_path):
    _started(tmp_path, 100)
    release(ROW, 100, alive=lambda _: True, stop=lambda _: None, state=tmp_path)
    assert watch(ROW, alive=lambda _: True, stop=lambda _: None, sleep=lambda _: None, state=tmp_path) == 'released'


# Several models behind one router server: serve.toml is the one source; the INI preset is rendered from it.

ROUTER = {
    'command': ['llama-server', '--models-max', '1'],
    'default': 'qwen3.8-27b',
    'shared': {'jinja': True, 'flash-attn': 'on'},
    'models': {
        'qwen3.8-27b': {'model': '~/m/q.gguf', 'ctx-size': 196608, 'cache-type-k': 'q8_0'},
        'qwen3-coder-30b-a3b': {'model': '/abs/c.gguf', 'n-cpu-moe': 14},
    },
}


def test_the_preset_is_rendered_from_the_toml_tables():
    text = preset(ROUTER)
    assert text.startswith('version = 1\n')
    assert '[*]\njinja = true\nflash-attn = on\n' in text
    assert f'[qwen3.8-27b]\nmodel = {Path("~/m/q.gguf").expanduser()}\nctx-size = 196608\ncache-type-k = q8_0\n' in text
    assert '[qwen3-coder-30b-a3b]\nmodel = /abs/c.gguf\nn-cpu-moe = 14\n' in text


def test_a_router_spec_starts_with_its_rendered_preset(tmp_path):
    command = argv(ROW, ROUTER, preset_file=tmp_path / 'serve-llamacpp.ini')
    assert command == [
        'llama-server', '--models-max', '1', '--models-preset', str(tmp_path / 'serve-llamacpp.ini'),
        '--host', '127.0.0.1', '--port', '8080',
    ]  # fmt: skip
    assert (tmp_path / 'serve-llamacpp.ini').read_text(encoding='utf-8') == preset(ROUTER)


def test_models_lists_the_names_and_the_default():
    assert models_of(ROUTER) == (['qwen3-coder-30b-a3b', 'qwen3.8-27b'], 'qwen3.8-27b')
    assert models_of({'command': ['x']}) == ([], None)


def test_a_default_that_names_no_model_is_refused():
    with pytest.raises(Unsupported, match='default'):
        models_of({**ROUTER, 'default': 'nope'})


def test_ensure_loads_the_chosen_model_and_refuses_an_unknown_one(tmp_path):
    loaded = []
    out = ensure(
        ROW,
        ROUTER,
        probe=lambda _: True,
        state=tmp_path,
        model='qwen3-coder-30b-a3b',
        load=lambda u, m, t: loaded.append(m),
    )
    assert out == 'running'
    assert loaded == ['qwen3-coder-30b-a3b']
    with pytest.raises(Unsupported, match=r'qwen3.8-27b'):
        ensure(ROW, ROUTER, probe=lambda _: True, state=tmp_path, model='nope', load=lambda u, m, t: None)


def test_a_switch_away_from_a_model_another_live_session_uses_is_announced(tmp_path):
    holders = tmp_path / 'serve-llamacpp.holders'
    holders.write_text('[100, 200]', encoding='utf-8')
    note = contention(
        ROW, 'qwen3-coder-30b-a3b', holder=200, loaded=lambda _: 'qwen3.8-27b', alive=lambda _: True, state=tmp_path
    )
    assert 'qwen3.8-27b' in note
    assert 'another session' in note
    assert (
        contention(ROW, 'qwen3.8-27b', holder=200, loaded=lambda _: 'qwen3.8-27b', alive=lambda _: True, state=tmp_path)
        is None
    )
    assert (
        contention(
            ROW,
            'qwen3-coder-30b-a3b',
            holder=200,
            loaded=lambda _: 'qwen3.8-27b',
            alive={200}.__contains__,
            state=tmp_path,
        )
        is None
    ), 'the other holder is gone'
    assert (
        contention(ROW, 'qwen3-coder-30b-a3b', holder=200, loaded=lambda _: None, alive=lambda _: True, state=tmp_path)
        is None
    ), 'nothing loaded'


def test_a_started_servers_log_and_preset_live_in_the_state_directory(tmp_path):
    logs = []
    answers = iter([False, True])
    ensure(
        ROW, ROUTER, probe=lambda _: next(answers), spawn=lambda _: 4242, sleep=lambda _: None,
        holder=100, state=tmp_path, watcher=lambda _, log: logs.append(log),
    )  # fmt: skip
    assert logs == [tmp_path / 'serve-llamacpp.log']
    assert (tmp_path / 'serve-llamacpp.ini').read_text(encoding='utf-8') == preset(ROUTER)


def test_a_model_that_never_loads_is_refused_naming_the_server_log(tmp_path):
    def stuck(url, model, timeout):
        msg = f'model {model!r} not loaded after {timeout:.0f}s'
        raise Unsupported(msg)

    with pytest.raises(Unsupported, match='not loaded') as refused:
        ensure(ROW, ROUTER, probe=lambda _: True, state=tmp_path, model='qwen3.8-27b', load=stuck)
    assert str(tmp_path / 'serve-llamacpp.log') in str(refused.value)


def test_a_corrupt_holders_file_is_refused_naming_it_and_the_remedy(tmp_path):
    holders = tmp_path / 'serve-llamacpp.holders'
    holders.write_text('[100,', encoding='utf-8')
    with pytest.raises(Unsupported, match='delete it') as refused:
        release(ROW, 100, alive=lambda _: True, stop=lambda _: None, state=tmp_path)
    assert str(holders) in str(refused.value)


def test_a_write_never_collides_with_another_writers_temporary(tmp_path):
    # Two sessions write one holders file at once: neither may write through the other's temporary.
    # Its own state directory: the autouse home fixture writes machine.toml into tmp_path itself.
    state = tmp_path / 'state'
    state.mkdir()
    (state / 'serve-llamacpp.holders.new').mkdir()
    ensure(ROW, {'command': ['x']}, probe=lambda _: True, holder=100, state=state)
    assert (state / 'serve-llamacpp.holders').read_text(encoding='utf-8') == '[100]'
    assert sorted(p.name for p in state.iterdir()) == ['serve-llamacpp.holders', 'serve-llamacpp.holders.new']


def test_by_default_the_servers_files_live_in_the_state_directory_and_none_in_the_config_root():
    """``config_root`` holds only the user's ``serve.toml``; pid, holders, log and preset are runtime state."""
    answers = iter([False, True])
    ensure(
        ROW, ROUTER, probe=lambda _: next(answers), spawn=lambda _: 4242, sleep=lambda _: None,
        holder=100, watcher=lambda *_: None,
    )  # fmt: skip
    written = sorted(p.name for p in (state_dir() / 'serve').iterdir())
    assert written == ['serve-llamacpp.holders', 'serve-llamacpp.ini', 'serve-llamacpp.pid']
    config = serve_file().parent
    assert not config.exists() or not any(config.iterdir())


def test_ensure_on_the_command_line_passes_its_timeout_through(monkeypatch):
    """``ensure --timeout <seconds>`` bounds the health wait it reaches."""
    waits = []
    serve_file().parent.mkdir(parents=True, exist_ok=True)
    serve_file().write_text('[llamacpp]\ncommand = ["x"]\n', encoding='utf-8')
    monkeypatch.setattr(serve, 'catalogue', lambda: {'llamacpp': ROW})
    monkeypatch.setattr(serve, '_spawn', lambda command, log: None)
    monkeypatch.setattr(serve, '_probe', lambda _: False)
    monkeypatch.setattr(serve, '_await', lambda row, probe, sleep, timeout, log: waits.append(timeout))
    assert serve.main(['ensure', 'llamacpp', '--timeout', '7']) == 0
    assert waits == [7.0]


def test_ensure_bounds_the_model_load_by_its_timeout(tmp_path):
    loads = []
    ensure(
        ROW, ROUTER, probe=lambda _: True, state=tmp_path, model='qwen3.8-27b', timeout=7,
        load=lambda url, model, timeout: loads.append((model, timeout)),
    )  # fmt: skip
    assert loads == [('qwen3.8-27b', 7)]
