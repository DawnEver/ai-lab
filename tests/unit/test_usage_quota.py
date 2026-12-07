"""``ai_lab.usage``: each source's quota read into windows, the series, and the records ``read`` emits."""

from __future__ import annotations

import io
import json
import threading
from datetime import UTC, datetime

import pytest
from lab_commons.credentials import NoCredential

from ai_lab.client import Provider
from ai_lab.errors import ProviderError
from ai_lab.usage import __main__ as cli
from ai_lab.usage import store
from ai_lab.usage.balances import BalanceEntry, parse_entry, read_balance
from ai_lab.usage.harnesses import agy_email, claude_account, probe_agy
from ai_lab.usage.quota import agy_pools, agy_tier, claude_windows, codex_windows, project, window_view, windows_now
from ai_lab.usage.series import burn, read_series, record_sample

H = 3_600_000
T0 = 1_790_000_000_000
NOW = T0


def w5(used, reset=T0 + 5 * H):
    return {'5h': {'used': used, 'resetsAt': reset, 'windowMs': 5 * H}}


def sample(frm, at, used):
    return {'from': frm, 'at': at, 'windows': w5(used)}


def test_claude_and_codex_payloads_read_as_windows_labeled_by_length():
    rl = {'five_hour': {'used_percentage': 5, 'resets_at': (NOW + H) / 1000}, 'seven_day': {'used_percentage': 'x'}}
    assert claude_windows(rl) == {'5h': {'used': 5.0, 'resetsAt': NOW + H, 'windowMs': 5 * H}}
    assert claude_windows(None) == {}
    limits = {
        'primary': {'usedPercent': 120, 'resetsAt': 100, 'windowDurationMins': 300},
        'secondary': {'usedPercent': 3, 'resetsAt': 200, 'windowDurationMins': 10080},
    }
    assert codex_windows(limits) == {
        '5h': {'used': 100.0, 'resetsAt': 100_000, 'windowMs': 5 * H},
        '7d': {'used': 3.0, 'resetsAt': 200_000, 'windowMs': 168 * H},
    }


def test_agy_tiers_and_both_measured_contracts():
    assert agy_tier('gemini-5h') == ('gemini', 5 * H)
    assert agy_tier('3p-weekly', 'weekly') == ('claude-gpt', 168 * H)
    assert agy_tier('claude_weekly') == ('claude', 168 * H)
    assert agy_tier('7d') == ('agy', 168 * H)
    assert agy_tier('gemini') is None
    now = datetime(2026, 11, 19, 16, 52, 29, tzinfo=UTC).timestamp() * 1000
    probe = {
        'command': {
            'data': {
                'groups': [
                    {
                        'buckets': [
                            {
                                'id': 'gemini-weekly',
                                'window': 'weekly',
                                'remaining_fraction': 0.95,
                                'reset_time': '2026-11-26T11:47:21Z',
                            }
                        ]
                    },
                    {
                        'buckets': [
                            {
                                'id': '3p-5h',
                                'window': '5h',
                                'remaining_fraction': 1,
                                'reset_time': '2026-11-19T21:52:29Z',
                            }
                        ]
                    },
                ]
            }
        }
    }
    pools = agy_pools(probe, now)
    assert sorted(pools) == ['claude-gpt', 'gemini']
    assert round(pools['gemini']['7d']['used']) == 5
    assert pools['claude-gpt']['5h']['used'] == 0
    line = agy_pools(
        {
            'quota': {
                'gemini-5h': {'remaining_fraction': 0.9, 'reset_in_seconds': 3600},
                '3p-weekly': {'used_percentage': 42, 'reset_time': 1_800_000_000},
                'junk': {'remaining_fraction': 1},
            }
        },
        now,
    )
    assert line['gemini']['5h']['resetsAt'] == now + H
    assert line['claude-gpt']['7d'] == {'used': 42.0, 'resetsAt': 1_800_000_000_000, 'windowMs': 168 * H}


def test_window_view_and_the_one_forecast():
    assert round(window_view({'used': 80, 'resetsAt': NOW + H, 'windowMs': 5 * H}, NOW)['perHour']) == 20
    assert window_view({'used': 30, 'resetsAt': NOW + 4.8 * H, 'windowMs': 5 * H}, NOW)['perHour'] is None
    assert window_view({'used': 90, 'resetsAt': NOW - 1, 'windowMs': 5 * H}, NOW) is None
    v = window_view({'used': 60, 'resetsAt': NOW + 3 * H, 'windowMs': 5 * H}, NOW)
    assert project(v, recent=None, now=NOW, fresh=True) == {'atReset': 150, 'eta': NOW + 40 / 30 * H, 'short': True}
    assert project(v, recent=10, now=NOW, fresh=True) == {'atReset': 90, 'eta': NOW + 4 * H, 'short': False}
    assert project(v, recent=0, now=NOW, fresh=True)['eta'] is None
    assert project(v, recent=None, now=NOW, fresh=False) is None
    assert project({**v, 'used': 100}, recent=None, now=NOW, fresh=True) is None


def test_a_series_grows_with_change_not_time(tmp_path):
    f = tmp_path / 's.jsonl'
    assert not record_sample(f, {}, T0)
    assert record_sample(f, w5(10), T0)
    assert not record_sample(f, w5(10), T0 + 30_000), 'unchanged within a minute: nothing written'
    assert record_sample(f, w5(10), T0 + 90_000)
    assert record_sample(f, w5(12), T0 + 120_000)
    assert [(s['from'] - T0, s['at'] - T0, s['windows']['5h']['used']) for s in read_series(f)] == [
        (0, 90_000, 10),
        (120_000, 120_000, 12),
    ]


def test_a_reading_keeps_an_omitted_window_and_drops_reset_history(tmp_path):
    f = tmp_path / 's.jsonl'
    w7 = {'7d': {'used': 1, 'resetsAt': T0 + 100 * H, 'windowMs': 168 * H}}
    record_sample(f, {**w5(0), **w7}, T0)
    assert not record_sample(f, w7, T0 + 5000)
    assert sorted(read_series(f)[-1]['windows']) == ['5h', '7d']
    g = tmp_path / 'g.jsonl'
    record_sample(g, w5(50), T0 + H)
    record_sample(g, w5(3, T0 + 10 * H), T0 + 6 * H)
    assert [s['windows']['5h']['used'] for s in read_series(g)] == [3]
    with g.open('a', encoding='utf-8') as out:
        out.write('{torn\n')
    assert len(read_series(g)) == 1
    assert read_series(tmp_path / 'missing') == []


def test_burn_places_a_rise_between_sightings_and_stale_cells_are_unknown():
    b = burn([sample(T0 + 2 * H, T0 + 2 * H, 40)], '5h', now=T0 + 2 * H, cells=5)
    assert [None if c is None else round(c, 6) for c in b['cells']] == [1, 1, None, None, None]
    assert round(b['now']) == 20
    b = burn([sample(T0 + 0.5 * H, T0 + 2 * H, 0), sample(T0 + 2.5 * H, T0 + 3 * H, 30)], '5h', now=T0 + 3 * H, cells=5)
    assert [None if c is None else round(c, 6) for c in b['cells']] == [0, 0, 1.5, None, None]
    old = {'from': T0 - 4 * H, 'at': T0 - 4 * H, 'windows': w5(90, T0)}
    b = burn([old, sample(T0 + H, T0 + H, 20)], '5h', now=T0 + 3 * H, cells=5, seen_until=T0 + H)
    assert [None if c is None else round(c, 6) for c in b['cells']] == [1, -1, -1, None, None]
    assert b['now'] is None
    assert burn([], '5h', now=T0, cells=5) is None


def test_windows_now_shortest_first_and_a_passed_reset_is_a_new_window():
    w = {'7d': {'used': 10, 'resetsAt': T0 + 100 * H, 'windowMs': 168 * H}, **w5(40, T0 + 3 * H)}
    at, windows = windows_now([{'from': T0, 'at': T0, 'windows': w}], now=T0, stale_ms=15 * 60_000)
    assert at == T0
    assert [x['k'] for x in windows] == ['5h', '7d']
    assert len(windows[0]['cells']) == 10
    assert windows[0]['forecast']['short'] is False
    _, later = windows_now([{'from': T0, 'at': T0, 'windows': w}], now=T0 + 4 * H, stale_ms=15 * 60_000)
    assert later[0] == {'k': '5h', 'used': 0, 'resetsAt': None, 'windowMs': 5 * H, 'cells': [], 'forecast': None}
    assert windows_now([], now=T0, stale_ms=1) == (None, [])


def _claude_dir(tmp_path, email='a@example.com'):
    d = tmp_path / '.claude-team'
    d.mkdir()
    oauth = {'emailAddress': email, 'organizationName': 'Team A', 'organizationUuid': 'u1', 'seatTier': 'pro'}
    (d / '.claude.json').write_text(json.dumps({'oauthAccount': oauth}), encoding='utf-8')
    return d


def test_claude_account_reads_the_dir_or_the_home_for_the_base(tmp_path):
    d = _claude_dir(tmp_path)
    assert claude_account(d, tmp_path) == {'email': 'a@example.com', 'org': 'Team A', 'orgUuid': 'u1', 'tier': 'pro'}
    base = tmp_path / '.claude'
    base.mkdir()
    assert claude_account(base, tmp_path) is None
    (tmp_path / '.claude.json').write_text(json.dumps({'oauthAccount': {'emailAddress': 'b@example.com'}}), 'utf-8')
    assert claude_account(base, tmp_path)['email'] == 'b@example.com'


def test_record_then_read_one_record_per_claude_dir_and_codex_login(tmp_path, monkeypatch):
    root = tmp_path / 'store'
    d = _claude_dir(tmp_path)
    monkeypatch.setattr('ai_lab.usage.__main__.claude_account', lambda path, home=None: claude_account(path, tmp_path))
    rl = {'rate_limits': {'five_hour': {'used_percentage': 30, 'resets_at': (NOW + 3 * H) / 1000}}}
    assert cli.record_payload('claude', rl, root, now=NOW, path=d)
    codex = {
        'account': {'email': 'C@example.com', 'plan': 'plus'},
        'rateLimits': {'primary': {'usedPercent': 7, 'resetsAt': (NOW + H) / 1000, 'windowDurationMins': 300}},
    }
    cli.record_payload('codex', codex, root, now=NOW, path=tmp_path / 'codex-home')
    recs = cli.read_records(
        root, now=NOW, machine='m1', claude_dirs=[('team', d), ('gone', tmp_path / 'x')], agy_dir=tmp_path / 'no-agy'
    )
    claude, gone, cx = recs
    assert claude['key'] == 'claude:a@example.com|u1'
    assert claude['label'] == 'team'
    assert claude['windows'][0]['used'] == 30
    assert gone['key'] == 'claude:m1/gone|'
    assert gone['account'] is None
    assert gone['windows'] == []
    assert cx['key'] == 'codex:c@example.com'
    assert cx['dirs'] == [str(tmp_path / 'codex-home')]
    assert cx['windows'][0]['used'] == 7
    assert not (root / 'a@example.com').exists()
    assert all('@' not in p.name for p in root.iterdir()), 'no email in a store file name'


def test_agy_pools_record_per_login_and_the_probe_failure_teaches(tmp_path, monkeypatch):
    root, agy_dir = tmp_path / 'store', tmp_path / 'agy'
    agy_dir.mkdir()
    (agy_dir / 'cli.log').write_text('x applyAuthResult: email=g@example.com\n', encoding='utf-8')
    assert agy_email(agy_dir) == 'g@example.com'
    recs = cli.read_records(root, now=NOW, agy_dir=agy_dir)
    assert [(r['key'], r['windows']) for r in recs] == [('agy:g@example.com', [])], 'logged in, no sample yet'
    line = {'quota': {'gemini-5h': {'remaining_fraction': 0.5, 'reset_in_seconds': 3600}}}
    assert cli.record_payload('agy', line, root, now=NOW, agy_dir=agy_dir) == agy_pools(line, NOW)
    monkeypatch.setenv('PATH', str(tmp_path / 'empty'))
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'empty'))
    monkeypatch.setattr('ai_lab.agents.Path.home', lambda: tmp_path / 'empty')
    assert 'error' in cli._probe(root, now=NOW, agy_dir=agy_dir)
    (rec,) = cli.read_records(root, now=NOW, agy_dir=agy_dir)
    assert rec['key'] == 'agy:g@example.com|gemini'
    assert rec['windows'][0]['used'] == 50
    assert rec['problems'][0]['door'] == 'install agy, or put its bin dir on PATH'


def test_probe_agy_names_each_failure(tmp_path):
    class Done:
        def __init__(self, code, out):
            self.returncode, self.stdout, self.stderr = code, out, ''

    agy = tmp_path / 'agy'
    assert probe_agy(agy, run=lambda *a, **k: Done(0, '{"command": {}}')) == {'command': {}}
    assert 'exited 2' in probe_agy(agy, run=lambda *a, **k: Done(2, 'boom'))['error']['cause']
    assert 'no JSON' in probe_agy(agy, run=lambda *a, **k: Done(0, 'hello'))['error']['cause']


def test_balances_read_per_provider_and_every_wall_names_its_door():
    def get(body):
        return lambda url, headers, **kw: json.dumps(body)

    def key(host, username):
        return 'k'

    ds = read_balance(
        BalanceEntry('deepseek'),
        now=NOW,
        key_for=key,
        get=get(
            {'balance_infos': [{'currency': 'USD', 'total_balance': '2.5'}, {'currency': 'CNY', 'total_balance': '10'}]}
        ),
    )
    assert ds['key'] == 'api:deepseek:default'
    assert ds['balances'] == [{'currency': 'CNY', 'amount': 10.0}, {'currency': 'USD', 'amount': 2.5}]
    orr = read_balance(
        parse_entry('openrouter:lab'), now=NOW, key_for=key, get=get({'data': {'total_credits': 10, 'total_usage': 4}})
    )
    assert (orr['key'], orr['balances']) == ('api:openrouter:lab', [{'currency': 'USD', 'amount': 6.0}])
    # Kimi has a reader but no packaged catalogue row: a user's providers.toml row makes it readable.
    moonshot = Provider('kimi', 'openai_chat', 'https://api.moonshot.cn', 'api', 'KIMI_API_KEY', openai_path='/v1')
    kimi = read_balance(
        BalanceEntry('kimi'),
        now=NOW,
        key_for=key,
        providers={'kimi': moonshot},
        get=get({'data': {'available_balance': 3}}),
    )
    assert kimi['balances'] == [{'currency': 'CNY', 'amount': 3.0}]
    unsupported = read_balance(BalanceEntry('anthropic'), now=NOW, key_for=key)
    assert unsupported['kind'] == 'error'
    assert unsupported['error']['cause'].startswith('unsupported: anthropic')
    assert 'not in the provider catalogue' in read_balance(BalanceEntry('nope'), now=NOW)['error']['cause']

    def no_key(host, username):
        msg = 'none stored'
        raise NoCredential(msg)

    assert read_balance(BalanceEntry('deepseek'), now=NOW, key_for=no_key)['error']['door'].startswith(
        'python -m ai_lab.auth login deepseek'
    )

    def denied(url, headers, **kw):
        msg = 'HTTP 401'
        raise ProviderError(msg, kind='auth', status=401)

    assert 'login' in read_balance(BalanceEntry('deepseek'), now=NOW, key_for=key, get=denied)['error']['door']
    assert parse_entry('deepseek:lab:api-key-lab') == BalanceEntry('deepseek', 'lab', 'api-key-lab')
    with pytest.raises(Exception, match='names no provider'):
        parse_entry(':x')


def test_the_cli_records_from_stdin_and_reads_json(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'store'
    line = {'quota': {'gemini-5h': {'remaining_fraction': 0.75, 'reset_in_seconds': 3600}}, 'email': 'g@example.com'}
    monkeypatch.setattr('sys.stdin', io.StringIO(json.dumps(line)))
    assert cli.main(['--store', str(root), 'record', 'agy', '--json', '--agy-dir', str(tmp_path / 'none')]) == 0
    assert json.loads(capsys.readouterr().out)['gemini']['5h']['used'] == 25
    assert cli.main(['--store', str(root), 'read', '--json', '--agy-dir', str(tmp_path / 'none')]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [r['key'] for r in doc['records']] == ['agy:g@example.com|gemini']
    assert store.default_store().name == 'usage'


def test_record_is_bounded_so_a_detached_recorder_never_lingers(tmp_path, monkeypatch):
    # A statusLine launches `record` detached; a stdin that never closes must not keep it alive.
    armed = []
    monkeypatch.setattr(cli, '_exit_after', armed.append)
    monkeypatch.setattr('sys.stdin', io.StringIO('null'))
    assert cli.main(['--store', str(tmp_path), 'record', 'claude', '--dry-run']) == 0
    assert armed == [cli.RECORD_WALL_S]


def test_exit_after_ends_the_process_once_its_wall_passes():
    gone = threading.Event()
    timer = cli._exit_after(0.01, exit_fn=lambda code: gone.set())
    assert timer.daemon
    assert gone.wait(2)
