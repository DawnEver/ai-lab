"""The month's spend: every call's tokens priced at its time, summed per month and per tag (user ruling 2026-10-31)."""

import json
from datetime import UTC, date, datetime

import pytest

from ai_lab import ResponseRequest, Text, budget, connect, hostenv, spend
from ai_lab.errors import Unsupported
from ai_lab.prices import BATCH_RATE, Price, Quote
from ai_lab.retired import RETIRED

_REQUEST = ResponseRequest('i', (Text('t'),), {'type': 'object', 'properties': {}})
_ONE_PER_MILLION = Quote(Price(1.0, 2.0, 0.5), 'test', agreed=True, sources={})


def _price(client, at):
    return _ONE_PER_MILLION if client == 'anthropic:claude-x' else None


def _reply(inp, out, cached=0):
    def post(call, **_):
        usage = {'input_tokens': inp, 'output_tokens': out, 'cache_read_input_tokens': cached}
        return {'content': [{'type': 'text', 'text': '{}'}], 'usage': usage}

    return post


def _write(directory, day, *rows):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f'tokens-{day}.jsonl').open('a', encoding='utf-8') as out:
        for row in rows:
            out.write(json.dumps(row) + '\n')


def _row(tag, inp, out=0, model='claude-x', at='2026-10-05T00:00:00+00:00'):
    return {'provider': 'anthropic', 'key': None, 'tokens': inp + out, 'model': model, 'input': inp, 'output': out,
            'cached': 0, 'at': at, 'tag': tag}  # fmt: skip


def test_a_call_records_its_model_tokens_time_and_the_tag_it_is_charged_to(keys, monkeypatch):
    monkeypatch.setenv(hostenv.TAG_ENV, 'DawnEver/dev-lab#11')
    connect('anthropic:claude-x', post=_reply(700, 300, cached=200)).respond(_REQUEST)
    (row,) = [json.loads(line) for line in budget.ledger_file().read_text('utf-8').splitlines()]
    assert row['tag'] == 'DawnEver/dev-lab#11'
    assert (row['model'], row['input'], row['output'], row['cached'], row['tokens']) == (
        'claude-x',
        900,
        300,
        200,
        1200,
    )
    assert datetime.fromisoformat(row['at']).tzinfo is not None


def test_planted_control_an_untagged_call_is_charged_to_no_tag(keys, monkeypatch):
    monkeypatch.delenv(hostenv.TAG_ENV, raising=False)
    connect('anthropic:claude-x', post=_reply(1, 1)).respond(_REQUEST)
    (row,) = [json.loads(line) for line in budget.ledger_file().read_text('utf-8').splitlines()]
    assert row['tag'] is None


def test_the_report_prices_each_call_and_sums_the_month_and_each_tag(tmp_path):
    _write(tmp_path, '2026-09-30', _row('r#1', 1_000_000))  # last month: in the window, not the month
    _write(tmp_path, '2026-10-05', _row('r#1', 1_000_000, 1_000_000), _row('r#2', 2_000_000))
    _write(tmp_path, '2026-10-06', _row(None, 1_000_000), _row('r#2', 1, model='unpriced-model'))
    got = spend.report(today=date(2026, 10, 6), directory=tmp_path, price=_price)
    assert got['month'] == '2026-10'
    assert got['spent_usd'] == pytest.approx(3.0 + 2.0 + 1.0)
    assert got['month_by_tag'] == pytest.approx({'r#1': 3.0, 'r#2': 2.0})
    assert got['window']['by_tag'] == pytest.approx({'r#1': 4.0, 'r#2': 2.0})
    assert got['window']['days'] == 7, 'from the first ledger day in the lookback to today'
    assert got['unpriced_calls'] == 1


def test_a_legacy_row_without_a_model_is_unpriced_never_free_and_never_a_crash(tmp_path):
    _write(tmp_path, '2026-10-06', {'provider': 'anthropic', 'key': None, 'tokens': 10})
    got = spend.report(today=date(2026, 10, 6), directory=tmp_path, price=_price)
    assert (got['spent_usd'], got['unpriced_calls']) == (0.0, 1)


def test_a_row_is_priced_at_its_own_time(tmp_path):
    seen = []

    def price(client, at):
        seen.append(at)
        return _ONE_PER_MILLION

    _write(tmp_path, '2026-10-05', _row('r#1', 1, at='2026-10-05T12:00:00+00:00'))
    spend.report(today=date(2026, 10, 6), directory=tmp_path, price=price)
    assert seen == [datetime(2026, 10, 5, 12, tzinfo=UTC)]


def test_the_cli_prints_the_report_as_json(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(budget, 'rate', _price)
    monkeypatch.setattr(budget, 'state_dir', lambda: tmp_path)
    _write(tmp_path, datetime.now(UTC).date().isoformat(), _row('r#1', 1_000_000, at=datetime.now(UTC).isoformat()))
    assert spend.main(['--json']) == 0
    got = json.loads(capsys.readouterr().out)
    assert got['schema'] == spend.SPEND_SCHEMA
    assert got['month_by_tag'] == {'r#1': 1.0}


def test_a_batch_row_is_priced_at_the_batch_rate(tmp_path):
    _write(tmp_path, '2026-10-05', {**_row('r#1', 1_000_000, 1_000_000), 'batch': True}, _row('r#2', 1_000_000))
    got = spend.report(today=date(2026, 10, 6), directory=tmp_path, price=_price)
    assert got['month_by_tag'] == pytest.approx({'r#1': 3.0 * BATCH_RATE, 'r#2': 1.0})
    assert BATCH_RATE == 0.5


def test_the_report_reads_each_allotment_spent_against_allotted_from_the_budget_levels(keys, tmp_path, monkeypatch):
    machine = tmp_path / 'levels.toml'
    machine.write_text(
        '[ai_lab.spend_cap]\nanthropic = { amount = 50, currency = "USD" }\n'
        '[ai_lab.standing]\nreview = { provider = "anthropic", amount = 20, currency = "USD" }\n',
        encoding='utf-8',
    )
    monkeypatch.setenv('LAB_COMMONS_CONFIG', str(machine))
    monkeypatch.setattr(budget, 'rate', lambda client, at=None: _price(client, at))
    with budget.allot('campaign:T3', usd=5, provider='anthropic'):
        connect('anthropic:claude-x', post=_reply(1_000_000, 0)).respond(_REQUEST)
    got = spend.report()['budgets']
    held = {'provider': 'anthropic', 'default_usd': None}
    assert got['review'] == {**held, 'allotted_usd': 20.0, 'spent_usd': 0.0, 'standing': True}
    assert got['campaign:T3'] == {**held, 'allotted_usd': 5.0, 'spent_usd': 1.0, 'standing': False}


# --- the reset day (user ruling 2026-11-03, kept-capability 2026-11-06) ---------------------------------------


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """The machine file's ``[ai_lab.spend]`` table, as TOML rows."""

    def declare(rows=''):
        path = tmp_path / 'machine.toml'
        path.write_text(f'[ai_lab.spend]\n{rows}', encoding='utf-8')
        monkeypatch.setenv('LAB_COMMONS_CONFIG', str(path))

    declare()
    return declare


def test_the_default_month_opens_on_the_first(tmp_path, machine):
    got = spend.report(today=date(2026, 10, 6), directory=tmp_path, price=_price)
    assert got['month_opens'] == '2026-10-01'
    assert budget.DEFAULT_RESET_DAY == 1


def test_the_machine_file_sets_the_reset_day(tmp_path, machine):
    machine('reset_day = 15\n')
    _write(tmp_path, '2026-10-14', _row('r#1', 1_000_000))  # before the 15th: last month
    _write(tmp_path, '2026-10-15', _row('r#1', 2_000_000))
    got = spend.report(today=date(2026, 10, 20), directory=tmp_path, price=_price)
    assert got['month_opens'] == '2026-10-15', 'a month opens on its reset day'
    assert got['spent_usd'] == pytest.approx(2.0)


def test_a_month_opens_on_the_reset_day_of_the_previous_calendar_month_before_it(tmp_path, machine):
    machine('reset_day = 15\n')
    got = spend.report(today=date(2026, 1, 3), directory=tmp_path, price=_price)
    assert got['month_opens'] == '2025-12-15'


@pytest.mark.parametrize(
    'rows', ['reset_day = 0\n', 'reset_day = 29\n', 'reset_day = 1.5\n', 'reset_day = true\n', 'unknown = 1\n'],
)  # fmt: skip
def test_a_malformed_spend_table_is_refused_by_name(tmp_path, machine, rows):
    machine(rows)
    with pytest.raises(ValueError, match=r'\[ai_lab\.spend\]'):
        spend.report(today=date(2026, 10, 6), directory=tmp_path, price=_price)


_MOVED_SPEND_KEYS = [r for r in RETIRED if r.kind == 'field' and r.replacement.startswith('[ai_lab.spend_cap]')]


def test_the_month_and_the_reserve_both_left_the_spend_table():
    assert sorted(r.replacement for r in _MOVED_SPEND_KEYS) == [
        '[ai_lab.spend_cap]', '[ai_lab.spend_cap] minus [ai_lab.standing]',
    ]  # fmt: skip


@pytest.mark.parametrize('row', _MOVED_SPEND_KEYS, ids=lambda r: r.spelling)
def test_a_retired_spend_key_is_refused_naming_where_it_lives_now(tmp_path, machine, row):
    """The 750/250 split is now a provider's ``spend_cap`` minus what its ``standing`` allotments hold."""
    machine(f'{row.spelling} = 1000\n')
    with pytest.raises(Unsupported, match=r'registered in ai_lab.retired') as refused:
        spend.report(today=date(2026, 10, 6), directory=tmp_path, price=_price)
    assert repr(row.spelling) in str(refused.value)
    assert repr(row.replacement) in str(refused.value)


def test_a_torn_ledger_line_is_counted_never_a_failed_report(tmp_path):
    """#11 (1): an unlocked append can tear a line; the report counts it and prices every whole row."""
    _write(tmp_path, '2026-10-06', _row('r#1', 1_000_000))
    with (tmp_path / 'tokens-2026-10-06.jsonl').open('a', encoding='utf-8') as out:
        out.write('{"provider": "anthropic", "tok\n')
    got = spend.report(today=date(2026, 10, 6), directory=tmp_path, price=_price)
    assert got['spent_usd'] == pytest.approx(1.0)
    assert got['bad_lines'] == 1


def test_planted_control_a_whole_ledger_has_no_bad_lines(tmp_path):
    _write(tmp_path, '2026-10-06', _row('r#1', 1_000_000))
    got = spend.report(today=date(2026, 10, 6), directory=tmp_path, price=_price)
    assert got['bad_lines'] == 0


def test_a_call_whose_reply_reports_no_usage_is_charged_as_unpriced_never_skipped(keys, monkeypatch):
    """#11 (2): a reply without usage is still a call: it books an unmetered row the report counts as unpriced."""
    monkeypatch.delenv(hostenv.TAG_ENV, raising=False)

    def post(call, **_):
        return {'content': [{'type': 'text', 'text': '{}'}]}

    connect('anthropic:claude-x', post=post).respond(_REQUEST)
    (row,) = [json.loads(line) for line in budget.ledger_file().read_text('utf-8').splitlines()]
    assert row['unmetered'] is True
    assert budget.row_usd(row, _price) is None
    got = spend.report(directory=budget.state_dir(), price=_price)
    assert got['unpriced_calls'] == 1
