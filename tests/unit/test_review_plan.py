"""``ai_lab.review.plan``: method data + project config + manifest -> reviewers with providers and prompts.

The planner sharp-review's Node host ran moved here with the method (PLAN-a-short-robust-toolchain P4); the host
collects the manifest, calls ``python -m ai_lab.review.plan`` and fans the planned reviewers out.
"""

import io
import json

import pytest
from dev_lab.dev.rules import RULES

from ai_lab import Provider, catalogue
from ai_lab.review.method import default_config, load_method
from ai_lab.review.plan import build_plan, effective_profiles, eligible_weights, main, report_path
from ai_lab.review.rules import render_prompt
from tests.review_principles import CALLER_ARGS, PRINCIPLES

MANIFEST = {'mode': 'review', 'range': 'HEAD', 'stats': {}, 'excludedSummary': '', 'diff': '+x'}
BASE = {'manifest': MANIFEST, 'rands': {'pick': [0, 0], 'shuffle': [0, 0]}, 'run_id': 'r', 'started_at': 't',
        'date': '2026-10-20', 'seed': 0}  # fmt: skip


@pytest.fixture(scope='module')
def method(method_dir):
    # The family's registry, given as dev-lab's review command gives it: the prompt budget is paid with its ids.
    return load_method(method_dir, principles=PRINCIPLES, requirements={}, registry=tuple(rule.id for rule in RULES))


def _plan(method, **kw):
    return build_plan(method, **{**BASE, **kw})


@pytest.mark.parametrize('run_mode', ['interactive', 'headless'])
def test_the_shipped_default_config_sends_every_run_mode_to_anthropic_only(method, run_mode):
    # User ruling 2026-10-28: a DEFAULT CONFIGURATION, not method data -- no request, no project config.
    p = _plan(method, run_mode=run_mode, forced='diff', available=['anthropic', 'claude', 'codex', 'kimi'])
    assert {r['provider'] for r in p['reviewers']} == {'anthropic'}


def test_a_project_config_overrides_the_shipped_default(method):
    cfg = {'providers': {'interactive': ['kimi']}}
    p = _plan(method, config=cfg, forced='diff', available=['anthropic', 'kimi'])
    assert [r['provider'] for r in p['reviewers']] == ['kimi']


def test_interactive_picks_two_profiles_over_the_alphabetical_roster_rotated_by_seed(method):
    # Planted control: with the default config emptied the method's roster rotation still runs.
    p = _plan(method, sources=['diff'], available=['kimi', 'claude', 'codex'], seed=1, defaults={})
    assert len(p['reviewers']) == 2
    assert sorted(r['provider'] for r in p['reviewers']) == ['codex', 'kimi']
    for r in p['reviewers']:
        assert (r['status'], r['call_mode']) == ('pending', 'review')
        assert '+x' in r['prompt']


def test_interactive_anthropic_reviewers_carry_the_model_the_method_declares(method):
    assert _plan(method, forced='diff', available=['anthropic'])['reviewers'][0]['model'] == 'opus'


def test_a_diff_profile_on_an_empty_manifest_is_skipped_and_an_explore_profile_still_runs(method):
    empty = {**MANIFEST, 'mode': 'empty', 'diff': None}
    p = _plan(method, manifest=empty, sources=['diff', 'deps'], available=['anthropic'],
              rands={'pick': [0, 0.99], 'shuffle': [0, 0]})  # fmt: skip
    by_name = {r['name']: r for r in p['reviewers']}
    assert by_name['diff']['status'] == 'skipped'
    assert (by_name['deps']['status'], by_name['deps']['call_mode']) == ('pending', 'agent')


def test_a_forced_unknown_profile_is_refused_by_name(method):
    with pytest.raises(ValueError, match='unknown profile nope'):
        _plan(method, forced='nope', available=['claude'])


def test_custom_profiles_add_to_the_method_set_and_weights_retune_it(method):
    profiles = effective_profiles(method, {
        'customProfiles': [{'key': 'hygiene', 'source': 'codebase', 'context': 'explore', 'scope': ['dead code'],
                            'weight': 0.3}],
        'profileWeights': {'architecture': 0},
    })  # fmt: skip
    assert profiles['hygiene']['label'] == 'hygiene'
    assert eligible_weights(profiles, sources=['codebase']) == [('architecture', 0), ('hygiene', 0.3)]


def test_an_invalid_custom_profile_is_refused_by_name_not_skipped(method):
    with pytest.raises(ValueError, match=r"'x'.*lacks context, scope"):
        effective_profiles(method, {'customProfiles': [{'key': 'x', 'source': 'diff'}]})


def test_headless_defaults_to_anthropic_diff_profiles_no_synthesis_stdout_sink(method):
    explore = {**MANIFEST, 'mode': 'medium', 'manifest': 'x.py  +1 -0'}
    p = _plan(method, run_mode='headless', sources=[], available=['anthropic'], manifest=explore)
    assert p['reviewers']
    contexts = {row['key']: row['context'] for row in method.profiles}
    for r in p['reviewers']:
        assert (r['provider'], r['status'], contexts[r['name']]) == ('anthropic', 'pending', 'diff')
    assert (p['run_mode'], p['synthesis'], p['sink']) == ('headless', False, 'stdout')


def test_a_requested_provider_that_is_not_available_is_unavailable_never_substituted(method):
    p = _plan(method, run_mode='headless', forced='diff', available=['deepseek'])
    assert [(r['provider'], r['status']) for r in p['reviewers']] == [('anthropic', 'unavailable')]
    assert 'prompt' not in p['reviewers'][0]


def test_requested_providers_override_the_run_mode_and_the_project_config_sits_between(method):
    cfg = {'providers': {'headless': ['kimi']}}
    from_config = _plan(method, run_mode='headless', config=cfg, forced='diff', available=['kimi'])
    assert from_config['reviewers'][0]['provider'] == 'kimi'
    from_flag = _plan(method, run_mode='headless', config=cfg, requested=['deepseek'], forced='diff',
                      available=['kimi', 'deepseek'])  # fmt: skip
    assert from_flag['reviewers'][0]['provider'] == 'deepseek'


def test_interactive_with_an_explicit_provider_list_keeps_it_and_marks_the_missing_one(method):
    p = _plan(method, requested=['codex', 'claude'], sources=['diff'], available=['claude'])
    assert [(r['provider'], r['status']) for r in p['reviewers']] == [('codex', 'unavailable'), ('claude', 'pending')]


def test_a_call_mode_the_run_mode_cannot_execute_is_unsupported(method):
    big = {**MANIFEST, 'mode': 'agent', 'diff': None, 'manifest': '| file |'}
    p = _plan(method, run_mode='headless', manifest=big, forced='diff', available=['anthropic'])
    assert p['reviewers'][0]['status'] == 'unsupported'


def test_an_unknown_run_mode_is_refused_by_name(method):
    with pytest.raises(ValueError, match='unknown run mode batch'):
        _plan(method, run_mode='batch', forced='diff')


def test_the_plan_names_the_top_confidence_label_a_host_counts_by(method):
    assert _plan(method, forced='diff')['high_confidence'] == method.spec['merge']['confidence'][0]['label']


def test_the_module_reads_a_request_on_stdin_and_prints_the_plan(monkeypatch, capsys):
    request = {**BASE, 'forced': 'diff', 'available': ['anthropic']}
    monkeypatch.setattr('sys.stdin', io.StringIO(json.dumps(request)))
    assert main([*CALLER_ARGS, '--rules', '']) == 0
    plan = json.loads(capsys.readouterr().out)
    assert (plan['run_id'], plan['reviewers'][0]['status']) == ('r', 'pending')


def test_the_module_draws_its_own_randomness_when_the_request_carries_none(monkeypatch, capsys):
    request = {k: v for k, v in BASE.items() if k != 'rands'} | {'sources': ['diff'], 'available': ['anthropic']}
    monkeypatch.setattr('sys.stdin', io.StringIO(json.dumps(request)))
    assert main([*CALLER_ARGS, '--rules', '']) == 0
    assert len(json.loads(capsys.readouterr().out)['reviewers']) == 2


@pytest.mark.parametrize('text', ['not json', '[]', '{"date": "d"}'])
def test_the_module_refuses_a_malformed_request_with_exit_2(monkeypatch, capsys, text):
    monkeypatch.setattr('sys.stdin', io.StringIO(text))
    assert main([*CALLER_ARGS, '--rules', '']) == 2
    out = capsys.readouterr()
    assert out.out == ''
    assert out.err.startswith('refused: ')


# -- The reviewer prompt is paid for on every review: its fixed part (everything but the diff and the manifest)
# has a declared ceiling, the current size plus a small margin, that may only go down.

#: Characters of the largest rendered prompt with an empty diff and manifest.
# Raised 2026-11-20: dev-lab 2adcab2 added ALL-EXTRAS-REFUSED and SCHEDULER-ONLY-FOR-SERVING to the cited registry
# ids (+48 chars, largest 6904). Raised 6950 -> 7000 on 2026-11-22 (user ruling 2026-11-22): dev-lab 77ef8452 added
# four more ids (largest 6999). Raised 7000 -> 7400 on 2026-11-26 (user ruling 2026-11-26: raise now, lower the hard
# ones in the full review): the dev-lab re-render added sixteen registry ids (largest adversarial/huge 7365).
# Raised 7400 -> 7500 on 2026-11-27 under the same ruling: the dev-lab relock added EVIDENCE-OUTLIVES-OUTPUT,
# SHARE-FOLDER-HOLDS-DATA and WORKTREES-DO-NOT-NEST (largest adversarial/huge 7439).
# Raised 7500 -> 7900 on 2026-12-07 (user ruling toolchain D154): the 2026-12-07 dev-lab relock (largest 7870).
# Raised 7900 -> 8000 on 2026-12-19 (user ruling toolchain D256): the dev-lab 4aced279 relock (largest 7960).
PROMPT_BUDGET_CHARS = 8000
#: How far the ceiling may sit above the largest prompt before it must be lowered.
MARGIN_CHARS = 100
EMPTY = {'range': '', 'excludedSummary': '', 'diff': '', 'manifest': ''}


def _fixed_prompts(method, profiles):
    out = {}
    for profile in profiles:
        for mode in method.spec['contexts'][profile['context']]:
            rendered = render_prompt(method, profile, {**EMPTY, 'mode': mode})
            if 'prompt' in rendered:
                out[f'{profile["key"]}/{mode}'] = len(rendered['prompt'])
    return out


def test_every_reviewer_prompt_without_its_diff_fits_the_budget_and_the_budget_is_tight(method):
    prompts = _fixed_prompts(method, method.profiles)
    assert len(prompts) >= 3, 'a scan that renders nothing passes anything'
    assert {k: v for k, v in prompts.items() if v > PROMPT_BUDGET_CHARS} == {}
    largest = max(prompts.values())
    assert PROMPT_BUDGET_CHARS - largest <= MARGIN_CHARS, f'largest is {largest}; lower the ceiling'


def test_planted_a_profile_whose_framing_overflows_the_budget_is_convicted(method):
    planted = {**method.profiles[0], 'key': 'planted', 'framing': 'x' * PROMPT_BUDGET_CHARS}
    assert any(v > PROMPT_BUDGET_CHARS for v in _fixed_prompts(method, [planted]).values())


# THE REQUIREMENTS IN THE BUDGET (D226). The caller's documents are the caller's text: their size is bounded where
# they are declared (dev-lab's ``max_architecture``, 120 kB by default) and they sit in the cached stable prefix, so
# ai-lab cannot shrink them and the ceiling above stays on the METHOD's own text. What ai-lab adds AROUND them -- the
# partial's instructions, one line per requirement, each document's header and fence -- is its own text and has a
# ceiling of its own, measured on a realistic payload: every principle, and five documents sized as the first
# repository declaring them (76,651 bytes, 2026-11-28).
REALISTIC_DOCUMENTS = {
    'AGENTS.md': 9182, 'docs-src/architecture.md': 12939, 'layout.toml': 26485, 'dependencies.toml': 27489,
    'freeze.toml': 556,
}  # fmt: skip
#: Characters the requirements partial adds to a reviewer prompt beyond the documents themselves, for the payload
#: above (2017 measured 2026-11-28). It may only go down.
REQUIREMENTS_OVERHEAD_CHARS = 2100


def _documents(sizes):
    """One document per path, each of its own letter: no document's text is found inside another's."""
    return [
        {'id': f'arch:{path}', 'path': path, 'blob': 'b' * 40, 'text': 'klmnopqrstuvwxyz'[at] * size}
        for at, (path, size) in enumerate(sizes.items())
    ]


def _overheads(method_dir, documents):
    """Per reviewer prompt: characters added by the requirements beyond the documents, or ``None`` when none shown."""
    registry = tuple(rule.id for rule in RULES)
    bare = load_method(method_dir, principles=PRINCIPLES, requirements={}, registry=registry)
    held = load_method(method_dir, principles=PRINCIPLES, registry=registry,
                       requirements={'principles': True, 'architecture': documents})  # fmt: skip
    texts = sum(len(row['text']) for row in documents)
    out = {}
    for profile in bare.profiles:
        for mode in bare.spec['contexts'][profile['context']]:
            without = render_prompt(bare, profile, {**EMPTY, 'mode': mode})
            if 'prompt' not in without:
                continue
            with_ = render_prompt(held, held.profile(profile['key']), {**EMPTY, 'mode': mode})['prompt']
            shown = all(with_.count(row['text']) == 1 for row in documents)
            out[f'{profile["key"]}/{mode}'] = len(with_) - len(without['prompt']) - texts if shown else None
            assert shown or with_ == without['prompt'], 'a prompt that shows no requirement adds nothing'
    return out


def test_the_requirements_add_their_documents_and_a_bounded_overhead_and_the_bound_is_tight(method_dir):
    overheads = _overheads(method_dir, _documents(REALISTIC_DOCUMENTS))
    shown = {key: value for key, value in overheads.items() if value is not None}
    assert len(shown) >= 3, 'a scan that renders nothing passes anything'
    assert set(overheads) - set(shown), 'the explore prompts show no requirement (test_review_run pins why)'
    assert {k: v for k, v in shown.items() if v > REQUIREMENTS_OVERHEAD_CHARS} == {}
    largest = max(shown.values())
    assert REQUIREMENTS_OVERHEAD_CHARS - largest <= MARGIN_CHARS, f'largest is {largest}; lower the ceiling'


def test_planted_a_requirement_whose_header_overflows_the_overhead_is_convicted(method_dir):
    planted = _documents({'a' * REQUIREMENTS_OVERHEAD_CHARS: 10})
    assert any(v > REQUIREMENTS_OVERHEAD_CHARS for v in _overheads(method_dir, planted).values() if v is not None)


def test_report_path_is_regenerable_output_under_the_dated_logs_tree():
    assert report_path('2026-10-20') == 'output/logs/26/10/20/sharp-review/sharp-review.md'


def test_interactive_plan_sinks_a_report_at_the_report_path_never_memory(method):
    p = _plan(method, available=['anthropic'])
    assert (p['sink'], p['report']) == ('report', report_path('2026-10-20'))


def _run_mode_providers(method):
    """Every provider a run mode chooses with no request: the shipped default config and each listed mode."""
    named = {p for one in default_config()['providers'].values() for p in one}
    return named | {p for mode in method.spec['run_modes'].values() if isinstance(mode['providers'], list)
                    for p in mode['providers']}  # fmt: skip


def test_every_shipped_row_a_run_mode_chooses_declares_its_models(method):
    rows = catalogue()
    chosen = sorted(p for p in _run_mode_providers(method) if p in rows)
    assert chosen == ['anthropic']
    assert {p: rows[p].models.get('base') for p in chosen} == {'anthropic': 'claude-sonnet-5-5'}


def test_planted_a_run_mode_provider_without_models_is_refused_naming_the_remedy(method):
    rows = {'anthropic': Provider('anthropic', 'anthropic_messages', 'https://x.test', 'api', anthropic_path='/v1')}
    with pytest.raises(ValueError, match=r'^provider anthropic declares no models; add \[anthropic\.models\] base='):
        _plan(method, forced='diff', available=['anthropic'], rows=rows)
    # A REQUESTED provider is the caller's choice, not a run mode's: it is planned as given.
    assert _plan(method, forced='diff', available=['anthropic'], requested=['anthropic'], rows=rows)['reviewers']
