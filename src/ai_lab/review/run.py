"""The headless run mode: plan the reviewers, render each prompt for the change's tier, let each explore, merge.

A reviewer is given its tier's brief (:func:`ai_lab.review.explore.brief`: the whole diff when small, the map when
medium, the directory map and the commit messages when huge); each turn it answers with ``findings`` or with
``requests`` the caller's *explore* answers, for at most ``turns`` turns, the last of which must answer.

``method.toml``'s ``run_modes.headless`` is the capability: its providers (the shipped default config's, else
overridable), the contexts
and call modes it can execute, its per-provider models. A reviewer is ``skipped`` when its context has
nothing to review, ``unavailable`` when its provider is not in the available set (never substituted),
``unsupported`` when the run mode cannot make its call; a failed call's ``kind`` is its status and its
``error`` text (which never carries a key) is the reviewer's ``error``.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Final

from ai_lab.batch import NotYet
from ai_lab.review.explore import REQUESTS, TURNS
from ai_lab.review.method import REVIEW_TASK, Method, configured_providers
from ai_lab.review.rules import merge, pick, prompt_parts

__all__ = ['LENSES', 'explored', 'run']


#: The system turn of every review call. The rendered prompt (the profile's brief plus the change map) is the
#: CONTEXT -- the user turn -- because a wire builds its user message from the context, and an empty one
#: is refused (Anthropic: ``user messages must have non-empty content``).
_INSTRUCTIONS = 'Review the change the user turn describes; respond with the findings object the schema declares.'


#: How many reviewers each lens plans, from the method's own count and the eligible profiles: ``strict``
#: every eligible profile, ``standard`` the method's count, ``light`` one.
LENSES: Final[Mapping[str, Callable[[int, int], int]]] = {
    'strict': lambda _count, eligible: eligible,
    'standard': lambda count, _eligible: count,
    'light': lambda _count, _eligible: 1,
}


def _plan(method: Method, mode: Mapping, rng: random.Random, lens: str) -> list[str]:
    if lens not in LENSES:
        msg = f'unknown lens {lens!r}: one of {sorted(LENSES)}'
        raise ValueError(msg)
    spec = method.spec['pick']
    weights = [(p['key'], p['weight']) for p in method.profiles if p['context'] in mode['contexts']]
    count = LENSES[lens](spec['count'], sum(1 for _, weight in weights if weight > 0))
    chosen = pick(method, weights, count, [rng.random() for _ in range(count)])
    if spec['assignment'] == 'shuffled':
        rng.shuffle(chosen)
    return chosen


def _schema(method: Method, *, judged: bool) -> dict:
    """A reviewer's answer: its findings and, when its prompt showed the requirements (*judged*), one verdict each.

    *judged* is :func:`~ai_lab.review.rules.prompt_parts`' ``judges_requirements``: a reviewer is never required to
    judge requirements it was not shown.
    """
    item = {k: v for k, v in method.finding_schema.items() if k not in {'$schema', 'title'}}
    properties: dict = {'findings': {'type': 'array', 'items': item}}
    if not judged:
        return {'type': 'object', 'required': ['findings'], 'properties': properties}
    verdict = {
        'type': 'object',
        'required': ['id', 'verdict', 'cites', 'evidence'],
        'properties': {
            'id': {'enum': [row['id'] for row in method.requirements]},
            'verdict': {'enum': list(method.spec['merge']['requirements']['reply_verdicts'])},
            'cites': {'type': 'array', 'items': {'type': 'string'}},
            'evidence': {'type': 'string'},
        },
    }
    properties['requirements'] = {'type': 'array', 'items': verdict}
    return {'type': 'object', 'required': ['findings', 'requirements'], 'properties': properties}


def _asking(schema: Mapping) -> dict:
    """A turn that may ask: the answer's properties or ``requests`` (:data:`REQUESTS`), none required."""
    asks = {
        kind: {'type': 'array', 'items': {'type': 'string'}, 'description': what} for kind, what in REQUESTS.items()
    }
    requests = {'type': 'object', 'properties': asks}
    return {'type': 'object', 'properties': {**schema['properties'], 'requests': requests}}


def explored(call: Callable[[Mapping], Mapping], request: Mapping, prompt: Sequence[str],
             explore: Callable[[Mapping], str], turns: int) -> Mapping:  # fmt: skip
    """The reply that ends one exploration: its answer, a failure, or the last turn's answer (``request['schema']``).

    *prompt* is the first turn's parts, the stable prefix first (:func:`ai_lab.review.rules.prompt_parts`): each is
    its own context block, so the wire's breakpoint on the first block caches what every reviewer shares.
    """
    context = [{'kind': 'text', 'text': part} for part in prompt]
    for turn in range(1, turns + 1):
        last = turn == turns
        schema = request['schema'] if last else _asking(request['schema'])
        reply = call({**request, 'context': list(context), 'schema': schema})
        result = reply['result'] if reply['ok'] else None
        asked = result.get('requests') if isinstance(result, dict) else None
        if last or not asked:
            return reply
        left = turns - turn
        close = 'the next turn is the LAST: answer' if left == 1 else f'{left} turn(s) left'
        said = f'Turn {turn}: you asked {json.dumps(asked, ensure_ascii=False)}\n{explore(asked)}\n({close}.)'
        context.append({'kind': 'text', 'text': said})
    return reply


def _result(name: str, reply: Mapping) -> dict:
    if reply['ok']:
        answered = reply['result'] or {}
        return {'name': name, 'findings': answered.get('findings'), 'requirements': answered.get('requirements')}
    return {'name': name, 'error_kind': reply['kind'], 'error': reply['error']}


def run(
    method: Method,
    *,
    range_: str,
    brief: Mapping[str, str],
    explore: Callable[[Mapping], str],
    model: str,
    providers: Sequence[str] | None,
    available: Collection[str],
    call: Callable[[Mapping], Mapping],
    rng: random.Random,
    lens: str = 'standard',
    defaults: Mapping | None = None,
    disposed: Mapping[str, str] | None = None,
    turns: int = TURNS,
) -> dict:
    """The findings JSON of one headless review of the change *range_* names, *brief* its tier's manifest fields.

    *explore* answers a turn's requests (:func:`ai_lab.review.explore.serve`); each reviewer has *turns* turns.

    *call* is ``ai_lab.call.answer`` (or a stand-in): one request dict in, one classified reply out. A batched
    *call* (:mod:`ai_lab.batch`) raises :class:`~ai_lab.batch.NotYet` for a reply not returned yet: every reviewer is
    still asked, so all of them join one batch, and the run raises it once they have.
    *model* serves every provider the run mode's ``models`` does not name. *lens* sets how many reviewers
    are planned (:data:`LENSES`); an unknown one is refused. An id in *disposed* is not re-raised (``merge``).
    """
    mode = method.spec['run_modes']['headless']
    providers = list(providers or configured_providers({}, 'headless', defaults) or mode['providers'])
    manifest = {**brief, 'range': range_, 'excludedSummary': '', 'turns': turns}
    keys = _plan(method, mode, rng, lens)
    reviewers, results, waiting = [], [], False
    for i, key in enumerate(keys):
        provider = providers[i % len(providers)]
        rendered = prompt_parts(method, method.profile(key), manifest)
        if 'status' in rendered:
            status = rendered['status']
        elif provider not in available:
            status = 'unavailable'
        elif rendered['call_mode'] not in mode['call_modes']:
            status = 'unsupported'
        else:
            status = 'pending'
        reviewers.append({'name': key, 'provider': provider, 'status': status})
        if status != 'pending':
            continue
        request = {
            'verb': 'respond', 'provider': provider, 'model': mode['models'].get(provider, model),
            'task': REVIEW_TASK, 'instructions': _INSTRUCTIONS, 'tag': key,
            'schema': _schema(method, judged=rendered['judges_requirements']),
        }  # fmt: skip
        try:
            results.append(_result(key, explored(call, request, rendered['parts'], explore, turns)))
        except NotYet:
            waiting = True
    if waiting:
        raise NotYet
    return merge(method, range_=range_, profiles=keys, reviewers=reviewers, results=results, disposed=disposed)
