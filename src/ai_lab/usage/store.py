"""The one usage store: a quota series per account, beside the identity it belongs to.

Each account is two files named by a hash of its key (no email in a file name): ``<h>.jsonl``, its series
(:mod:`ai_lab.usage.series`), and ``<h>.json``, its identity ``{key, source, account, pool, dirs}`` -- the
login it is, the pool (agy) and every local dir (a Claude config dir, a Codex home) that recorded it, so a
reader finds a dir's account without deriving its key. The key is the one spelling every consumer stores:
``claude:<email>|<org>``, ``codex:<email>``, ``agy:<email>|<pool>``, ``api:<provider>:<label>``.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path

from lab_commons.paths import output_root

from ai_lab.hostenv import APP
from ai_lab.usage.series import read_series, record_sample

__all__ = [
    'account_key',
    'default_store',
    'identities',
    'observe',
    'series_of',
]


def default_store() -> Path:
    """Where the store lives: ai-lab's output root (``$AI_LAB_HOME/output`` when set, else the user cache)."""
    return output_root(APP) / 'usage'


def account_key(source: str, account: Mapping | None, *, fallback: str, pool: str | None = None) -> str:
    """The account's one key: by its login (email, and the org for Claude), else *fallback* (no login known)."""
    who = str((account or {}).get('email') or fallback).lower()
    if source == 'claude':
        org = (account or {}).get('orgUuid') or (account or {}).get('org') or ''
        return f'claude:{who}|{org}'
    return f'{source}:{who}' + (f'|{pool}' if pool else '')


def _stem(store: Path, key: str) -> Path:
    return store / hashlib.sha256(key.encode('utf-8')).hexdigest()[:16]


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    try:
        tmp.write_text(json.dumps(value), encoding='utf-8')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def observe(store: Path, identity: dict, windows: dict, now: float) -> bool:
    """Record *windows* for the account *identity* names, adding its dirs to the stored identity."""
    stem = _stem(store, identity['key'])
    held = _read_identity(stem.with_suffix('.json')) or {}
    dirs = sorted({*held.get('dirs', []), *identity.get('dirs', [])})
    merged = {**identity, 'account': identity.get('account') or held.get('account'), 'dirs': dirs}
    if merged != held:
        _write_json(stem.with_suffix('.json'), merged)
    return record_sample(stem.with_suffix('.jsonl'), windows, now)


def _read_identity(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) and isinstance(value.get('key'), str) else None


def identities(store: Path) -> Iterator[dict]:
    """Every stored identity, in key order."""
    found = [i for p in (store.glob('*.json') if store.is_dir() else []) if (i := _read_identity(p))]
    yield from sorted(found, key=lambda i: i['key'])


def series_of(store: Path, key: str) -> list[dict]:
    """The series of the account *key*."""
    return read_series(_stem(store, key).with_suffix('.jsonl'))
