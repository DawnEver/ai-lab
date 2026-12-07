"""``python -m ai_lab.usage``: every harness's and provider's quota and balance, as one record per account.

- ``read [--json]``: the records now. A quota record ``{key, source, kind: 'quota', account, pool, dirs, at,
  windows: [{k, used, resetsAt, windowMs, cells, forecast}], problems}``; a balance record ``{key, source,
  provider, label, kind: 'balance', balances: [{currency, amount}]}``; a read that failed is ``kind: 'error'``
  with ``error: {cause, door}``. Claude records are per config dir (``--claude-dir LABEL=PATH``), Codex and agy
  ones per recorded login, balances per ``--balance provider[:label[:key username]]``.
- ``record <claude|codex|agy> [--dir PATH]``: record one payload read from stdin -- a Claude statusLine (its
  ``rate_limits``; ``--dir``: its config dir), a Codex ``{account, rateLimits}`` (``--dir``: its home), an agy
  statusLine or ``/quota`` output. ``--dry-run`` only parses; ``--json`` prints the windows read.
- ``probe agy``: run agy's zero-token ``/quota`` probe and record it; its failure is shown on the agy records.

Token use per turn is not here: no quota source reports it (the harness transcripts do).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

from ai_lab.agents import AgentNotFound, locate
from ai_lab.usage import store
from ai_lab.usage.balances import BalanceEntry, parse_entry, read_balance
from ai_lab.usage.harnesses import AGY_DIR, agy_email, claude_account, probe_agy
from ai_lab.usage.quota import agy_pools, claude_windows, codex_windows, windows_now

__all__ = ['main', 'read_records', 'record_payload']

#: A reading older than this is a floor on use and is never projected from.
_STALE_MS: Final = 15 * 60_000
#: A ``record`` runs detached from a statusLine that exits at once, so nothing reaps it: past this wall it ends
#: itself rather than linger (a stdin whose writer never closes, a hung store) holding its cwd's directory.
RECORD_WALL_S: Final = 30.0
_PROBE_FILE: Final = 'agy-probe.json'
_SOURCES: Final = ('claude', 'codex', 'agy')


def _now() -> float:
    return time.time() * 1000


def _quota(key: str, source: str, account: dict | None, series: list[dict], *, now: float, stale_ms: float,
           pool: str | None = None, dirs: Sequence[str] = ()) -> dict:  # fmt: skip
    at, windows = windows_now(series, now=now, stale_ms=stale_ms)
    return {'key': key, 'source': source, 'kind': 'quota', 'account': account, 'pool': pool, 'dirs': list(dirs),
            'at': at, 'windows': windows, 'problems': []}  # fmt: skip


def _probe_problem(root: Path) -> dict | None:
    try:
        return json.loads((root / _PROBE_FILE).read_text(encoding='utf-8')).get('error')
    except (OSError, ValueError, AttributeError):
        return None


def read_records(
    root: Path, *, now: float, machine: str = 'host', claude_dirs: Sequence[tuple[str, Path]] = (),
    agy_dir: Path = AGY_DIR, balances: Sequence[BalanceEntry] = (), stale_ms: float = _STALE_MS,
    home: Path | None = None, read_one: object = read_balance,
) -> list[dict]:  # fmt: skip
    """Every record now: each Claude dir, each current Codex login, the agy login's pools, each balance."""
    out = []
    for label, path in claude_dirs:
        account = claude_account(path, home)
        key = store.account_key('claude', account, fallback=f'{machine}/{label}')
        out.append({**_quota(key, 'claude', account, store.series_of(root, key), now=now, stale_ms=stale_ms,
                             dirs=[str(path)]), 'label': label})  # fmt: skip
    held = list(store.identities(root))
    for i in (i for i in held if i.get('source') == 'codex'):
        q = _quota(i['key'], 'codex', i.get('account'), store.series_of(root, i['key']), now=now, stale_ms=stale_ms,
                   dirs=i.get('dirs', []))  # fmt: skip
        if q['at'] is not None:
            out.append(q)
    out += _agy(root, held, now=now, stale_ms=stale_ms, agy_dir=agy_dir)
    out += [read_one(e, now=now) for e in balances]  # type: ignore[operator]
    return out


def _agy(root: Path, held: list[dict], *, now: float, stale_ms: float, agy_dir: Path) -> list[dict]:
    """The current agy login's pools, freshest first; the login alone (no windows) before its first sample."""
    pools = [i for i in held if i.get('source') == 'agy']
    newest = sorted(pools, key=lambda i: -(store.series_of(root, i['key']) or [{'at': 0}])[-1]['at'])
    email = agy_email(agy_dir) or next(
        (i['account']['email'] for i in newest if (i.get('account') or {}).get('email')), None
    )
    if email is None:
        return []
    problem = _probe_problem(root)
    mine = [i for i in pools if str((i.get('account') or {}).get('email', '')).lower() == email.lower()]
    out = [q for i in mine if (q := _quota(i['key'], 'agy', i['account'], store.series_of(root, i['key']), now=now,
                                           stale_ms=stale_ms, pool=i.get('pool')))['at'] is not None]  # fmt: skip
    out.sort(key=lambda q: (-q['at'], q['pool'] or ''))
    if not out:
        out = [_quota(store.account_key('agy', {'email': email}, fallback=''), 'agy', {'email': email}, [],
                      now=now, stale_ms=stale_ms)]  # fmt: skip
    for q in out:
        q['problems'] = [problem] if problem else []
    return out


def record_payload(source: str, payload: object, root: Path, *, now: float, path: Path | None = None,
           agy_dir: Path = AGY_DIR, dry_run: bool = False) -> dict:  # fmt: skip
    """Record one *source* payload; the windows read, by pool for agy."""
    payload = payload if isinstance(payload, dict) else {}
    if source == 'agy':
        pools = agy_pools(payload, now)
        email = payload.get('email') if '@' in str(payload.get('email', '')) else agy_email(agy_dir)
        if not dry_run and email:
            for pool, windows in pools.items():
                key = store.account_key('agy', {'email': email}, fallback='', pool=pool)
                ident = {'key': key, 'source': 'agy', 'account': {'email': email.strip()}, 'pool': pool, 'dirs': []}
                store.observe(root, ident, windows, now)
        return pools
    if source == 'claude':
        windows, account = claude_windows(payload.get('rate_limits')), claude_account(path) if path else None
        key = store.account_key('claude', account, fallback='') if account else None
    else:
        windows, account = codex_windows(payload.get('rateLimits')), payload.get('account') or None
        home = hashlib.sha256(str(path).encode('utf-8')).hexdigest()[:8]
        key = store.account_key('codex', account, fallback=f'home-{home}')
    if not dry_run and key and windows:
        ident = {'key': key, 'source': source, 'account': account, 'pool': None, 'dirs': [str(path)] if path else []}
        store.observe(root, ident, windows, now)
    return windows


def _probe(root: Path, *, now: float, agy_dir: Path) -> dict:
    try:
        result = probe_agy(locate('agy'))
    except AgentNotFound as error:
        result = {
            'error': {'cause': f'{error}; so its quota goes stale', 'door': 'install agy, or put its bin dir on PATH'}
        }
    if 'error' not in result:
        result = record_payload('agy', result, root, now=now, agy_dir=agy_dir)
    (root / _PROBE_FILE).parent.mkdir(parents=True, exist_ok=True)
    (root / _PROBE_FILE).write_text(json.dumps({'at': now, 'error': result.get('error')}), encoding='utf-8')
    return result


def _labeled(spec: str) -> tuple[str, Path]:
    label, sep, path = spec.partition('=')
    if not sep or not label or not path:
        msg = f'{spec!r}: the form is LABEL=PATH'
        raise argparse.ArgumentTypeError(msg)
    return label, Path(path)


def _exit_after(seconds: float, *, exit_fn: Callable[[int], object] = os._exit) -> threading.Timer:
    """End the process (code 124) once *seconds* pass; a daemon timer, so a prompt exit never waits for it."""
    timer = threading.Timer(seconds, exit_fn, args=(124,))
    timer.daemon = True
    timer.start()
    return timer


def main(argv: Sequence[str] | None = None) -> int:
    """Run one verb; see the module doc."""
    parser = argparse.ArgumentParser(prog='python -m ai_lab.usage', description=__doc__.split('\n', 1)[0])
    parser.add_argument('--store', type=Path, default=None, help='the store dir (default: ai-lab output root)')
    verbs = parser.add_subparsers(dest='verb', required=True)
    r = verbs.add_parser('read', help='every account record now')
    r.add_argument('--json', action='store_true', help='one JSON document {at, records}')
    r.add_argument('--machine', default='host', help='names a login-less Claude dir in its key')
    r.add_argument('--claude-dir', type=_labeled, action='append', default=[], metavar='LABEL=PATH')
    r.add_argument('--agy-dir', type=Path, default=AGY_DIR)
    r.add_argument('--balance', type=parse_entry, action='append', default=[], metavar='PROVIDER[:LABEL[:USER]]')
    r.add_argument('--stale-ms', type=float, default=_STALE_MS, help='older readings are never projected from')
    c = verbs.add_parser('record', help='record one payload from stdin')
    c.add_argument('source', choices=_SOURCES)
    c.add_argument('--dir', type=Path, default=None, help='the Claude config dir or Codex home it came from')
    c.add_argument('--agy-dir', type=Path, default=AGY_DIR)
    c.add_argument('--dry-run', action='store_true', help='parse only')
    c.add_argument('--json', action='store_true', help='print the windows read')
    p = verbs.add_parser('probe', help="run a harness's quota probe and record it")
    p.add_argument('source', choices=('agy',))
    p.add_argument('--agy-dir', type=Path, default=AGY_DIR)
    args = parser.parse_args(argv)
    root, now = args.store or store.default_store(), _now()
    if args.verb == 'read':
        records = read_records(root, now=now, machine=args.machine, claude_dirs=args.claude_dir, agy_dir=args.agy_dir,
                       balances=args.balance, stale_ms=args.stale_ms)  # fmt: skip
        if args.json:
            sys.stdout.write(json.dumps({'at': now, 'records': records}) + '\n')
        for rec in [] if args.json else records:
            shown = rec.get('error') or rec.get('balances') or [f'{w["k"]} {w["used"]:.0f}%' for w in rec['windows']]
            sys.stdout.write(f'{rec["key"]:48} {rec["kind"]:8} {shown}\n')
        return 0
    if args.verb == 'record':
        _exit_after(RECORD_WALL_S)
        try:
            payload = json.loads(sys.stdin.read() or 'null')
        except ValueError:
            payload = None
        got = record_payload(
            args.source, payload, root, now=now, path=args.dir, agy_dir=args.agy_dir, dry_run=args.dry_run
        )
        if args.json:
            sys.stdout.write(json.dumps(got) + '\n')
        return 0
    result = _probe(root, now=now, agy_dir=args.agy_dir)
    sys.stdout.write(json.dumps(result) + '\n')
    return 1 if 'error' in result else 0


if __name__ == '__main__':
    raise SystemExit(main())
