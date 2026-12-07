"""Quota windows: each source's payload read into ``{<span>: {used, resetsAt, windowMs}}``, and a window's view now.

Spans are labeled by their length (``5h``, ``7d``); times are epoch ms; ``used`` is % of the window, 0..100.
The sources, each a measured contract:

- Claude: the statusLine payload's ``rate_limits`` (``{five_hour, seven_day: {used_percentage, resets_at}}``).
- Codex: the app-server's ``account/rateLimits`` snapshot (``{primary, secondary: {usedPercent, resetsAt,
  windowDurationMins}}``).
- Antigravity (agy): ``agy -p /quota --output-format json`` (``command.data.groups[*].buckets[*]``) or its
  statusLine ``quota`` map; one POOL per model family, each with its windows.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import datetime
from typing import Final

from ai_lab.usage.series import HOUR_MS, burn

__all__ = [
    'agy_pools',
    'agy_tier',
    'claude_windows',
    'codex_windows',
    'project',
    'span_label',
    'window_view',
    'windows_now',
]

_CLAUDE_WINDOWS: Final = {'five_hour': 5 * HOUR_MS, 'seven_day': 168 * HOUR_MS}
#: Too early in a window the average pace is noise; nothing is projected from it.
_MIN_ELAPSED_FRACTION: Final = 0.1
_AGY_POOL: Final = re.compile(r'^[a-z0-9][a-z0-9._-]{0,39}$', re.IGNORECASE)
_AGY_SPANS: Final = {'daily': 24 * HOUR_MS, 'day': 24 * HOUR_MS, 'weekly': 168 * HOUR_MS, 'week': 168 * HOUR_MS}
#: agy's internal slug for its "Claude and GPT models" pool, named for what it holds.
_AGY_POOL_LABELS: Final = {'3p': 'claude-gpt'}
#: A reset time below this is in epoch seconds, else epoch ms.
_EPOCH_MS_FLOOR: Final = 1e12
_SPAN: Final = r'(?:(\d{1,3})\s*([hd])|(daily|day|weekly|week))'


def _pct(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return min(100.0, max(0.0, float(value)))


def span_label(window_ms: float) -> str:
    """A window's label from its length: ``5h``, ``7d``."""
    return f'{round(window_ms / HOUR_MS)}h' if window_ms < 24 * HOUR_MS else f'{round(window_ms / (24 * HOUR_MS))}d'


def claude_windows(rate_limits: object) -> dict:
    """The statusLine ``rate_limits`` as windows; ``{}`` when it holds none."""
    out = {}
    for name, window_ms in _CLAUDE_WINDOWS.items():
        w = rate_limits.get(name) if isinstance(rate_limits, Mapping) else None
        used = _pct(w.get('used_percentage')) if isinstance(w, Mapping) else None
        if used is not None and isinstance(w.get('resets_at'), int | float) and w['resets_at'] > 0:
            out[span_label(window_ms)] = {'used': used, 'resetsAt': w['resets_at'] * 1000, 'windowMs': window_ms}
    return out


def codex_windows(limits: object) -> dict:
    """Codex ``account/rateLimits`` (``{primary, secondary}``) as windows."""
    out = {}
    for name in ('primary', 'secondary'):
        w = limits.get(name) if isinstance(limits, Mapping) else None
        if not isinstance(w, Mapping):
            continue
        minutes, used, reset = w.get('windowDurationMins'), _pct(w.get('usedPercent')), w.get('resetsAt')
        numbers = isinstance(minutes, int | float) and isinstance(reset, int | float)
        if numbers and minutes > 0 and used is not None and reset > 0:
            out[span_label(minutes * 60_000)] = {'used': used, 'resetsAt': reset * 1000, 'windowMs': minutes * 60_000}
    return out


def _span_ms(count: str | None, unit: str | None, word: str | None) -> int:
    if count:
        return int(count) * (HOUR_MS if unit.lower() == 'h' else 24 * HOUR_MS)
    return _AGY_SPANS[word.lower()]


def _pool(raw: str) -> str:
    raw = (raw or 'agy').lower()
    return _AGY_POOL_LABELS.get(raw, raw)


def agy_tier(name: object, window: object = None) -> tuple[str, int] | None:
    """A quota bucket id (and its explicit window, if given) as ``(pool, window_ms)``; ``None`` naming no span.

    ``gemini-5h`` -> ``('gemini', 5h)``, ``3p-weekly`` -> ``('claude-gpt', 7d)``.
    """
    raw = str(name or '').strip()
    if window and (m := re.fullmatch(_SPAN, str(window).strip(), re.IGNORECASE)):
        pool = _pool(re.sub(rf'[-_ ]{_SPAN}$', '', raw, flags=re.IGNORECASE))
        if _AGY_POOL.match(pool):
            return pool, _span_ms(*m.groups())
    m = re.fullmatch(rf'(.*?)[-_ ]?{_SPAN}', raw, re.IGNORECASE)
    if not m:
        return None
    pool = _pool(m.group(1))
    return (pool, _span_ms(*m.groups()[1:])) if _AGY_POOL.match(pool) else None


def _reset_ms(bucket: Mapping, now: float) -> float | None:
    reset = bucket.get('reset_time')
    if isinstance(reset, str) and reset.strip():
        try:
            return datetime.fromisoformat(reset.strip()).timestamp() * 1000
        except ValueError:
            pass
    if isinstance(reset, int | float) and not isinstance(reset, bool) and reset > 0:
        return reset * 1000 if reset < _EPOCH_MS_FLOOR else float(reset)
    seconds = bucket.get('reset_in_seconds')
    if isinstance(seconds, int | float) and not isinstance(seconds, bool) and seconds >= 0:
        return now + seconds * 1000
    return None


def agy_pools(payload: object, now: float) -> dict:
    """Antigravity's quota (its ``/quota`` probe or its statusLine) as ``{<pool>: {<span>: window}}``."""
    if not isinstance(payload, Mapping):
        return {}
    groups = ((payload.get('command') or {}).get('data') or {}).get('groups') if isinstance(
        payload.get('command'), Mapping) else None  # fmt: skip
    if isinstance(groups, list):
        entries = [(b.get('id', ''), b, b.get('window')) for g in groups if isinstance(g, Mapping)
                   for b in g.get('buckets') or [] if isinstance(b, Mapping)]  # fmt: skip
    else:
        quota = payload.get('quota') if isinstance(payload.get('quota'), Mapping) else payload
        entries = [(k, v, v.get('window')) for k, v in quota.items() if isinstance(v, Mapping)]
    pools: dict[str, dict] = {}
    for bucket_id, bucket, window in entries:
        reset = _reset_ms(bucket, now)
        remaining = bucket.get('remaining_fraction')
        used = _pct((1 - remaining) * 100) if _pct(remaining) is not None else _pct(bucket.get('used_percentage'))
        tier = agy_tier(bucket_id, window)
        if reset and used is not None and tier:
            pools.setdefault(tier[0], {})[span_label(tier[1])] = {'used': used, 'resetsAt': reset, 'windowMs': tier[1]}
    return pools


def window_view(window: Mapping, at: float) -> dict | None:
    """One window as observed at *at*: ``perHour`` is the average % per hour since it opened (``None`` too early)."""
    used, reset, window_ms = _pct(window.get('used')), window.get('resetsAt', 0), window.get('windowMs', 0)
    if used is None or not reset > at or not window_ms > 0:
        return None
    elapsed = window_ms - (reset - at)
    early = elapsed < window_ms * _MIN_ELAPSED_FRACTION
    per_hour = None if early else used / elapsed * HOUR_MS
    return {'used': used, 'resetsAt': reset, 'windowMs': window_ms, 'perHour': per_hour}


def project(view: Mapping, *, recent: float | None, now: float, fresh: bool) -> dict | None:
    """The one forecast of a window: where its use goes at its current speed.

    Speed is the last observed trend cell's (*recent*, % per hour), else the average since the window opened.
    None from a stale reading, too early in the window, or for an exhausted one. ``atReset`` may exceed 100;
    ``eta`` is when it reaches 100 % (``None``: never); ``short`` is that before the reset.
    """
    if not fresh or view['used'] >= 100 or view['perHour'] is None or not view['resetsAt'] > now:  # noqa: PLR2004
        return None
    rate = view['perHour'] if recent is None else recent
    eta = now + (100 - view['used']) / rate * HOUR_MS if rate > 0 else None
    at_reset = view['used'] + rate * (view['resetsAt'] - now) / HOUR_MS
    return {'atReset': at_reset, 'eta': eta, 'short': eta is not None and eta < view['resetsAt']}


def _cells(window_ms: float) -> int:
    """About as fine as a phone shows: 5h -> 10 cells of 30 min, 7d -> 14 of 12 h."""
    return max(1, round(window_ms / (30 * 60_000 if window_ms <= 24 * HOUR_MS else 12 * HOUR_MS)))


def windows_now(series: list[dict], *, now: float, stale_ms: float) -> tuple[float | None, list[dict]]:
    """A series' last reading as ``(at, windows)``, each window with its trend cells and forecast, shortest first.

    A passed reset is a new window not yet started: no use, no reset time. A fresh reading is the model's
    clock (trend and forecast move with a new reading, not with the time); a stale one is observed up to its
    last sample and only its not-yet-reached cells advance.
    """
    last = series[-1] if series else None
    if last is None:
        return None, []
    at, fresh = last['at'], now - last['at'] <= stale_ms
    out = []
    views = {k: v for k, w in last['windows'].items() if (v := window_view(w, at))}
    for k, v in sorted(views.items(), key=lambda kv: kv[1]['windowMs']):
        if v['resetsAt'] <= now:
            out.append({'k': k, 'used': 0, 'resetsAt': None, 'windowMs': v['windowMs'], 'cells': [], 'forecast': None})
            continue
        b = burn(series, k, now=at if fresh else now, cells=_cells(v['windowMs']), seen_until=at)
        p = project(v, recent=b and b['now'], now=at, fresh=fresh)
        out.append({'k': k, 'used': v['used'], 'resetsAt': v['resetsAt'], 'windowMs': v['windowMs'],
                    'cells': b['cells'] if b else [], 'forecast': p})  # fmt: skip
    return (at if views else None), out
