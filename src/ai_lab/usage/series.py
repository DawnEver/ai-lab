"""The quota observations of one account, kept while the windows they describe are current.

A sample is ``{from, at, windows: {<span>: {used, resetsAt, windowMs}}}`` (epoch ms, ``used`` in %): its values
were first seen at ``from`` and last seen at ``at``. An unchanged reading only moves ``at``, so the file grows
with change, not with time, and a rise between two samples happened between the last sight of the old value
and the first sight of the new one. The last sample is the current quota. A sample whose every window has
reset is history and is dropped on the next write: retention is the windows' own length.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Final

__all__ = ['HOUR_MS', 'burn', 'read_series', 'record_sample']

#: An unchanged reading refreshes ``at`` at most this often: freshness, not a heartbeat log.
_REFRESH_MS: Final = 60_000
#: Two readings of one window can disagree on its reset by a little; a new window moves it by hours.
_SAME_RESET_MS: Final = 15 * 60_000
#: One hour in milliseconds, the unit every window and rate here is measured in.
HOUR_MS: Final = 3_600_000


def _values(windows: dict) -> list:
    return [[k, w.get('used'), w.get('resetsAt')] for k, w in windows.items()]


def _current(sample: dict, now: float) -> bool:
    return any(w.get('resetsAt', 0) > now for w in sample.get('windows', {}).values())


def read_series(file: Path) -> list[dict]:
    """Every sample in *file*, oldest first; a missing file is empty and an unreadable line is skipped."""
    try:
        text = file.read_text(encoding='utf-8')
    except OSError:
        return []
    out = []
    for line in text.splitlines():
        try:
            sample = json.loads(line)
        except ValueError:
            continue
        timed = isinstance(sample, dict) and isinstance(sample.get('at'), int | float) and sample['at'] > 0
        if timed and isinstance(sample.get('windows'), dict):
            out.append(sample)
    return out


def record_sample(file: Path, windows: dict, now: float) -> bool:
    """Record *windows* observed at *now* (epoch ms); whether the file was written.

    A reading may carry only some windows; one it omits has not reset, so it keeps its last value.
    """
    if not windows:
        return False
    series = [s for s in read_series(file) if s['at'] <= now and _current(s, now)]
    last = series[-1] if series else None
    kept = {k: w for k, w in (last or {}).get('windows', {}).items() if k not in windows and w['resetsAt'] > now}
    windows = {**kept, **windows}
    if last and _values(last['windows']) == _values(windows):
        if now - last['at'] < _REFRESH_MS:
            return False
        last['at'] = now
    else:
        series.append({'from': now, 'at': now, 'windows': windows})
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_name(f'{file.name}.{os.getpid()}.tmp')
    try:
        tmp.write_text(''.join(json.dumps(s) + '\n' for s in series), encoding='utf-8')
        tmp.replace(file)
    finally:
        tmp.unlink(missing_ok=True)
    return True


def burn(series: list[dict], span: str, *, now: float, cells: int, seen_until: float | None = None) -> dict | None:
    """Where window *span*'s current quota went, or ``None`` when no sample holds the window.

    ``cells``: equal slices from the window's opening to its reset, each the % spent in it relative to an even
    spend (1 = on pace); ``None`` for a slice not yet reached, ``-1`` for a past slice never observed.
    ``now``: % per hour over the last observed cell (``None`` when the series is stale). A rise between two
    samples is spread evenly over the time it could have happened in; the first sample's use from the
    window's opening. Observation stops at *seen_until* (*now* while fresh, else the last sample).
    """
    seen_until = now if seen_until is None else seen_until
    holding = [s for s in series if span in s['windows']]
    if not holding:
        return None
    reset, window_ms = holding[-1]['windows'][span]['resetsAt'], holding[-1]['windows'][span]['windowMs']
    start = reset - window_ms
    segments: list[tuple[float, float, float]] = []
    prev_at, prev_used = start, 0.0
    for s in holding:
        if abs(s['windows'][span]['resetsAt'] - reset) > _SAME_RESET_MS:
            continue
        used = s['windows'][span]['used']
        if used - prev_used > 0:
            segments.append((max(start, prev_at), max(start, prev_at, s['from']), used - prev_used))
        prev_at, prev_used = s['at'], max(used, prev_used)

    def spent(a: float, b: float) -> float:
        total = 0.0
        for t0, t1, mass in segments:
            if t1 > t0:
                total += mass * max(0.0, min(b, t1) - max(a, t0)) / (t1 - t0)
            elif a <= t0 < b:
                total += mass
        return total

    cell_ms, even = window_ms / cells, 100 / cells
    known = min(seen_until, now)
    levels: list[float | None] = []
    for i in range(cells):
        a = start + i * cell_ms
        seen = min(a + cell_ms, known) - a
        levels.append(None if a >= now else spent(a, a + cell_ms) / (even * seen / cell_ms) if seen > 0 else -1)
    recent = min(cell_ms, known - start)
    # A stale series cannot say how fast the quota goes now.
    rate = spent(known - recent, known + 1) * HOUR_MS / recent if recent > 0 and known >= now else None
    return {'cells': levels, 'now': rate}
