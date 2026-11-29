"""API platform balances: one reader per provider that exposes its balance to an API key.

A balance account is a provider plus the credential it is read with (``provider[:label[:key username]]``); its
key, ``api:<provider>:<label|default>``, is the same on every host whatever key the host holds. The key is the
provider's ``session`` task key in the git credential store, under the catalogue row's host. A provider with
no reader below is UNSUPPORTED BY NAME: the catalogue (``providers.toml``) is the list, never a copy here.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Final, NamedTuple

from lab_commons.credentials import NoCredential, credential_for, key_username

from ai_lab import transport
from ai_lab.client import Provider, catalogue, login_command
from ai_lab.errors import ProviderError, Unsupported

__all__ = ['BALANCE_READERS', 'BalanceEntry', 'parse_entry', 'read_balance']

#: The task whose key a balance is read with: the key the harness sessions spend.
_SESSION_TASK: Final = 'session'
#: A hung request must not stall every later refresh.
_TIMEOUT_S: Final = 15.0


class BalanceEntry(NamedTuple):
    """One configured balance account."""

    provider: str
    label: str | None = None
    key_username: str | None = None

    @property
    def key(self) -> str:
        """The account's key, the same on every host."""
        return f'api:{self.provider}:{self.label or "default"}'


def parse_entry(spec: str) -> BalanceEntry:
    """``provider[:label[:key username]]``; an empty part is unset."""
    provider, label, username = ([*spec.split(':', 2), '', ''])[:3]
    if not provider:
        msg = f'balance entry {spec!r} names no provider; the form is provider[:label[:key username]]'
        raise Unsupported(msg)
    return BalanceEntry(provider, label or None, username or None)


def _deepseek(body: Mapping, host: str) -> list[dict]:  # noqa: ARG001 -- every reader takes the host
    return [{'currency': str(b.get('currency')), 'amount': float(b['total_balance'])}
            for b in body.get('balance_infos') or [] if _number(b.get('total_balance'))]  # fmt: skip


def _openrouter(body: Mapping, host: str) -> list[dict]:  # noqa: ARG001 -- every reader takes the host
    data = body.get('data') or {}
    if not (_number(data.get('total_credits')) and _number(data.get('total_usage'))):
        return []
    return [{'currency': 'USD', 'amount': float(data['total_credits']) - float(data['total_usage'])}]


def _kimi(body: Mapping, host: str) -> list[dict]:
    amount = (body.get('data') or {}).get('available_balance')
    return [{'currency': 'CNY' if host.endswith('.cn') else 'USD', 'amount': float(amount)}] if _number(amount) else []


def _number(value: object) -> bool:
    try:
        float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return True


#: provider -> (path on its host, reader of the JSON body). The documented endpoints:
#: api-docs.deepseek.com/api/get-user-balance; openrouter.ai/docs/api-reference/get-credits (bought minus spent);
#: platform.moonshot.cn/docs/api/balance (the .cn platform bills in CNY, the .ai one in USD).
BALANCE_READERS: Final[dict[str, tuple[str, Callable[[Mapping, str], list[dict]]]]] = {
    'deepseek': ('/user/balance', _deepseek),
    'openrouter': ('/api/v1/credits', _openrouter),
    'kimi': ('/v1/users/me/balance', _kimi),
}


def read_balance(
    entry: BalanceEntry, *, now: float, providers: Mapping[str, Provider] | None = None,
    key_for: Callable[[str, str], str] = lambda host, username: credential_for(host, username=username)[1],
    get: Callable[..., str] = transport.get,
) -> dict:  # fmt: skip
    """The entry's balance record; never raises: what stops the read is its ``error`` (cause and door)."""
    base = {'key': entry.key, 'source': entry.provider, 'provider': entry.provider, 'label': entry.label, 'at': now}

    def error(cause: str, door: str) -> dict:
        return {**base, 'kind': 'error', 'error': {'cause': cause[:200], 'door': door}}

    rows = catalogue() if providers is None else providers
    if entry.provider not in rows:
        return error(f'{entry.provider} is not in the provider catalogue',
                     f'add its row to providers.toml; the providers are {sorted(rows)}')  # fmt: skip
    if entry.provider not in BALANCE_READERS:
        return error(f'unsupported: {entry.provider} exposes no balance API to an API key',
                     f'the readable providers are {sorted(BALANCE_READERS)}')  # fmt: skip
    host = rows[entry.provider].host
    path, reader = BALANCE_READERS[entry.provider]
    try:
        key = key_for(host, entry.key_username or key_username(_SESSION_TASK))
    except NoCredential as e:
        return error(f'no {entry.provider} key on this host: {e}', login_command(entry.provider, _SESSION_TASK))
    try:
        body = json.loads(get(f'https://{host}{path}', {'Authorization': f'Bearer {key}'}, timeout_s=_TIMEOUT_S))
    except ProviderError as e:
        door = (
            login_command(entry.provider, _SESSION_TASK)
            if e.kind == 'auth'
            else 'read again later; the host is reached'
        )
        return error(f'{entry.provider} balance read failed: {e}', door)
    except (Unsupported, ValueError) as e:
        return error(
            f'{entry.provider} balance read failed: {e}', f'the {entry.provider} reader no longer matches its API'
        )
    balances = reader(body, host) if isinstance(body, Mapping) else []
    return {**base, 'kind': 'balance', 'balances': sorted(balances, key=lambda b: b['currency'])}
