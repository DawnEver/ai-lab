"""Every shipped module declares ``__all__``, and each public name has exactly one home."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
from typing import Final

_SRC: Final = Path(__file__).resolve().parents[2] / 'src' / 'ai_lab'

#: Names every module of one package declares by CONVENTION, read by that package's table rather than
#: imported by name: each ``ai_lab.wire`` protocol module is one ``WIRE`` record in ``WIRES``.
_PER_MODULE_RECORDS: Final = frozenset({'WIRE'})

#: The shipped modules; fewer means the walk missed the package.
_MODULE_FLOOR: Final = 18


def _declared(path: Path) -> list[str] | None:
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        targets = node.targets if isinstance(node, ast.Assign) else []
        if any(isinstance(t, ast.Name) and t.id == '__all__' for t in targets):
            return list(ast.literal_eval(node.value))
    return None


def test_every_module_declares_its_surface_and_no_name_has_two_homes() -> None:
    modules = sorted(p for p in _SRC.rglob('*.py') if p.name != '__version__.py')
    assert len(modules) >= _MODULE_FLOOR, f'read only {len(modules)} modules under {_SRC}'
    undeclared = [str(p.relative_to(_SRC)) for p in modules if _declared(p) is None]
    assert not undeclared, f'modules without __all__: {undeclared}'
    homes: dict[str, list[str]] = defaultdict(list)
    for path in modules:
        if path.name == '__init__.py':
            continue
        for name in set(_declared(path) or []) - _PER_MODULE_RECORDS:
            homes[name].append(str(path.relative_to(_SRC)))
    twice = {name: where for name, where in homes.items() if len(where) > 1}
    assert not twice, f'one public name, several homes: {twice}'


def _constants(path: Path) -> dict[str, str]:
    """The module-level UPPER_CASE constants *path* binds, each to its value's source shape."""
    found: dict[str, str] = {}
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            name, value = node.target.id, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name, value = node.targets[0].id, node.value
        else:
            continue
        if name.lstrip('_').isupper() and not name.startswith('__'):
            found[name] = ast.dump(value)
    return found


def test_no_constant_is_defined_twice() -> None:
    """One fact, one definition: the same name bound to the same value in two modules is one constant copied."""
    homes: dict[tuple[str, str], list[str]] = defaultdict(list)
    for path in sorted(_SRC.rglob('*.py')):
        for name, value in _constants(path).items():
            if name not in _PER_MODULE_RECORDS:
                homes[name, value].append(str(path.relative_to(_SRC)))
    twice = {name: where for (name, _), where in homes.items() if len(where) > 1}
    assert not twice, f'one constant, several definitions (import it from one owner): {twice}'
