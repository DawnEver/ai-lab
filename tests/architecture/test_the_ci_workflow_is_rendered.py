"""The GitHub Actions workflow is RENDERED from TOML (`dev_lab.dev.ciworkflows`): no drift, no hand-written file."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest
from dev_lab.dev.ciworkflows import drift, workflows
from dev_lab.dev.roles import ROLES_ENV

ROOT = Path(__file__).resolve().parents[2]

#: The family roles this repo's committed workflows were rendered under (each carries them as ``DEV_LAB_ROLES``).
#: Pinned HERE so the test judges the tree, never the box: the suite's private machine file holds no family layer,
#: so the renderer reads these, on a developer box, a forge runner and a CI job alike (first review of #81).
_RENDERED_ROLES: Final = (
    '{"merge": "ci", "promote": "ci", "prune": "ci", "relock": "host", "review": "host", "tests": "ci"}'
)


@pytest.fixture(autouse=True)
def _the_rendered_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ROLES_ENV, _RENDERED_ROLES)


def test_the_repo_runs_the_family_pr_lifecycle() -> None:
    # dev-lab #92: a GitHub repo renders its forge's whole base set; the judge prepares its own bundle (D73/#772).
    # review-again.yml is no longer rendered: the review role is bound off CI (removed on integrate/main 2026-11-20).
    assert set(workflows(ROOT)) == {
        'ci.yml',
        'continue.yml',
        'merge-tick.yml',
        # relock.yml retired (dev-lab roles, user ruling 2026-12-09): ONE relock producer, the ops host relocks.
    }


def test_every_workflow_matches_its_toml() -> None:
    assert drift(ROOT) == []
