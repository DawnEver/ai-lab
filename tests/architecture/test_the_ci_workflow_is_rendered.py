"""The GitHub Actions workflow is RENDERED from TOML (`dev_lab.dev.ciworkflows`): no drift, no hand-written file."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest
from dev_lab.dev.ciworkflows import drift, workflows
from lab_commons.config import CONFIG_ENV, config_path

ROOT = Path(__file__).resolve().parents[2]

#: The box's own machine file, read at import -- before the suite's autouse fixture swaps in its private one.
_MACHINE: Final = config_path()


@pytest.fixture(autouse=True)
def _the_box_machine_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """The workflows render under THIS box's family roles (`dev_lab.dev.roles.roles_at`, read through its machine file).

    The suite's private machine file (`tests/conftest.py`) carries spend caps only and no family layer, so under it
    the renderer finds no roles; these two tests read the box's own file, the one the render itself read. A box
    with no family layer still falls through to the `DEV_LAB_ROLES` a forge CI job carries.
    """
    monkeypatch.setenv(CONFIG_ENV, str(_MACHINE))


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
