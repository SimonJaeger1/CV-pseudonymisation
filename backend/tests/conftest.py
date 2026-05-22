"""Shared fixtures for the backend test suite.

Every test starts from a clean slate:
  * fresh temporary data directory pointed at by ``CV_PSEUDONYM_DATA_DIR``,
  * a freshly initialised master password (``test-password``),
  * the unlocked master key in memory,
  * an in-memory keyring (no real OS keychain calls in tests),
  * three synthetic German tabular CV PDFs available via the ``cv_pdfs`` fixture.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from .fixtures._build import CASES, ensure_fixtures


TEST_PASSWORD = "test-password"


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("CV_PSEUDONYM_DATA_DIR", str(tmp_path))

    # Reset the module-level singletons so they pick up the new data dir.
    from cv_pseudonymiser.services import store as store_module
    from cv_pseudonymiser.services import unlock_state as unlock_module

    store_module.reset_for_tests()
    unlock_module.reset_for_tests()

    # Use an in-memory keyring so tests never touch the real OS keychain.
    from cv_pseudonymiser.services import keychain

    keychain.use_temp_keyring_for_tests()

    yield tmp_path

    store_module.reset_for_tests()
    unlock_module.reset_for_tests()


@pytest.fixture
def client(data_dir: Path) -> Iterator[TestClient]:
    """TestClient with the LLM detector overridden to the deterministic mock.

    This keeps tests network-free. The opt-in Ollama integration test uses
    its own client without the override; see test_llm_integration.py.
    """

    from cv_pseudonymiser.api.pseudonymise import get_detector
    from cv_pseudonymiser.main import app
    from cv_pseudonymiser.services.llm_mock import detect_identifiers as mock_detect

    app.dependency_overrides[get_detector] = lambda: mock_detect
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_detector, None)


@pytest.fixture
def unlocked_client(client: TestClient) -> TestClient:
    """Client where the master password has been initialised and the app is unlocked."""

    response = client.post(
        "/api/unlock",
        json={"password": TEST_PASSWORD, "confirm": TEST_PASSWORD},
    )
    assert response.status_code == 200, response.text
    return client


@pytest.fixture(scope="session")
def cv_pdfs() -> dict[str, Path]:
    """Synthetic German CV PDFs by quality group (A clean, B incomplete, C unusual).

    Built once per test-suite run (cached on disk under tests/fixtures/pdfs/).
    """

    paths = ensure_fixtures()
    by_filename = {p.name: p for p in paths}
    return {case.filename: by_filename[case.filename] for case in CASES}
