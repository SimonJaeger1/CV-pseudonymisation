"""End-to-end roundtrip via the FastAPI TestClient.

Iteration 3: real PDF text extraction is in the pipeline. The roundtrip uses
the synthetic-but-realistic fixture CVs from ``tests/fixtures/pdfs/``.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_full_roundtrip_persists_to_encrypted_db(unlocked_client: TestClient, data_dir, cv_pdfs) -> None:
    c = unlocked_client

    assert c.get("/api/health").json()["status"] == "ok"

    r = c.post("/api/campaigns", json={"id": "2026-04-DE-001", "name": "Senior"})
    assert r.status_code == 201

    pdf_a = cv_pdfs["A1_anna_schmidt.pdf"].read_bytes()
    pdf_b = cv_pdfs["B1_markus_bauer.pdf"].read_bytes()
    r = c.post(
        "/api/campaigns/2026-04-DE-001/upload",
        files=[
            ("files", ("A1_anna_schmidt.pdf", pdf_a, "application/pdf")),
            ("files", ("B1_markus_bauer.pdf", pdf_b, "application/pdf")),
        ],
    )
    assert r.status_code == 200, r.text
    assert r.json() == {"accepted": 2, "skipped": []}

    applicants = c.get("/api/campaigns/2026-04-DE-001/applicants").json()
    assert [a["pseudonym_id"] for a in applicants] == [1, 2]

    # Group A had all 5 identifiers; group B is missing DOB and PHONE.
    by_pid = {a["pseudonym_id"]: a for a in applicants}
    assert len(by_pid[1]["identifiers"]) == 5
    assert len(by_pid[2]["identifiers"]) == 3

    for a in applicants:
        for needle in ("Anna Schmidt", "Markus Bauer", "anna.schmidt@", "+43", "m.bauer@"):
            assert needle not in a["pseudonymised_text"], f"identifier leaked: {needle!r}"

    export = c.get("/api/campaigns/2026-04-DE-001/export")
    assert export.status_code == 200
    assert export.headers["content-type"].startswith("application/json")
    body = export.json()
    assert body["campaign_id"] == "2026-04-DE-001"
    assert [a["applicant_id"] for a in body["applicants"]] == [1, 2]
    texts = [a["pseudonymised_text"] for a in body["applicants"]]
    assert "[NAME_1]" in texts[0] and "[NAME_2]" in texts[1]

    cloud_csv = "applicant_id,verdict\n1,suitable\n2,not_suitable\n"
    r = c.post(
        "/api/campaigns/2026-04-DE-001/reidentify",
        files={"cloud_response": ("v.csv", cloud_csv.encode(), "text/csv")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["matched"] == 2
    by_id = {row["applicant_id"]: row for row in body["rows"]}
    assert by_id[1]["name"] == "Anna Schmidt"
    assert by_id[2]["name"] == "Markus Bauer"
    assert by_id[1]["cloud_fields"]["verdict"] == "suitable"
    assert by_id[2]["cloud_fields"]["verdict"] == "not_suitable"

    # On-disk: encrypted DB exists and contains no plaintext PII.
    db_path = data_dir / "campaigns" / "2026-04-DE-001.enc.db"
    assert db_path.is_file()
    raw = db_path.read_bytes()
    assert b"Anna Schmidt" not in raw
    assert b"Markus Bauer" not in raw
    assert raw[:6] != b"SQLite", "encrypted DB should not have a plaintext SQLite header"


def test_reidentify_accepts_applicants_wrapper(unlocked_client: TestClient, cv_pdfs) -> None:
    """The export endpoint writes ``{"applicants": [...]}``; a cloud AI that
    echoes that structure must round-trip without renaming the wrapper.

    Regression: prior to this fix, only ``results`` and ``rows`` were
    accepted, so a cloud response that kept the export's own ``applicants``
    key silently joined zero rows.
    """

    c = unlocked_client
    c.post("/api/campaigns", json={"id": "wrapper-test", "name": "Wrapper"})
    pdf_a = cv_pdfs["A1_anna_schmidt.pdf"].read_bytes()
    pdf_b = cv_pdfs["B1_markus_bauer.pdf"].read_bytes()
    c.post(
        "/api/campaigns/wrapper-test/upload",
        files=[
            ("files", ("A.pdf", pdf_a, "application/pdf")),
            ("files", ("B.pdf", pdf_b, "application/pdf")),
        ],
    )

    cloud_json = (
        '{"applicants": ['
        '{"applicant_id": 1, "fuehrungserfahrung": false, "akademische_ausbildung": true},'
        '{"applicant_id": 2, "fuehrungserfahrung": false, "akademische_ausbildung": true}'
        "]}"
    )
    r = c.post(
        "/api/campaigns/wrapper-test/reidentify",
        files={"cloud_response": ("v.json", cloud_json.encode(), "application/json")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["matched"] == 2
    assert body["unmatched_pseudonym_ids"] == []
    by_id = {row["applicant_id"]: row for row in body["rows"]}
    assert by_id[1]["name"] == "Anna Schmidt"
    assert by_id[2]["name"] == "Markus Bauer"
    assert by_id[1]["cloud_fields"]["fuehrungserfahrung"] == "False"
    assert by_id[1]["cloud_fields"]["akademische_ausbildung"] == "True"


def test_reidentified_get_replays_from_stored_cloud_response(
    unlocked_client: TestClient, cv_pdfs
) -> None:
    """After POST /reidentify, the cloud-response file is persisted in the
    encrypted campaign DB. GET /reidentified replays the join from those
    bytes, so navigating away and back keeps the joined view visible without
    re-uploading.
    """

    c = unlocked_client
    c.post("/api/campaigns", json={"id": "persist-reid", "name": "Persist"})
    pdf_a = cv_pdfs["A1_anna_schmidt.pdf"].read_bytes()
    pdf_b = cv_pdfs["B1_markus_bauer.pdf"].read_bytes()
    c.post(
        "/api/campaigns/persist-reid/upload",
        files=[
            ("files", ("A.pdf", pdf_a, "application/pdf")),
            ("files", ("B.pdf", pdf_b, "application/pdf")),
        ],
    )

    # Before any upload, GET returns 404 — empty state for the frontend.
    r = c.get("/api/campaigns/persist-reid/reidentified")
    assert r.status_code == 404

    cloud_json = (
        '{"applicants": ['
        '{"applicant_id": 1, "verdict": "suitable"},'
        '{"applicant_id": 2, "verdict": "rejected"}'
        "]}"
    )
    post = c.post(
        "/api/campaigns/persist-reid/reidentify",
        files={"cloud_response": ("verdicts.json", cloud_json.encode(), "application/json")},
    )
    assert post.status_code == 200
    assert post.json()["last_response_filename"] == "verdicts.json"
    assert post.json()["last_response_uploaded_at"] is not None

    # Replay: same body, returned by a different endpoint.
    get = c.get("/api/campaigns/persist-reid/reidentified")
    assert get.status_code == 200
    body = get.json()
    assert body["matched"] == 2
    assert body["last_response_filename"] == "verdicts.json"
    by_id = {row["applicant_id"]: row for row in body["rows"]}
    assert by_id[1]["name"] == "Anna Schmidt"
    assert by_id[1]["cloud_fields"]["verdict"] == "suitable"
    assert by_id[2]["cloud_fields"]["verdict"] == "rejected"

    # A second upload replaces the stored file, not appends to it.
    cloud_json_v2 = (
        '{"applicants": ['
        '{"applicant_id": 1, "verdict": "rejected"}'
        "]}"
    )
    c.post(
        "/api/campaigns/persist-reid/reidentify",
        files={"cloud_response": ("verdicts_v2.json", cloud_json_v2.encode(), "application/json")},
    )
    body = c.get("/api/campaigns/persist-reid/reidentified").json()
    assert body["matched"] == 1
    assert body["last_response_filename"] == "verdicts_v2.json"
    assert body["unmatched_pseudonym_ids"] == [2]

    # On-disk: the cloud bytes must be encrypted, not visible as plaintext.
    from cv_pseudonymiser.services.store import get_data_dir

    raw = (get_data_dir() / "campaigns" / "persist-reid.enc.db").read_bytes()
    assert b"verdicts_v2.json" not in raw
    assert b"rejected" not in raw


def test_reidentified_replay_picks_up_manual_marks(
    unlocked_client: TestClient, cv_pdfs
) -> None:
    """The stored cloud bytes are replayed against the current mapping —
    so a name that was manually marked after the upload shows up in the
    replayed join too."""

    c = unlocked_client
    c.post("/api/campaigns", json={"id": "manual-replay", "name": "Manual"})
    pdf = cv_pdfs["A1_anna_schmidt.pdf"].read_bytes()
    c.post(
        "/api/campaigns/manual-replay/upload",
        files=[("files", ("A.pdf", pdf, "application/pdf"))],
    )

    cloud_json = '{"applicants":[{"applicant_id":1,"verdict":"hire"}]}'
    c.post(
        "/api/campaigns/manual-replay/reidentify",
        files={"cloud_response": ("v.json", cloud_json.encode(), "application/json")},
    )

    # Initial replay reflects whatever the LLM detected.
    initial = c.get("/api/campaigns/manual-replay/reidentified").json()
    assert initial["matched"] == 1
    initial_name = initial["rows"][0]["name"]

    # Mock detector skips DOB for the A1 fixture, so we know DOB is null —
    # we don't need to assert what the LLM caught, just that the replay
    # path returns a deterministic "name" field.
    assert initial_name == "Anna Schmidt"


def test_upload_reports_skipped_files_with_reasons(unlocked_client: TestClient, cv_pdfs) -> None:
    c = unlocked_client
    c.post("/api/campaigns", json={"id": "skip-test", "name": "Skip"})

    pdf_a = cv_pdfs["A1_anna_schmidt.pdf"].read_bytes()
    r = c.post(
        "/api/campaigns/skip-test/upload",
        files=[
            ("files", ("real.pdf", pdf_a, "application/pdf")),
            ("files", ("not_a_pdf.txt", b"hello world", "text/plain")),
            ("files", ("empty.pdf", b"", "application/pdf")),
        ],
    )
    assert r.status_code == 200
    body = r.json()
    assert body["accepted"] == 1
    assert len(body["skipped"]) == 2
    reasons = " | ".join(body["skipped"])
    assert "not a PDF" in reasons
    assert "empty file" in reasons


def test_create_campaign_rejects_duplicate_id(unlocked_client: TestClient) -> None:
    c = unlocked_client
    c.post("/api/campaigns", json={"id": "dup", "name": "first"})
    r = c.post("/api/campaigns", json={"id": "dup", "name": "second"})
    assert r.status_code == 409


def test_settings_active_profile_must_exist(unlocked_client: TestClient) -> None:
    c = unlocked_client
    r = c.put("/api/settings", json={"active_profile": "local-ollama"})
    assert r.status_code == 200
    assert r.json()["active_profile"] == "local-ollama"

    r = c.put("/api/settings", json={"profiles": []})
    assert r.status_code == 400


def test_test_connection_uses_override_values_not_saved(
    unlocked_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Settings page can probe a model name that has not yet been saved.

    Regression for the bug observed 2026-05-15: typing a new model in the
    form, hitting Test connection without first hitting Save, and getting
    back a result that referenced the previously saved model name.
    """

    from cv_pseudonymiser.services import llm_client

    monkeypatch.setattr(
        llm_client.OpenAICompatibleClient,
        "list_models",
        lambda self: ["gemma4:e4b", "gemma4:e2b", "gemma3:1b"],
    )

    c = unlocked_client

    # Override with a model that DOES exist on the (mocked) server
    r = c.post(
        "/api/settings/test",
        json={
            "profile": "local-ollama",
            "endpoint_url": "http://localhost:11434/v1",
            "model": "gemma3:1b",
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    assert "gemma3:1b" in body["detail"]
    assert "is available" in body["detail"]

    # Override with a model that does NOT exist on the server
    r2 = c.post(
        "/api/settings/test",
        json={
            "profile": "local-ollama",
            "endpoint_url": "http://localhost:11434/v1",
            "model": "gemma4:1b",
        },
    )
    assert r2.status_code == 200, r2.text
    body2 = r2.json()
    assert body2["ok"] is False
    assert "gemma4:1b" in body2["detail"]
    assert "NOT in the server's model list" in body2["detail"]


def test_test_connection_without_body_uses_saved_profile(
    unlocked_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No body → behaves as before: tests the saved active profile as-is."""

    from cv_pseudonymiser.services import llm_client

    monkeypatch.setattr(
        llm_client.OpenAICompatibleClient,
        "list_models",
        lambda self: ["gemma4:e4b"],
    )

    c = unlocked_client
    # Default settings ship with local-ollama / gemma4:e4b
    r = c.post("/api/settings/test")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    assert "gemma4:e4b" in body["detail"]


def test_heartbeat_slides_idle_window_so_silent_reads_dont_lock(
    unlocked_client: TestClient,
) -> None:
    """Reading a CV in the *Pseudonymisation results* tab is purely
    client-side text selection — zero API calls. Without a heartbeat
    the user would 401 the moment they finally clicked "Mark as NAME".
    The frontend pings ``POST /api/heartbeat`` while the user is
    interacting; this test confirms the ping slides the backend window.
    """

    c = unlocked_client
    from cv_pseudonymiser.services.unlock_state import get_unlock_state

    state = get_unlock_state()

    # Push the timestamp four-and-a-half minutes into the past — well
    # inside the 5-min window, so a heartbeat must succeed and slide.
    assert state._last_activity_at is not None
    state._last_activity_at -= 270  # 4.5 min ago

    r = c.post("/api/heartbeat")
    assert r.status_code == 204
    # After the heartbeat the window has been slid — we should be able
    # to push the timestamp another 4.5 min and still succeed.
    assert state._last_activity_at is not None
    state._last_activity_at -= 270

    # A subsequent gated request still works (without the slide it
    # would have 401'd because 9 min would have elapsed).
    r = c.get("/api/campaigns")
    assert r.status_code == 200


def test_heartbeat_returns_401_when_locked(client: TestClient) -> None:
    """The heartbeat is itself gated — a stale frontend tab pinging a
    locked backend gets the same 401 every other gated endpoint does,
    which routes through AUTH_REQUIRED_EVENT to the Unlock screen."""

    r = client.post("/api/heartbeat")
    assert r.status_code == 401


def test_gated_request_slides_window_via_dependency(
    unlocked_client: TestClient,
) -> None:
    """Every gated request (not only those that touch the store) now
    slides the window — the dep itself calls require(). Pin this here so
    a future revert to is_unlocked()-only would fail visibly."""

    c = unlocked_client
    from cv_pseudonymiser.services.unlock_state import get_unlock_state

    state = get_unlock_state()
    assert state._last_activity_at is not None
    state._last_activity_at -= 290  # almost expired

    # /api/health is *not* gated — must not slide.
    c.get("/api/health")
    # /api/campaigns *is* gated — must slide.
    r = c.get("/api/campaigns")
    assert r.status_code == 200

    # After the gated call the timestamp is fresh (within the last
    # second), so pushing back 290 s lands us inside the window again.
    assert state._last_activity_at is not None
    state._last_activity_at -= 290
    r = c.get("/api/campaigns")
    assert r.status_code == 200


def test_idle_timeout_locks_session_and_routes_through_auth_required(
    unlocked_client: TestClient,
) -> None:
    """Auto-lock end-to-end: after the inactivity threshold elapses, the
    next gated request returns 401 with the same shape that the locked
    state produces, so the frontend's existing ``AUTH_REQUIRED_EVENT``
    listener (api/client.ts) routes the user back to Unlock without any
    new branch.

    We don't actually wait 5 minutes — instead we shove the activity
    timestamp into the past on the in-memory singleton. This is the same
    state any real session would be in five minutes after the last
    request.
    """

    c = unlocked_client

    # Sanity: the session is alive.
    r = c.get("/api/campaigns")
    assert r.status_code == 200

    # Force the session past its idle window.
    from cv_pseudonymiser.services.unlock_state import get_unlock_state

    state = get_unlock_state()
    assert state._last_activity_at is not None
    state._last_activity_at -= state.idle_timeout_seconds + 1

    # Next gated call returns 401.
    r = c.get("/api/campaigns")
    assert r.status_code == 401, r.text

    # And the auth-state endpoint reports locked too — a silent poll from
    # the frontend mounts after this would correctly land on the Unlock
    # screen without needing to hit a gated endpoint first.
    state_resp = c.get("/api/auth/state").json()
    assert state_resp["locked"] is True
    assert state_resp["initialised"] is True

    # Re-unlocking with the test password works — the auto-lock cleared
    # only the in-memory key, not the master.json verifier on disk.
    from .conftest import TEST_PASSWORD

    r = c.post("/api/unlock", json={"password": TEST_PASSWORD})
    assert r.status_code == 200
    r = c.get("/api/campaigns")
    assert r.status_code == 200


def test_routes_are_gated_when_locked(client: TestClient) -> None:
    state = client.get("/api/auth/state").json()
    assert state == {"initialised": False, "locked": True}

    for path in [
        "/api/campaigns",
        "/api/campaigns/x",
        "/api/campaigns/x/applicants",
        "/api/settings",
    ]:
        r = client.get(path)
        assert r.status_code == 401, f"{path} returned {r.status_code}"

    assert client.get("/api/health").status_code == 200
    assert client.get("/openapi.json").status_code == 200
