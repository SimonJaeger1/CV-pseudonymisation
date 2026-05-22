# CV Pseudonymiser — prototype application

Prototype that accompanies the bachelor thesis *"Design and Implementation of
an AI-Supported System for the Automated Pseudonymisation of Personal
Applicant Data in HR Processes"* (Simon Jäger, FH Technikum Wien). It
pseudonymises German tabular PDF CVs locally, stores the personal-data ↔
pseudonym mapping in an encrypted SQLite file, and re-identifies cloud-AI
verdicts after the fact.

The full pipeline — upload → PDF extract → LLM-driven pseudonymise →
encrypted persistence → export → automatic re-identification → optional
manual PII marking — runs against a real OpenAI-compatible LLM. The
identifier detection is German-language and prompt-based; a Python locator
re-derives character offsets from the LLM's JSON output so slot
replacement stays deterministic regardless of LLM offset accuracy. An
evaluation harness (`python -m cv_pseudonymiser.eval.scorer`) scores the
prototype against a 30-CV synthetic dataset and emits per-category,
per-group, and overall precision / recall / F1 plus a Markdown summary;
a multi-run aggregator folds repeated runs into mean ± sample-std per cell.

## Architecture at a glance

- **Backend:** Python 3.12, FastAPI on uvicorn, REST API at
  `http://localhost:8000`. Pydantic v2 models for every request/response
  body. Auto-generated OpenAPI docs at `/docs`.
- **Frontend:** React + TypeScript (Vite). Talks to the backend with `fetch`.
  Upload tab consumes a Server-Sent Events stream
  (`POST /api/campaigns/{id}/upload-stream`) for live per-file progress.
- **LLM client:** OpenAI-compatible REST (`httpx`). Same client targets a
  local Ollama daemon (`/v1`) or any remote OpenAI-compatible inference
  server (vLLM / TGI / SGLang); profile selected in Settings, API key in
  the OS keychain.
- **Identifier detection:** prompt-based, German-language, JSON output.
  Python locator re-derives character offsets so slot replacement is
  deterministic regardless of LLM offset accuracy.
- **PDF extraction:** `pdfplumber` with layout-preserving output;
  scanned / image-only PDFs are detected and skipped per file with a reason.
- **Mapping store:** SQLCipher-encrypted SQLite, one DB file per
  recruitment campaign. Master password runs through Argon2id once
  per session; the resulting key is held in process memory only and
  is wiped on lock or restart. Campaign metadata lives in a separate
  AES-GCM-encrypted registry file so listing campaigns doesn't
  require opening every DB.

## Running the prototype

One-time setup:

```bash
cd backend && python3.12 -m venv .venv && .venv/bin/pip install -e .
cd ../frontend && npm install
```

Then, from the repo root:

```bash
scripts/run.sh
```

Both servers come up; the browser opens `http://localhost:5173` (Vite dev
server, which proxies `/api/*` to FastAPI on `:8000`).

The first launch prompts you to set a master password. There is **no
recovery path** — if you forget it, every campaign's mapping table becomes
permanently unreadable.

## Tests

```bash
cd backend && .venv/bin/python -m pytest tests/ -q
```

Default suite is network-free (the LLM detector is overridden with a
deterministic mock via `app.dependency_overrides`). The opt-in
live integration test runs only when both env vars are set:

```bash
OLLAMA_BASE_URL=http://localhost:11434/v1 OLLAMA_MODEL=gemma4:e4b \
  .venv/bin/python -m pytest tests/test_llm_integration.py -v
```

## Evaluation

The 30-CV synthetic dataset and the scorer live under
`backend/src/cv_pseudonymiser/eval/`. To score the prototype against the
dataset using a local Ollama:

```bash
cd backend
.venv/bin/python -m cv_pseudonymiser.eval.scorer \
  --base-url http://localhost:11434/v1 \
  --model gemma4:e4b
```

Outputs land under `data/eval/runs/<UTC-timestamp>-<model>.{json,md}`. The
JSON carries the full per-case evidence (expected vs. predicted texts,
TP/FP/FN counts, run metadata); the Markdown is a human-readable summary
of the same numbers.

To fold multiple runs of the same model into mean ± sample-std per cell:

```bash
.venv/bin/python -m cv_pseudonymiser.eval.aggregate_runs --model gemma4:e4b
```

Writes `aggregate-<UTC-timestamp>-<model>.{json,md}` into the same `runs/`
folder. Refuses to mix runs with different models or prompt versions
unless `--allow-mixed` is set.

The scoring math is unit-tested without an LLM in
`tests/test_eval_scorer.py` (set semantics, normalisation, null-GT
handling, aggregation, error path); the multi-run aggregation math is
covered by `tests/test_eval_aggregate_runs.py` (23 cases — pure math,
discovery + validation, rendering, CLI end-to-end).

### Results

Three local Ollama models were scored against the full 30-CV dataset
(deterministic decoding, `temperature=0`):

| Model        | Overall F1 | Notes                                                                              |
|--------------|------------|------------------------------------------------------------------------------------|
| `gemma4:e4b` | 1.000      | 5 repeat runs produced byte-identical output                                       |
| `gemma4:e2b` | 0.961      | Group C (multi-line addresses, academic titles) is where most errors concentrate   |
| `gemma3:1b`  | 0.702      | Schema-validation errors on academic titles drive the drop                         |

The per-run JSON and Markdown reports under `data/eval/runs/` carry the
full per-case evidence (expected vs. predicted texts, TP/FP/FN counts, run
metadata).

## Repository layout

```
.
├─ backend/
│  ├─ pyproject.toml
│  ├─ src/cv_pseudonymiser/
│  │  ├─ main.py                FastAPI entry, CORS pinned to localhost
│  │  ├─ api/                   route handlers (auth, campaigns, pseudonymise, exporter, settings)
│  │  ├─ services/
│  │  │  ├─ crypto.py           Argon2id KDF + AES-GCM helpers + master verifier
│  │  │  ├─ unlock_state.py     in-memory master key
│  │  │  ├─ mapping_db.py       SQLCipher per-campaign DB
│  │  │  ├─ registry.py         encrypted campaign-list cache
│  │  │  ├─ keychain.py         OS-keychain wrapper for API keys
│  │  │  ├─ pdf_extract.py      pdfplumber, layout-preserving
│  │  │  ├─ llm_client.py       OpenAI-compatible httpx client
│  │  │  ├─ llm_detect.py       prompt + span locator
│  │  │  ├─ llm_mock.py         deterministic test detector (tests only)
│  │  │  ├─ pseudonymiser.py    slot-replacement pipeline
│  │  │  ├─ settings_store.py   load/save persisted LLM-profile settings
│  │  │  └─ store.py            CampaignStore facade (atomic ID allocation)
│  │  ├─ models/                Pydantic request/response + domain models
│  │  ├─ prompts/
│  │  │  └─ pseudonymise_de.txt versioned LLM prompt
│  │  └─ eval/                  evaluation harness
│  │     ├─ ground_truth.py     manifest schema + load/write helpers
│  │     ├─ render.py           reportlab CV renderer (3 layout variants)
│  │     ├─ dataset.py          30 hand-listed Case(...) instances + build CLI
│  │     ├─ scorer.py           precision/recall/F1 scorer + run CLI
│  │     └─ aggregate_runs.py   multi-run mean ± sample-std aggregator + CLI
│  └─ tests/
│     ├─ conftest.py            tmp data dir + unlocked client + cv_pdfs fixtures
│     ├─ fixtures/_build.py     reportlab-generated synthetic CVs (3 unit-test fixtures, separate from the eval dataset)
│     ├─ test_pseudonymiser.py  slot replacement + mock detector
│     ├─ test_persistence.py    crypto, mapping_db, registry, restart simulation
│     ├─ test_settings_store.py tolerant-loader regression for legacy profile names
│     ├─ test_pdf_extract.py    pdfplumber pipeline + skip reasons
│     ├─ test_llm_client.py     httpx.MockTransport unit tests
│     ├─ test_llm_detect.py     locator + end-to-end with mocked transport
│     ├─ test_llm_integration.py opt-in live Ollama test (env-gated)
│     ├─ test_api_roundtrip.py  upload → list → export → reidentify
│     ├─ test_hardening.py      atomic ID allocation, SSRF URL guard, page cap
│     ├─ test_manual_marking.py manual mark / extend slot / undo
│     ├─ test_eval_scorer.py    pure scoring math + run loop with stub detector
│     └─ test_eval_aggregate_runs.py  multi-run aggregator math + CLI
├─ frontend/
│  ├─ package.json              react, react-dom, react-router-dom, vite, typescript
│  ├─ vite.config.ts            proxies /api → :8000
│  └─ src/
│     ├─ App.tsx                shell, lock button, AUTH_REQUIRED_EVENT handler
│     ├─ pages/                 Unlock · CampaignList · CampaignDetail · Settings
│     ├─ components/
│     └─ api/
│        ├─ types.ts            hand-kept TS counterparts of the Pydantic models
│        └─ client.ts           fetch wrappers + 401 → re-auth event
├─ data/
│  └─ eval/
│     ├─ pdfs/                  the 30 synthetic CV PDFs
│     └─ ground_truth.json      ground-truth manifest for the dataset
└─ scripts/
   └─ run.sh                    convenience launcher
```
