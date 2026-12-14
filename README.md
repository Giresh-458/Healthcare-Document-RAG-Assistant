# HealthRAG: Healthcare Document RAG Assistant with System 1 Decision Gate

HealthRAG is an experimental, grounded Retrieval-Augmented Generation (RAG) prototype for exploring clinical and lab document analysis. It is intended for education, portfolio demonstration, and controlled evaluation—not clinical deployment or real patient-care decisions. Use synthetic or properly de-identified documents only. It pairs a fast, non-autoregressive **System 1 decision gate** with a **System 2 LLM** (Groq / OpenAI / Gemini) to evaluate evidence sufficiency, reduce unsupported answers, and improve abstention behavior before invoking answer generation.

**Live demo:** <https://healthcare-ragdoc.streamlit.app/> (hosted on Streamlit Community Cloud; it may take a few seconds to wake if idle). Click **Load Demo Report** to index the bundled synthetic lab report. Asking questions needs your own free LLM API key, entered in the sidebar (see Section 4).

![HealthRAG home screen: System 2 answer-LLM settings, System 1 decision-gate settings and the chat interface](docs/images/home.png)

---

## 1. Primary Architecture: System 1 + System 2 Workflow

```
[User Health Question]
       │
       ▼
[Scoped Hybrid Retrieval] (Dense MiniLM + BM25 Lexical + Patient Scope)
       │
       ▼
[Retrieved Evidence Chunks]
       │
       ▼
┌─────────────────────────────────────────────────────────────────┐
│               SYSTEM 1 DECISION GATE                            │
│  "Based only on the supplied retrieved evidence, is there       │
│  sufficient relevant information to answer the question?"       │
└─────────────────────────────────────────────────────────────────┘
       │
       ├──► [Probability < 0.5: INSUFFICIENT]
       │       │
       │       ├──► Attempt Bounded Retrieval Improvement (Top-K × 2, 1 retry max)
       │       │       │
       │       │       ├── If Sufficient ──► Proceed to System 2
       │       │       │
       │       │       └── If Still Insufficient ──► SAFE ABSTENTION
       │       │                                     - Clear grounded refusal
       │       │                                     - Clinical review advisory
       │       │                                     - S2 generation skipped
       │       │
       ├──► [Provider Error / Malformed Response]
       │       │
       │       └──► CONSERVATIVE SAFETY HALT
       │               - Prevents unverified generation
       │               - Actionable key/quota recovery advice
       │               - S2 generation skipped
       │
       └──► [Probability >= 0.5: SUFFICIENT]
               │
               ▼
[System 2 LLM Answer Generation] (Groq / OpenAI / Gemini)
       │
       ▼
[Structured Response & Source Citations]
       ├── Pydantic `MedicalAnswer` (Grounded answer, confidence, entities)
       ├── System 1 Decision Metadata (Calibrated probability, model, latency)
       └── Source Document & Page Citations
```

---

## 2. Supported System 1 Providers & Verified API Contracts

| Provider | Model Identity / Routing | Official Endpoint | Request / Response Details | Free Allowance (checked 2026-12-06) |
| :--- | :--- | :--- | :--- | :--- |
| **Codiv / OpenJev** *(Recommended)* | `openjev-latest` (alias; Codiv currently serves it as `pplx-decider-v1.3`) | `https://api.codiv.ai/v1/systemone` | Sends `model: "openjev-latest"`. Response has root `answers`. OpenJev is independent and not affiliated with TypeSafe AI. | **5M tokens/day and 50M tokens/month** per account (free public experiment). HTTP 429 `quota_exceeded_error` when used up (not retried); HTTP 529 with Retry-After when at capacity. [Limits](https://codiv.ai/docs/guides/rate-limits) |
| **JevModel** | Server-fixed (`typesafe/jev-1.13`) | `https://jevmodel.app/api/v1/systemone` | Model parameter is fixed on server and **omitted** from request. Requires `criteria: {"true": "...", "false": "..."}` for noul. Responses nested under `data.answers`. State and full request must each fit in **8,000 characters**; HealthRAG trims evidence to fit. No idempotency keys, so HealthRAG never resends a request that may have been processed. | **10,000 free tokens** after email verification. Independent service, not the official TypeSafe API. [API guide](https://jevmodel.app/guides/api) |
| **Laya Studio** | Automatic language routing (omits `model`) | `https://api.laya.studio/v1/systemone` | Omit `model` parameter to use automatic language routing. HealthRAG records the actual model checkpoint reported in the server response. Laya reads **only the first 512 (English) / 1,024 (multilingual) tokens** of the state, so HealthRAG sends the question first and caps evidence at ~2,000 characters, flagging `evidence_truncated`. HTTP 402 means out of credits. | **6,000 free tokens** once per new workspace. [Errors & limits](https://laya.studio/docs/errors) |

> [!NOTE]
> Free allowances were checked against each provider's own documentation on 2026-12-06 and are subject to provider terms. External free public experiment tiers do not offer SLA uptime guarantees or business associate agreements (BAA).

### System 2 answer models

| Provider | Default model (env override) | Status (checked 2026-12-06) |
| :--- | :--- | :--- |
| Groq | `openai/gpt-oss-120b` (`GROQ_CHAT_MODEL`) | Listed as a production model by Groq. |
| Google Gemini | `gemini-3.8-flash` (`GEMINI_CHAT_MODEL`) | Stable, no announced shutdown date. Gemini 1.5 models (used by earlier versions of this app) are shut down. `temperature` is not sent (deprecated and ignored on Gemini 3.6+). |
| OpenAI | `gpt-6-luna` (`OPENAI_CHAT_MODEL`) | OpenAI's listed replacement for `gpt-4o-mini`, which shuts down on 2027-01-14. `temperature` is not sent (OpenAI's GPT-6 guidance says to omit it). |

---

## 3. Decision Handling Policy

HealthRAG implements a strict conservative policy:
1. **Evidence Appears Sufficient ($p \ge 0.5$):**
   - Retrieved chunks and question pass to System 2 LLM.
   - LLM must ground answer strictly in retrieved context.
   - System 1 confidence is logged as decision telemetry, not proof of medical correctness.
2. **Evidence Appears Insufficient ($p < 0.5$):**
   - System attempts exactly **one bounded retrieval expansion** (doubling recall window $2 \times k$).
   - If expanded chunks still yield $p < 0.5$, the pipeline **abstains** with a clinical advisory and does not invoke System 2.
   - Under no circumstances does the system fabricate values to bypass the gate.
3. **Provider Failure / Rate Limit / Malformed Response:**
   - Conservative safety policy halts generation rather than silently assuming sufficiency.
   - Returns non-technical recovery instructions (checking keys, checking quota, or switching providers).
4. **Missing Key Validation:**
   - When System 1 is enabled, a valid API key is mandatory. The pipeline immediately raises a configuration error rather than silently bypassing the decision gate.
5. **Exhaustive Hemoglobin Scan Routing (`EXHAUSTIVE_HEMOGLOBIN_SCAN`):**
   - For all-record hemoglobin aggregation queries across patient documents, full-corpus regex pattern matching extracts candidate matches across accessible chunks.
   - **System 1 Enabled:** Candidate chunks are submitted to the System 1 decision gate before presenting findings. If evaluated as insufficient or on provider failure, the conservative safety policy safely abstains or halts. If sufficient, candidate matches are returned with the verified decision metadata.
   - **System 1 Disabled:** Baseline deterministic regex candidates are returned directly without calling external models.

---

## 4. Free API-Key Onboarding & Security Controls

### Key Protections & Endpoint Security
- **Strict HTTPS Endpoint Allowlist:** Arbitrary caller-controlled endpoint overrides are prohibited. Requests are strictly confined to verified provider endpoints (`ALLOWED_SYSTEM1_ENDPOINTS`), preventing secret exfiltration attacks.
- **User Accounts:** Login is **off by default** so the app opens straight away (the hosted demo and local use with synthetic data). With `AUTH_ENABLED=true` (set by `docker-compose.yml`, and required by strict privacy mode) every data endpoint needs a signed-in user. Passwords are hashed with scrypt, an account is locked for `AUTH_LOCKOUT_MINUTES` after `AUTH_MAX_FAILED_ATTEMPTS` wrong passwords, and access tokens are HMAC-signed, expire after `AUTH_TOKEN_TTL_HOURS` and stop working when the password changes. Documents belong to the account: the server derives the owner from the token and ignores any `session_id` the client sends, so one user cannot name another user's data. With `AUTH_ENABLED=false` the old mode applies, where `session_id` is only a client-chosen isolation label and `APP_API_TOKEN` a shared gate; use it only on a trusted network.
- **No Client-Side Leaks:** API keys never appear in frontend bundles, client assets, or Git.
- **Request-Scoped Execution:** Keys are provided via the Streamlit sidebar per session and passed in the JSON request body. Keys are never saved to disk or database.
- **No Secrets or Health Text in Logs:** The application never logs request bodies, API keys, authorization headers, questions, or document text; error logs record exception types and tracebacks. Keep `LOG_LEVEL` at `INFO` or above in production, because third-party HTTP/LLM client libraries can log request payloads at `DEBUG`.
- **Data Minimization:** Only the question and the retrieved chunk excerpts are sent to the System 1 provider. The System 2 prompt additionally contains chunk metadata (file name, page, report ID/date, and the user-supplied patient label) and recent chat turns. Chunk text is passed through best-effort regex PHI redaction (emails, US phone numbers, SSNs, labelled MRNs/DOBs) before indexing; this is **not** de-identification, so names and other identifiers in a document can still be transmitted.
- **No HIPAA Compliance Claimed:** External free public tiers are not HIPAA-compliant. Use synthetic or de-identified data.

### Onboarding Steps
1. In the Streamlit sidebar, click **❓ FAQ / Help** to open the built-in guide covering setup for all 6 supported models, free tiers, and troubleshooting.
2. Under **System 2: Answer LLM**, select your preferred provider (**Groq** with `openai/gpt-oss-120b`, **Google Gemini** with `gemini-3.8-flash`, or **OpenAI** with `gpt-6-luna`, by default) and enter your API key.
3. Under **System 1: Evidence Decision Gate**, select your provider (e.g. **Codiv / OpenJev**, **JevModel**, or **Laya Studio**).
4. Paste your provider API key.
5. Click **Test System 1 Connection** to send a non-sensitive probe request via `POST /system1/test`.
6. Upon verification, the gate is active and protects incoming queries. (You can also uncheck System 1 at any time to run baseline System 2).
7. If you encounter any bugs, errors, or unexpected behavior, click **🐞 Report Bug** in the sidebar to send an actionable feedback report to the project owner.

---

## 5. In-App Bug Reporting & Email Configuration

HealthRAG includes a dedicated **🐞 Report a Bug** dialog accessible from the sidebar. Users can submit bug descriptions, reproduction steps, error messages, and suggestions directly to the project maintainer's email inbox without interrupting their active chat session.

### Privacy & Medical Data Isolation
- **Strict Exclusion:** Uploaded clinical PDFs, extracted text chunks, patient identifiers, and session API keys are **never** attached or included in bug reports.
- **Header Sanitization:** All subject fields are stripped of newline/CRLF characters to prevent header injection.
- **Anti-Spam Controls:** Features a hidden honeypot filter, a 20-second submission cooldown, and a 5-report limit per session.

### Configuration Methods

#### Option A: Streamlit Cloud Secrets (Recommended for Cloud Deployment)
In your Streamlit Cloud management dashboard, navigate to **App Settings** → **Secrets** (or edit `.streamlit/secrets.toml` locally) and add:

```toml
# Destination inbox to receive bug reports
BUG_REPORT_TO_EMAIL = "your-email@example.com"

# Standard SMTP Configuration (e.g. Gmail, Brevo, SendGrid, Amazon SES)
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587
SMTP_USERNAME = "your-sending-address@gmail.com"
SMTP_PASSWORD = "your-16-character-app-password"
SMTP_FROM_EMAIL = "your-sending-address@gmail.com"
SMTP_USE_TLS = true

# Optional alternative: Transactional Resend API
# RESEND_API_KEY = "re_xxxxxxxxxxxx"
```

#### Option B: Environment Variables (`.env`)
For local execution, Docker, or self-hosted servers, add these variables to your `.env` file:
```bash
BUG_REPORT_TO_EMAIL=your-email@example.com
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USERNAME=your-sending-address@gmail.com
SMTP_PASSWORD=your-app-password
SMTP_FROM_EMAIL=your-sending-address@gmail.com
SMTP_USE_TLS=true
```

### Safe Testing Procedure
1. If email variables are **not configured**, clicking **Submit Report** safely warns the user that delivery is unconfigured, displays the exact missing configuration keys, and preserves the user's form input so nothing is lost.
2. When configured, submitting a test report sends an email with the subject:
   `[HealthRAG Bug Report] [Issue Type] Short Title`
   and displays a green confirmation containing a unique reference ID (e.g. `HRAG-BUG-A1B2C3D4`).
3. Automated regression tests (`tests/test_bug_report.py`) use mocked providers and never send real outbound emails.

### Provider Quotas (checked 2026-12-06; providers may change them)
- **Gmail SMTP (with App Password):** About 500 messages/day for personal accounts. This figure comes from third-party SMTP documentation, not a Google page; treat it as approximate and check Google's current limits.
- **Brevo (formerly Sendinblue):** Free plan includes 300 emails/day (Brevo help center).
- **Resend Transactional API:** Free plan includes 100 emails/day and 3,000 emails/month (Resend docs).
- **HealthRAG Rate Limits:** Enforces a 20-second cooldown between submissions and a maximum of 5 reports per session to protect against inbox flooding.

---

## 6. Evaluation Harness & Testing Methodology

HealthRAG includes an evaluation framework (`eval/evaluate_system1.py`) supporting two distinct modes:

### Mode A: Deterministic Scenario Simulation (Default / Offline)
Executes synthetic scenario cases to verify pipeline routing, decision branching, bounded expansion, and safe abstention logic without incurring API fees or network flakiness.

```bash
python -m eval.evaluate_system1
```

*Note: Simulation outputs are strictly for architectural logic verification and do NOT represent empirical benchmark measurements.*

### Mode B: Live API Evaluation (`--live`)
Executes real end-to-end RAG retrieval, real System 1 decision calls (OpenJev/JevModel/Laya), and real System 2 LLM generation (Groq/OpenAI), measuring actual wall-clock latency and live model completions.

```bash
python -m eval.evaluate_system1 --live
```
*(Requires `SYSTEM1_API_KEY` and `GROQ_API_KEY` or `OPENAI_API_KEY`; `SYSTEM1_DEFAULT_PROVIDER` selects `codiv`, `jevmodel` or `laya`. These variables are read only by the evaluation script, never by the app.)*

### Proxy Metric Definitions & Disclaimers

> [!IMPORTANT]
> - **Proxy Keyword Correctness:** Evaluates whether predefined substring tokens appear in the generated output. It does **not** measure clinical accuracy, medical correctness, or diagnostic soundness.
> - **Proxy Token Overlap Faithfulness:** Measures unigram lexical overlap between generated response tokens and the actual evidence context chunks retrieved and used (accounting for expanded retrieval when retried). It is a lexical proximity heuristic, **not** clinically validated faithfulness or evidence grounding.
> - **No Medical Accuracy Claims:** Neither scenario simulations nor live proxy runs prove clinical efficacy, diagnostic safety, or complete elimination of hallucinations.

### Architectural Logic Verification Scenarios

| Scenario Category | Test Focus | Baseline Behavior (Ungated) | Gated Behavior (System 1 + 2) |
| :--- | :--- | :--- | :--- |
| **Answerable (Cases 1 & 2)** | Hemoglobin values & reference ranges | Generates answer | Passes gate -> System 2 generates answer |
| **Absent Metrics (Cases 3 & 4)** | Unmeasured lab tests (potassium, CT) | Tends to fabricate normal values | Insufficient evidence -> Safely abstains |
| **Partial Evidence (Case 5)** | Mentions condition, missing dosage | Suggests ungrounded dosages | Insufficient evidence -> Safely abstains |
| **Ambiguous Scope (Case 6)** | Normality check on lab values | Generates answer | Passes gate -> System 2 generates answer |
| **Contradictory / Noise (Case 7)** | Differential diagnosis list | Guesses specific diagnosis | Insufficient evidence -> Safely abstains |
| **Provider Failure (Case 8)** | HTTP 429 / Timeout | N/A | Conservative safety halt (no bypass) |

---

## 7. Technology Stack

- **Backend:** FastAPI, Uvicorn, Pydantic v2, HTTPX
- **Frontend:** Streamlit with custom CSS and live metrics telemetry
- **System 1 Decision Models:** OpenJev (`openjev-latest`), TypeSafe Jev (`typesafe/jev-1.13`), Laya Studio (Automatic routing)
- **System 2 LLM Orchestration:** LangChain, LangChain-Groq, LangChain-OpenAI, LangChain-Google-GenAI (default models: `openai/gpt-oss-120b`, `gpt-6-luna`, `gemini-3.8-flash`)
- **Search & Vector Storage:** ChromaDB (Local persistent), HuggingFace Embeddings (`sentence-transformers/all-MiniLM-L6-v2`), Rank-BM25
- **Document Processing:** PyMuPDF, Tesseract OCR fallback

---

## 8. Quickstart Guide

### 1. Installation

Scanned-PDF OCR requires the Tesseract system executable in addition to the Python package. On Ubuntu/Debian, install it with `sudo apt-get install tesseract-ocr`; on Windows, install Tesseract and set `TESSERACT_CMD` to its executable path if it is not on `PATH`. Streamlit Community Cloud can install the Ubuntu package from the repository's `packages.txt`.

```bash
git clone https://github.com/Giresh-458/Healthcare-Document-RAG-Assistant.git
cd Healthcare-Document-RAG-Assistant

# Virtual environment (Python 3.11, as used by CI and the Docker image)
python -m venv venv
venv\Scripts\activate    # Windows
# source venv/bin/activate  # Linux/Mac

# Install pinned dependencies
pip install -r requirements.txt
```
On Linux, `pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt -c constraints.txt` installs exactly the package versions used by the Docker image and CI (`constraints.txt` pins every transitive dependency; it explains how to regenerate it).

### 2. Environment Configuration
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Provider API keys are entered per session in the Streamlit sidebar; the app does not read server-side provider keys. `.env` holds deployment settings (`APP_API_TOKEN`, model overrides, limits, storage paths, bug-report email). `SYSTEM1_API_KEY`, `GROQ_API_KEY` and `OPENAI_API_KEY` are read only by `python -m eval.evaluate_system1 --live`.

### 3. Running Backend & Frontend
Terminal 1 (FastAPI backend, local development):
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2 (Streamlit UI):
```bash
streamlit run streamlit_app.py
```

Or start both with `python run.py`. `streamlit_standalone.py` is a single-process variant that calls the RAG code directly, without the FastAPI backend.

"Load Demo Report" indexes `sample_documents/hemoglobin-report-format.pdf`, a synthetic one-page lab report with fictional names (hemoglobin 14 g/dl, reference 13 - 17).

### 4. Running Regression Tests
```bash
pip install -r requirements-test.txt
python -m pytest
```
CI (`.github/workflows/tests.yml`) also builds and health-checks the Docker image, and runs `pip-audit` against `constraints.txt`. The workflow file lists each ignored advisory and why it does not apply.

---

## 9. Production Deployment

### Docker (single container: API + UI)
```bash
docker build -t healthrag .
docker run -d --name healthrag -p 8501:8501 \
  -e AUTH_ENABLED=true \
  -e AUTH_SECRET_KEY="$(openssl rand -hex 32)" \
  -e AUTH_BOOTSTRAP_USERNAME="admin" \
  -e AUTH_BOOTSTRAP_PASSWORD="choose-a-long-passphrase" \
  -v healthrag-data:/app/data \
  healthrag
```
The image runs as a non-root user, installs CPU-only PyTorch, bakes in the `all-MiniLM-L6-v2` embedding model (no Hugging Face Hub calls at runtime), and defines a `HEALTHCHECK` covering both the API (`/health`) and Streamlit (`/_stcore/health`). Uploads, the Chroma index and metrics live in `/app/data`; mount a volume there. `.dockerignore` keeps `.env`, `venv/`, `.git/` and local data out of the image.

The API binds to `127.0.0.1` inside the container (`BACKEND_HOST`), so only the Streamlit port is reachable. Set `BACKEND_HOST=0.0.0.0` and publish `BACKEND_PORT` only if another client must call the API directly, and then set `APP_API_TOKEN` and put HTTPS in front of it.

### Docker Compose with TLS (recommended)
`docker-compose.yml` adds a Caddy reverse proxy with automatic HTTPS in front of the app, keeps the app and API off the host's ports, and passes real client addresses through for rate limiting: `cp .env.example .env`, set `DOMAIN`, `AUTH_SECRET_KEY` and the bootstrap user, then `docker compose up -d --build`. [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) covers certificates, trusted proxies, encrypting the data volume, encrypted backups and day-to-day operation. CI builds the stack and checks TLS, the HTTP redirect, security headers and that the app is not reachable directly.

### Checklist before exposing a deployment to other people
- Set `AUTH_ENABLED=true` (login is off by default; `docker-compose.yml` sets it for you), set `AUTH_SECRET_KEY`, and create the first user (`AUTH_BOOTSTRAP_*` or `python -m app.auth create-user`). Remove `AUTH_BOOTSTRAP_PASSWORD` from the environment afterwards. `APP_API_TOKEN` is an optional extra gate for the API.
- Terminate TLS in front of Streamlit (reverse proxy or platform TLS). API keys typed in the sidebar travel in request bodies.
- Mount persistent storage for `/app/data`, and back it up if the index matters.
- Keep `LOG_LEVEL=INFO` or higher.
- Use synthetic or de-identified documents only (see Section 4).
- Decide on `RETENTION_DAYS` (default `0` keeps uploads forever) and review the rate limits below.

### Operational controls
- **Rate limits.** `/ask`, `/upload` and `/system1/test` (and the same actions in `streamlit_standalone.py`) are limited per session and globally, in requests per minute: `RATE_LIMIT_ASK_PER_SESSION`/`RATE_LIMIT_ASK_GLOBAL` (10/120), `RATE_LIMIT_UPLOAD_PER_SESSION`/`RATE_LIMIT_UPLOAD_GLOBAL` (20/120), `RATE_LIMIT_SYSTEM1_TEST_PER_SESSION`/`RATE_LIMIT_SYSTEM1_TEST_GLOBAL` (5/30). A blocked API request gets HTTP 429 with `Retry-After`; `0` disables a limit. State is in memory per process, and session IDs are chosen by the client, so the global limits are what actually cap total provider spend.
- **Authentication.** Accounts live in a SQLite file (`AUTH_DB_PATH`, default `data/auth.db`). Registration is closed by default (`ALLOW_REGISTRATION=false`). Create the first user with `AUTH_BOOTSTRAP_USERNAME` / `AUTH_BOOTSTRAP_PASSWORD` (used once, when no user exists) or `python -m app.auth create-user NAME` (also `disable-user` / `enable-user`). The API exposes `POST /auth/login` (returns a bearer token), `GET /auth/me`, `POST /auth/password` and, when enabled, `POST /auth/register`; failed logins are rate limited per client IP (`RATE_LIMIT_LOGIN_PER_IP`) as well as locked per account. Passwords need at least `AUTH_MIN_PASSWORD_LENGTH` (12) characters. Set `AUTH_SECRET_KEY` (32+ characters) to sign tokens; without it a random key is generated once in `data/.auth_secret`, which is fine for one instance only. Signing in again is required after a page reload (the token lives in the Streamlit session, not in a cookie).
- **Real patient data: strict privacy mode.** `PRIVACY_MODE=strict` makes the application refuse to start unless it is configured to keep patient text on your own servers: only a local model server is allowed (no external AI providers, no System 1 gate, no telemetry, no bug-report email), stored PDFs and text are AES-256-GCM encrypted (`DATA_ENCRYPTION_KEYS`), retention is mandatory, users must accept a versioned privacy notice, and every security-relevant event goes into a tamper-evident audit trail that refuses actions it cannot record. Users can download their data and delete their account from the sidebar. `docker-compose.local-only.yml` runs the app with no route to the internet. **This provides safeguards; it does not make a deployment compliant or the answers clinically safe.** Read [docs/PRIVACY_AND_COMPLIANCE.md](docs/PRIVACY_AND_COMPLIANCE.md), including what remains your responsibility, before using real patient documents.
- **Single sign-on (OpenID Connect).** Set `OIDC_ENABLED=true` with your provider's issuer, client ID/secret and redirect URI (`https://<host>/oauth2callback`) and the sign-in page offers a "Sign in with ..." button next to the password form. Streamlit performs the standard authorization-code flow with PKCE, state and nonce and validates the ID token; the app then decides who is admitted. **Fail closed:** you must list `OIDC_ALLOWED_EMAIL_DOMAINS` and/or `OIDC_ALLOWED_EMAILS` (exact matches, never suffixes) or set `OIDC_ALLOW_ANY_USER=true` on purpose, the email must be verified, and the token's issuer must equal `OIDC_ISSUER`. A user is created on first sign-in and linked by the provider's issuer and subject, never by email, so an address at the provider can not take over an existing local account of the same name. SSO accounts have no password. A user removed at the provider loses access once their provider login is older than `OIDC_MAX_SESSION_HOURS` (default 8); disable the account to cut access sooner. SSO needs `AUTH_SECRET_KEY`. `LOCAL_LOGIN_ENABLED=false` makes SSO the only way in (keep at least one way to reach the identity provider, or you will lock yourself out). Details, provider examples and the trust model: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#single-sign-on-openid-connect).
- **Data ownership.** Every upload, search, PDF view and deletion is filtered by the owner key of the signed-in user (a prefix plus a random 128-bit user ID). Reloading the page no longer loses access: sign in again to see the same uploads. They stay on the server until you delete them or `RETENTION_DAYS` (off by default) removes them. In legacy mode (`AUTH_ENABLED=false`) the API instead requires a client `session_id` of 16-64 characters of `A-Z a-z 0-9 - _` (HTTP 422 when missing, 400 when malformed).
- **Login rate limits and proxies.** `RATE_LIMIT_LOGIN_PER_IP` counts the address the API sees. In the single-container setup that is the Streamlit server (`127.0.0.1`) for every user, so it acts as one shared cap on sign-ins; the per-account lockout is the control that tells users apart. Behind a reverse proxy, start uvicorn with `--proxy-headers` and `--forwarded-allow-ips` set to the proxy so real client addresses are used. Lockout also means someone who knows a username can lock that account for `AUTH_LOCKOUT_MINUTES`; an administrator can clear a lock early with `python -m app.auth enable-user NAME`.
- **Audit log.** The `healthrag.audit` logger writes one line per login, failed login, lockout, password change, upload, question and deletion with the user ID and document ID, never passwords, questions, answers or document text.
- **Response hardening.** Responses carry `Cache-Control: no-store` (except `/health`), `X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`; request bodies over 1 MB (uploads: `MAX_UPLOAD_BYTES` + 1 MB) are rejected with 413 when the client declares the size.
- **Conversation memory.** Within a browser session the model sees the 3 previous question/answer exchanges, so follow-ups like "and the reference range?" work. History is kept only in the browser session and is lost on reload.
- **Number check on answers.** Every number in a model answer must appear in the document excerpts it was given (or in the question). Otherwise the answer is marked low confidence and ends with a warning listing the unsupported numbers. This catches invented or converted lab values; it does not verify wording, so answers still need checking against the cited pages.
- **Start-up warm-up.** The API loads the embedding model in a background thread at start (`WARMUP_EMBEDDINGS=true`, the default), so the first upload or question does not wait for it. PDF parsing, OCR and embedding run on worker threads, so a slow upload does not stall other requests.
- **Deletion.** `DELETE /documents/{document_id}?session_id=...` removes one upload's indexed chunks and stored PDF, only within that session (404 otherwise). Both UIs have a "Delete this upload" button in the Document Viewer.
- **Retention.** With `RETENTION_DAYS=N` (N > 0), uploads older than N days are deleted hourly by the API, and at most hourly by the standalone UI. Chunks indexed before upload times were recorded are timestamped on the first purge, from their stored PDF's file date when it exists, otherwise from the time of that purge (so they are never deleted earlier than their real age allows).
- **Logs and tracing.** Every API response carries `X-Request-ID` (a safe incoming value is echoed, otherwise one is generated). One access-log line per request records method, path, status, duration and request ID, never query strings or bodies. `metrics_log.jsonl` stores timings and counts only, never question or answer text, and rotates at `METRICS_MAX_BYTES` (5 MB).

### Known limitations (not solved by this repository)
- **Basic identity features only.** Sign-in is local passwords and/or one OpenID Connect provider. There is no MFA of its own (enforce it at your identity provider), password-reset email, group- or role-based access, or admin/sharing model: every user sees only their own documents. Access is limited by email address or domain, not by provider groups.
- **Not a compliant service.** Authentication does not make the app HIPAA-ready: document text still goes to third-party LLM providers, redaction is best-effort, and stored files and the index are not encrypted by the application (use disk or volume encryption).
- **Single-node storage.** Chroma runs embedded (`PersistentClient`) with a local directory; run one replica per data volume.
- **Do not run Chroma as a network server with this version.** chromadb 1.5.9 has open advisories (CVE-2026-45829, CVE-2026-45833, CVE-2026-45830, CVE-2026-45831; no fixed release as of 2026-12-06) in its HTTP server. This app embeds Chroma in-process and is not affected; switching to `chromadb.HttpClient` with a Chroma server would be.
- **Rate limits are per process.** Several API replicas multiply the effective limits; enforce limits at a shared proxy in that case.
- **System 1 provider contracts are third-party and can change.** They were re-checked on 2026-12-06; free tiers, limits and response shapes may change without notice.

---

## 10. Clinical & Regulatory Disclaimer

HealthRAG is an experimental prototype for research and evaluation. It is **not** a certified medical device and is **not** intended for primary diagnosis, treatment planning, or acute clinical decision-making. Always consult a licensed physician or healthcare professional for clinical advice.

---

## 11. License

Released under the [MIT License](LICENSE).
