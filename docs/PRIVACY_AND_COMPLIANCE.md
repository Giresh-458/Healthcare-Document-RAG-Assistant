# Privacy and compliance guide

This guide is for running HealthRAG with **real patient documents**. Read the next section first.

## What this is, and what it is not

The application includes technical safeguards that help an organisation meet privacy obligations (India's Digital Personal Data Protection Act, 2023, and similar laws). **Using them does not make a deployment compliant, and nothing here is legal advice.** Compliance is a property of your organisation's whole programme: the legal basis for processing, contracts, risk assessment, access governance, staff training, incident response, and the clinical safety of what the software says. The software cannot supply those.

Before going live with real patient data, your organisation still has to do the things in [Your responsibilities](#your-responsibilities).

## Strict privacy mode

`PRIVACY_MODE=strict` turns the safeguards into hard requirements. The application **refuses to start** unless they are configured, and refuses the actions they forbid.

| Safeguard | What strict mode enforces | Setting |
|---|---|---|
| Patient text stays on your servers | Only the `local` model provider is accepted, by the engine and the API. External providers and the System 1 gate (an external service) are refused. The model server must be on loopback, a private network, or a single-label host name. | `LOCAL_LLM_BASE_URL`, `LOCAL_LLM_MODEL` |
| Nothing phones home | No Chroma or Hugging Face telemetry; the embedding model must already be on disk (offline); the UI loads no external fonts; the bug-report email is disabled. | automatic |
| Encryption at rest | Uploaded PDFs and all stored text are AES-256-GCM encrypted, bound to their owner and document; unencrypted records are refused. | `DATA_ENCRYPTION_KEYS` |
| Accounts | Authentication must be on. | `AUTH_ENABLED=true` |
| Storage limitation | You must decide a retention period; older documents are deleted automatically. | `RETENTION_DAYS` > 0 |
| Notice and consent | Users must accept the current privacy notice, which is versioned and asks again when its text changes. A contact for questions and complaints is required. | `REQUIRE_CONSENT`, `PRIVACY_CONTACT` |
| Accountability | Every sign-in, question, upload, deletion, export and erasure (and every refused erasure) is written to a tamper-evident log signed with its own keys. If an event cannot be recorded, it does not happen. | `AUDIT_KEYS`, `AUDIT_DB_PATH` |
| Real secrets | The signing secret must be set explicitly, and the audit keys must exist, so neither lives next to the data. | `AUTH_SECRET_KEY`, `AUDIT_KEYS` |
| Safe logs | No tracebacks for failed questions (provider errors can quote the prompt); no DEBUG logging. | `LOG_LEVEL` |

For a deployment where the application itself has **no route to the internet**, use `docker-compose.local-only.yml` (below).

## Setting it up

1. **Run a model server you control.** Any server that speaks the OpenAI chat API works: [Ollama](https://ollama.com), vLLM, llama.cpp's server, LM Studio. Choose a model suited to document question-answering and **validate it yourself** (see [Answer quality](#answer-quality)). The Compose override can run Ollama for you.
2. **Create keys and secrets.**
   ```bash
   python -m app.crypto generate-key      # DATA_ENCRYPTION_KEYS  (store it in a secrets manager, not next to the data)
   python -m app.crypto generate-key      # AUDIT_KEYS  (a different key; keep it OUTSIDE the data directory, on another system if you can)
   openssl rand -hex 32                   # AUTH_SECRET_KEY
   openssl rand -hex 32                   # OIDC_COOKIE_SECRET, if you use single sign-on
   ```
3. **Configure** `.env` (see `.env.example`): `PRIVACY_MODE=strict`, `LOCAL_LLM_MODEL`, `LOCAL_LLM_BASE_URL`, `DATA_ENCRYPTION_KEYS` (or `DATA_ENCRYPTION_KEYS_FILE` for a mounted secret), `AUDIT_KEYS` (or `AUDIT_KEYS_FILE`), `RETENTION_DAYS`, `PRIVACY_CONTACT`, `ORGANISATION_NAME`, `AUTH_SECRET_KEY`, and the first user (`AUTH_BOOTSTRAP_*`).
4. **Replace the notice template.** The built-in text describes how the software behaves. Have your legal team review it and, where the law needs more, supply your own with `PRIVACY_NOTICE_FILE`.
5. **Start it**, fully isolated:
   ```bash
   docker compose -f docker-compose.yml -f docker-compose.local-only.yml --profile local-llm up -d --build
   ```
   The app and the model server sit on internal-only networks with no route out; only Caddy can reach the internet (for certificates). Load the model into the model server's volume once, as described at the top of `docker-compose.local-only.yml`.
6. **Check it.** `docker compose logs app` should show no configuration errors; sign in; confirm the sidebar offers only the local model and no System 1 or bug-report controls; upload a synthetic report and ask a question.

Single sign-on can be used in strict mode, but the app then needs a network route to your identity provider, which the local-only override deliberately removes. Either run the identity provider on a network the app can reach, or add a narrowly scoped route and firewall rule for it.

## What it does about the usual obligations

A rough map for a conversation with your legal team (the obligations named are typical of data-protection laws such as the DPDP Act; confirm the exact requirements that apply to you).

| Typical obligation | What the software provides | What remains for you |
|---|---|---|
| Notice and consent before processing | Versioned notice, explicit acceptance recorded per user and per version, re-asked when the text changes. Users can use export/erase without agreeing first. | The legal text, lawful basis, language(s), and handling of people who cannot consent themselves (children, guardians). |
| Purpose limitation | Documents are used only to answer that user's questions; nothing is shared or sent out in strict mode. | Policy and contracts that keep it that way. |
| Reasonable security safeguards | Encryption at rest, authentication, per-user isolation, lockout, rate limits, TLS (with the Compose setup), signed audit trail. | Disk encryption beneath it, key management, patching, network controls, penetration testing, monitoring. |
| Storage limitation / erasure | Automatic deletion after `RETENTION_DAYS`; users can delete individual documents or their whole account. | Choosing the period; deleting backups on the same schedule. |
| Right to access a copy | "Your data" → download: documents, a manifest and the user's own activity. | Responding to requests that arrive another way; identity checks for them. |
| Right to erasure / consent withdrawal | "Your data" → delete account, or `python -m app.auth erase-user NAME` for an administrator. | Backups, and records you must keep by law (the audit trail keeps only a pseudonymous ID). |
| Right to correction | Not automated: documents are never edited. | A process: the user deletes and re-uploads a corrected document. |
| Grievance redress | A required contact shown in the notice. | Actually staffing and answering it within the time the law sets. |
| Breach detection and notice | Tamper-evident log; failed sign-ins, lockouts and refusals are recorded. | Monitoring and alerting, an incident-response plan, and notifying regulators and individuals. |
| Accuracy | The answer must cite the documents; numbers that do not appear in them are flagged. | See [Answer quality](#answer-quality). |
| Data location | In strict mode all processing is on servers you choose. | Choosing where those servers are. |

## Day-to-day operations

- **Verify the audit trail regularly** and keep its head somewhere the application cannot write:
  ```bash
  python -m app.audit head                              # record this output elsewhere (a different system)
  python -m app.audit verify --expect-head <recorded>   # later: detects edits, deletions and removed newest entries
  python -m app.audit export --since 2026-01-01         # for investigations or regulators
  ```
  Whoever holds both `AUTH_SECRET_KEY` and the database file could rewrite the log, so protect both.
- **Rotate the encryption key:** put the new key first in `DATA_ENCRYPTION_KEYS` and keep the old one after it, stop the app, run `python -m app.rekey`, restart, then remove the old key **only if rekey reported no failures** (it exits non-zero otherwise). It re-encrypts every text chunk and every stored file, including files whose index entries are gone, and refreshes the duplicate-upload fingerprints. Keep a copy of every key that can still decrypt a backup.
- **Encrypting data stored before encryption was switched on:** start the app with encryption configured, stop it, and run `python -m app.rekey` (it can read plain data; run it only on data you trust). While keys are configured the app **refuses** plain stored values, because a plain value in an encrypted store is either forged or left over; `DATA_ENCRYPTION_ALLOW_PLAINTEXT=true` exists only to let the app read older data during a migration window, and strict mode rejects it.
- **Rotate the audit key:** put the new key first in `AUDIT_KEYS` and keep the old ones; every entry carries the ID of the key that signed it, so old entries keep verifying. Removing an old key makes the entries it signed fail verification with a message naming the key. Rotating `AUTH_SECRET_KEY` does not affect a trail that has its own `AUDIT_KEYS`.
- **Back up** the data volume, `auth.db`, `audit.db` and the keys, **separately and encrypted**. Without the keys the data is unreadable; backups must follow your retention period too.
- **Handle requests:** most people use the "Your data" panel. For erasure on someone's behalf, an administrator runs `python -m app.auth erase-user NAME`. There is deliberately no admin screen for reading another person's documents, so for an access request ask the person to use the panel; if you must produce an export yourself, script `app.data_rights.build_export` under your own access-control procedure and record who did it.
- **Changing the notice** asks everyone to accept again at their next use.
- **Offboarding staff:** `python -m app.auth disable-user NAME` takes effect immediately; with single sign-on also remove them at the identity provider.

## Answer quality

This is a document question-answering aid that uses a language model. **Its answers can be wrong.** The application checks that numbers it states appear in the cited documents and flags those that do not, refuses ambiguous multi-patient questions, and always shows its sources, but none of that proves an answer is correct. Smaller local models are usually less reliable than large hosted ones, especially at following the "answer only from the document" instruction.

Before using it for anything that touches care decisions: evaluate the chosen model on representative documents with clinician review, define what it may and may not be used for, keep a human responsible for every decision, and re-evaluate when the model, prompts or document types change. The in-app token-overlap numbers are rough diagnostics, not accuracy measures.

## Known limits

- **Not everything is encrypted by the application.** The index keeps file names, patient labels, report IDs and dates, and the names of detected terms in the clear, plus the embedding vectors (which can leak information about the text). Use disk or volume encryption as well, and treat the data directory as sensitive.
- **Plaintext exists briefly:** an upload is written unencrypted to a temporary file while it is read, and text is in memory while it is processed or shown. Put the upload directory on encrypted storage, disable or encrypt swap, and restrict who can log in to the host.
- **The viewer sends the PDF to the browser** (as an in-page document), so it exists in the user's browser memory and is subject to their device's security.
- **PHI redaction is best-effort pattern matching** and is not de-identification. Do not rely on it.
- **No roles or sharing.** Each user sees only their own documents. There is no administrator interface for reading others' documents (deliberately), and no team or care-group access model.
- **No multi-factor authentication of its own;** enforce it at your identity provider.
- **Single instance.** Rate limits, caches and the embedded index are per process.
- **Removing the newest audit entries** cannot be detected from the log alone; keep the recorded head elsewhere. Whoever holds the audit keys and the database file can rewrite the log, so keep the keys away from the data volume (in standard mode, without `AUDIT_KEYS`, the key is derived from `AUTH_SECRET_KEY` and a generated `.auth_secret` file sits in the data directory).
- **A stolen sign-in token can erase an account.** Erasure asks local-password users for their password (wrong guesses count towards lockout and are logged), but a single sign-on user has no password: anyone holding their live token who knows their username can erase their documents. Tokens expire after `AUTH_TOKEN_TTL_HOURS`; keep that short for sensitive deployments, and protect devices and the network (TLS).
- **Search caches** are emptied when documents are deleted, erased or expire, but while a document exists, the words of its chunks are held in memory by the search index. A memory dump of the running application would contain them.
- **The local model is unvalidated software you operate:** keep it updated, on an internal-only network, and do not expose its port.

## Your responsibilities

A starting checklist (not exhaustive). Items the software cannot do for you:

- [ ] Identify your role (for example data fiduciary/controller) and the law(s) that apply, and confirm whether you fall into any stricter category.
- [ ] Lawful basis, reviewed privacy notice (in the languages your users need), and a process for withdrawal of consent.
- [ ] A data-protection / risk assessment of this system, a record of what data it holds and where, and a named person for privacy questions and complaints.
- [ ] Agreements with whoever hosts the servers or provides support, covering confidentiality and security.
- [ ] Hosting security: encrypted disks, patched hosts, firewalls (only 80/443 open), key management with access controls, and encrypted, access-controlled backups.
- [ ] Clinical validation of the model and a written statement of permitted use (above).
- [ ] Access governance: who gets accounts, how leavers are removed, periodic review.
- [ ] Monitoring and alerting on the logs, an incident-response and breach-notification plan, and a rehearsal of restoring from backup.
- [ ] An independent security review or penetration test before go-live, and again after significant changes.
- [ ] Training for the people who will upload documents (synthetic data first; never paste patient data into support requests).
