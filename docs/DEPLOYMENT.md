# Deploying HealthRAG with TLS

`docker-compose.yml` runs two containers:

```
browser ──HTTPS──▶ Caddy (80/443) ──HTTP──▶ app (Streamlit :8501) ──localhost──▶ API (:8000)
                      │                          │
                      │                          └─ /app/data  (uploads, index, accounts)
                      └─ /data  (TLS keys)
```

Only Caddy publishes ports. Streamlit is reachable only through it, and the API listens on the app container's loopback address, so nothing can call it directly.

For real patient data also read [PRIVACY_AND_COMPLIANCE.md](PRIVACY_AND_COMPLIANCE.md) and use `docker-compose.local-only.yml`, which removes the app's route to the internet. This setup adds transport security and real client addresses. It does **not** make the application HIPAA-compliant: document text still goes to the LLM providers you configure, redaction is best-effort, and the application does not encrypt what it stores (see [Encrypting the data volume](#encrypting-the-data-volume)). Use synthetic data unless you have addressed those points separately.

## Quick start

```bash
cp .env.example .env
```

Edit `.env`:

| Setting | Value |
|---|---|
| `DOMAIN` | Your DNS name, e.g. `healthrag.example.org`. Leave `localhost` to test locally. |
| `AUTH_SECRET_KEY` | `openssl rand -hex 32`. Compose refuses to start without it. |
| `AUTH_BOOTSTRAP_USERNAME` / `AUTH_BOOTSTRAP_PASSWORD` | The first account (12+ character password). Created once, when no user exists. |

```bash
docker compose up -d --build
docker compose logs -f app     # wait for "Embedding model ready"
```

Open `https://<DOMAIN>/` and sign in. Afterwards **remove `AUTH_BOOTSTRAP_PASSWORD` from `.env`** and run `docker compose up -d` again; add more users with

```bash
docker compose exec app python -m app.auth create-user alice
docker compose exec app python -m app.auth disable-user alice    # or enable-user (also clears a lockout)
```

`ALLOW_REGISTRATION=true` in `.env` lets anyone who can reach the site create an account; leave it off unless that is what you want.

## TLS

Caddy handles certificates; `deploy/Caddyfile` is the whole configuration.

- **Public DNS name** (`DOMAIN=healthrag.example.org`): Caddy gets and renews a Let's Encrypt certificate automatically. Ports 80 and 443 (TCP) must be reachable from the internet and the name must resolve to this host. Port 80 only redirects to HTTPS and answers the certificate challenge.
- **`DOMAIN=localhost`** (default): Caddy issues certificates from its own local CA. Browsers warn until you trust that CA (`docker compose cp caddy:/data/caddy/pki/authorities/local/root.crt .` and install it). Fine for testing.
- **Your own certificate** (internal CA, purchased certificate): mount the files read-only into the `caddy` service, for example `./certs:/etc/caddy/certs:ro`, and add `tls /etc/caddy/certs/fullchain.pem /etc/caddy/certs/privkey.pem` inside the site block of `deploy/Caddyfile`.
- **TLS terminated elsewhere** (cloud load balancer): either keep Caddy and let the balancer pass TCP through, or remove Caddy and read the next section carefully.

HSTS is sent with a one-year lifetime. Once a name has been served over HTTPS, browsers will refuse plain HTTP for it for that long, so do not test with a domain you still need over HTTP.

## Single sign-on (OpenID Connect)

Let people sign in with your organisation's identity provider instead of a local password. Local accounts keep working side by side unless you set `LOCAL_LOGIN_ENABLED=false`.

### 1. Register the app with your provider

Create an OpenID Connect **web application** (authorization code flow) and register this exact redirect URI: `https://<DOMAIN>/oauth2callback`. Note the client ID and client secret. Then:

| Provider | `OIDC_ISSUER` | Notes |
|---|---|---|
| Microsoft Entra ID | `https://login.microsoftonline.com/<tenant-id>/v2.0` | Use your tenant ID, not `common`, or the issuer will not match. Entra does not send `email_verified`: for a single-tenant app set `OIDC_REQUIRE_EMAIL_VERIFIED=false`, and make sure the `email` claim is enabled for the app. |
| Google | `https://accounts.google.com` | Any Google account can authenticate, so you **must** set `OIDC_ALLOWED_EMAIL_DOMAINS` or `OIDC_ALLOWED_EMAILS`. Google sends `email_verified`. |
| Okta | `https://<org>.okta.com` or `https://<org>.okta.com/oauth2/default` | Use exactly the issuer shown in the authorization server's metadata. |
| Keycloak | `https://<host>/realms/<realm>` | |

Any provider that publishes `<issuer>/.well-known/openid-configuration` and puts the same `iss` in its ID tokens works.

### 2. Configure

In `.env` (Compose passes it to the app):

```
OIDC_ENABLED=true
OIDC_PROVIDER_NAME=Contoso SSO
OIDC_ISSUER=https://login.microsoftonline.com/<tenant-id>/v2.0
OIDC_CLIENT_ID=...
OIDC_CLIENT_SECRET=...
OIDC_REDIRECT_URI=https://healthrag.example.org/oauth2callback
OIDC_COOKIE_SECRET=<openssl rand -hex 32>
OIDC_ALLOWED_EMAIL_DOMAINS=contoso.com
AUTH_SECRET_KEY=<openssl rand -hex 32>   # required with SSO, see section 4
```

The app refuses to start when a setting is missing or unsafe: the issuer or redirect URI is not `https://` (plain `http://` is accepted only for the host `localhost` / `127.0.0.1` itself, for local testing), the redirect URI does not end in `/oauth2callback`, the cookie secret is under 32 characters, `AUTH_SECRET_KEY` is not set, or `OIDC_ALLOW_ANY_USER` is combined with an allow-list. `docker compose up -d` and `python run.py` write Streamlit's `[auth]` settings to `<DATA_DIR>/.streamlit-secrets.toml` (owner-only) and point Streamlit at it. Streamlit's usual secrets files (`~/.streamlit/secrets.toml` and `.streamlit/secrets.toml`) are listed first and keep working; if one of them already has an `[auth]` section, that one is used and nothing is generated. The file paths must not contain spaces (Streamlit splits the setting on whitespace), and `run.py` stops with an explanation if they do. If you start Streamlit yourself (`streamlit run ...`) or deploy on Streamlit Community Cloud, generate the section with `python -m app.oidc secrets` and put it in `.streamlit/secrets.toml` (or the Cloud secrets editor), and set the `OIDC_*` variables as well.

### 3. Who is let in

Authenticating at the provider only proves who someone is; this deployment decides who may use it. Every sign-in must pass all of these:

1. The ID token's `iss` equals `OIDC_ISSUER`, and it carries a subject.
2. The email is verified by the provider (`OIDC_REQUIRE_EMAIL_VERIFIED`).
3. The email address is listed in `OIDC_ALLOWED_EMAILS`, or its domain is **exactly** one of `OIDC_ALLOWED_EMAIL_DOMAINS` (`alice@corp.example.evil.com` does not match `corp.example`, nor does a subdomain).
4. Or you set `OIDC_ALLOW_ANY_USER=true`, which admits everyone the provider authenticates. Do that only if the provider itself is restricted to your organisation. It cannot be combined with a list: the app refuses to start, and a list always takes precedence.

With no list and no `OIDC_ALLOW_ANY_USER`, nobody is admitted. Refusals show the user a reason and are written to the audit log (`sso_denied`).

The first successful sign-in creates a local account named after the email address and links it to the provider's issuer and subject. It is **never** matched to an existing account by email, so owning an address at the provider does not hand over a local account of the same name (a clash gets a `-sso` suffix). SSO accounts have no password. Users and their documents are the same objects as for local accounts: disable one with `python -m app.auth disable-user NAME`.

### 4. How it works, and what is trusted

```
browser ─▶ Streamlit ◀──▶ identity provider      (authorization code + PKCE, state, nonce; ID token validated by Streamlit)
              │
              └─ POST /auth/oidc/exchange  (API, loopback)  ─▶ access token for the same API as local sign-in
```

- Streamlit validates the provider's tokens and keeps a signed sign-in cookie. The API cannot see the ID token, so the UI passes the verified claims to `/auth/oidc/exchange` together with a **service secret** derived from `AUTH_SECRET_KEY`. Without that secret the endpoint answers 401 and mints nothing. The API applies the allow-list itself, so a bug in the UI cannot widen it.
- The service secret proves the caller is this deployment's own UI. **Keep the API private** (Compose does: it listens on the container's loopback) and keep `AUTH_SECRET_KEY` secret and identical for the UI and the API. The app will not start with SSO enabled unless `AUTH_SECRET_KEY` is set, because a key generated separately on each side would not match, and a half-written key file must never be used. Anyone who holds the secret and can reach the API can sign in as any identity the allow-list admits.
- Signing out also ends the Streamlit sign-in cookie, so the next visit does not sign straight back in. It does not end the session at the provider (they may still be signed in there).
- **How long a session lasts, and removing someone.** Streamlit keeps its sign-in cookie for 30 days and never asks the provider again, so on its own, removing a person at the provider would change nothing for weeks. The app therefore checks the age of the provider's login (the ID token's `iat`) and, after `OIDC_MAX_SESSION_HOURS` (default 8), refuses the session with "Your single sign-on session has expired" and a "Sign in again" button, which sends the user back to the provider, where a removed or suspended person is turned away. API access tokens last `AUTH_TOKEN_TTL_HOURS` (8) and are renewed silently within that window, re-checking the allow-list and the disabled flag at each renewal. **Worst case after removing someone at the provider alone: up to `OIDC_MAX_SESSION_HOURS` plus `AUTH_TOKEN_TTL_HOURS` of continued access.** To cut access immediately, also run `python -m app.auth disable-user NAME` (it invalidates their current token) or take them off the allow-list.
- **Rate limiting.** Sign-in exchanges are limited per provider account (`RATE_LIMIT_SSO_PER_IDENTITY`, default 10 per minute), not per address: in this setup every request comes from the web app, so an address-based limit would let one refused account lock everybody out. Temporary failures (API restarting, limit reached) show a "Try again" button; refusals by the allow-list are not retried automatically. A refused user can still use a local account from the same screen if local login is enabled.
- Changes at the provider (name, email) do not rename the local account; the identity is the issuer plus subject.

### 5. Limits

- One provider per deployment, no group or role claims (access is by email or domain), and no MFA of its own: require MFA at the provider.
- `LOCAL_LOGIN_ENABLED=false` removes the password path, so a provider outage or a wrong allow-list locks everyone out. Keep one local administrator until SSO has been proven, or be ready to edit `.env` on the host.
- Moving the app to a new hostname means registering a new redirect URI and changing `OIDC_REDIRECT_URI`.

## Real client addresses and rate limiting

The API's login limit (`RATE_LIMIT_LOGIN_PER_IP`) needs the visitor's address. Without help the API sees the Streamlit server (`127.0.0.1`) for everyone, and the limit becomes one shared bucket. The chain is:

1. **Caddy** overwrites `X-Forwarded-For` with the address it actually received the connection from (`header_up X-Forwarded-For {remote_host}`), discarding anything the client sent.
2. **Streamlit** forwards that single, validated address to the API when `TRUST_FORWARDED_FOR=true` (Compose sets it). It uses only the last entry of the header and ignores anything that is not a valid IP address.
3. **The API** (uvicorn `--proxy-headers`) honours `X-Forwarded-For` only from the addresses in `FORWARDED_ALLOW_IPS` (default `127.0.0.1`, which is where Streamlit connects from). A request from any other address cannot choose its own client address.

`tests/test_proxy.py` runs the real server and checks all three properties.

Things to get right:

- **Never set `TRUST_FORWARDED_FOR=true` if Streamlit is reachable without the proxy.** Visitors could then send their own header and dodge the limit.
- **A proxy or load balancer in front of Caddy** (cloud load balancer, CDN): Caddy would see the balancer's address for everyone. Add the balancer's address range to Caddy's global options, e.g. `servers { trusted_proxies static 10.0.0.0/8 }`, and change the `header_up` line to `header_up X-Forwarded-For {client_ip}`, which is the client address Caddy works out through the trusted balancer (check the Caddy documentation for your version, and confirm with a login attempt that the audit log shows your real address). Keep the list of trusted ranges as narrow as you can.
- **Standalone mode** (`streamlit_standalone.py`) has no API and limits logins per browser session, not per address.
- Account lockout (`AUTH_MAX_FAILED_ATTEMPTS`, `AUTH_LOCKOUT_MINUTES`) works regardless of addresses and is the main control against password guessing. The per-address limit is a second layer.

## Encrypting the data volume

The application stores everything unencrypted under `/app/data`. Encrypt the disk underneath it.

| Path (in the container) | Contents | Sensitivity |
|---|---|---|
| `/app/data/uploads/` | The uploaded PDFs | Health records |
| `/app/data/chroma/` | Vector index; also holds the extracted **text** of every chunk | Health records |
| `/app/data/auth.db` | Usernames and scrypt password hashes | Credentials |
| `/app/data/.auth_secret` | Token signing key (only if `AUTH_SECRET_KEY` is not set) | Secret |
| `/app/data/metrics/` | Timings and counts, no content | Low |
| `caddy-data` volume | TLS private keys, ACME account | Secret |

Choose one of these; all of them protect data at rest, i.e. a stolen disk, snapshot or backup:

1. **Cloud block storage with encryption** (simplest on a cloud VM): enable encryption on the volume that holds Docker's data or your bind-mounted data directory (AWS EBS with a KMS key, Azure managed disk encryption, Google Cloud disk with Google-managed or customer-managed keys). Turn on default encryption for new volumes and snapshots.
2. **Linux full-disk or volume encryption (LUKS)** on your own server. Example for a dedicated data disk (**destroys existing data on `/dev/sdX`**):

   ```bash
   sudo cryptsetup luksFormat /dev/sdX
   sudo cryptsetup open /dev/sdX healthrag-data
   sudo mkfs.ext4 /dev/mapper/healthrag-data
   sudo mkdir -p /srv/healthrag && sudo mount /dev/mapper/healthrag-data /srv/healthrag
   sudo mkdir -p /srv/healthrag/data && sudo chown 10001:10001 /srv/healthrag/data
   ```

   Then set `DATA_VOLUME=/srv/healthrag/data` in `.env` and `docker compose up -d`. Compose bind-mounts that directory instead of the named volume. Migrate existing data first (`docker compose cp app:/app/data/. /srv/healthrag/data/`, then fix ownership).
3. **Windows (BitLocker) or macOS (FileVault)** hosts, including Docker Desktop: encrypt the system or data drive. Docker Desktop keeps named volumes inside its virtual disk on that drive.

Practical points:

- **Keep the key away from the data.** A LUKS passphrase or key file stored on the same disk is no protection. Use a passphrase typed at boot, a TPM, or a key service (KMS, Vault). Plan for the host rebooting: the volume must be unlocked before Docker starts the app, otherwise the app would write to an empty unencrypted directory. Consider `restart: "no"` on the app until the mount is verified, or gate startup on `mountpoint -q /srv/healthrag`.
- **Encrypt swap and hibernation files** too (document text passes through memory).
- **Encrypt backups.** Back up with an encryption step, for example:

  ```bash
  docker compose exec -T app tar -C /app -cf - data | age -r <public-key> > healthrag-$(date +%F).tar.age
  ```

  Restore with `age -d -i key.txt backup.tar.age | docker compose exec -T app tar -C /app -xf -` and restart. Test a restore before you rely on the backups. `age` and `gpg` are both suitable; keep the private key off the server.
- **`.env` holds secrets** (`AUTH_SECRET_KEY`, bootstrap password, mail credentials). `chmod 600 .env`, keep it out of git (it is ignored) and out of backups that are less protected than the data.
- Disk encryption does not protect against someone who can already run commands on the running host or inside the container, against the providers that receive your questions and document excerpts, or against application logs shipped elsewhere. The audit and access logs never contain document text, questions or passwords, but they do contain user IDs and client addresses.
- If you need per-record or per-user encryption inside the application, that is a code change (an encrypted object store for PDFs and an encrypted index) and is not provided here.

## Operating notes

- **Single instance.** Rate limits, the BM25 cache and the embedded Chroma index are per process; run exactly one `app` container per data volume.
- **Updates:** `git pull && docker compose up -d --build`. Back up first.
- **Health:** `docker compose ps` shows the app's health (API and Streamlit). Caddy has no health check; `curl -I https://<DOMAIN>/` should return `200` with `strict-transport-security`.
- **Logs:** `docker compose logs app`. Audit lines come from the `healthrag.audit` logger (sign-ins, lockouts, uploads, questions, deletions) and carry user IDs and document IDs only. Ship them to a log service you control and set a retention period.
- **Firewall:** allow inbound 80/443 only. Do not publish 8000 or 8501.
- **Certificates and keys** live in the `caddy-data` volume. Losing it only means re-issuing certificates, but treat its contents as secret.
