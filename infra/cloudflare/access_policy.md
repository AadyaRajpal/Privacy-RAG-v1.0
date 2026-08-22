# Cloudflare Access Policy — V3 Layer 4 (Identity)

Cloudflare Access is the ONLY door to the backend. Every request that
reaches the Fly.io origin carries a CF-Access JWT, validated in
`back/app/auth/jwt.py`. There is no username/password in this system.

## Traffic path

```
Browser ──► CF Pages (static SPA)
              │
              └── /api/* proxy ──► CF Access app (api.privacy-rag.example.com)
                                        │  JWT minted after SSO login
                                        ▼
                                   Fly.io origin (privacy-rag)
                                        │
                                        ▼
                          jwt.py validates signature / aud / iss
```

The origin (Fly.io) must not be reachable without going through Access:
remove any public DNS record pointing directly at Fly and keep the
hostname CF-only.

## Application setup (Zero Trust dashboard)

1. **Access → Applications → Add application → Self-hosted**
   - Application name: `privacy-rag-api`
   - Application domain: `api.privacy-rag.example.com` (the hostname the
     frontend `_redirects` proxy targets)
   - Session duration: 8 hours
2. **Identity providers** (Settings → Authentication → Login methods):
   - Google (workspace SSO) — primary
   - GitHub — secondary
   - One-Time-Pin — for contractors without SSO accounts
3. **Policies** on the application:
   - `Allow — staff`: rule `Emails ending in @example.com` (action Allow)
   - `Allow — admins`: rule `Emails = <each address in ADMIN_EMAILS>`;
     these emails are also the only ones granted the admin endpoints
     (`GET /api/v1/admin/chargeback`) by the backend allowlist.
   - Everything else is denied by default (Access is fail-closed).
4. **Service tokens** (Access → Service Accounts):
   - Create `ingest-cli` and grant it the Allow policy above.
   - The CLI (Phase 11) sends `CF-Access-Client-Id` /
     `CF-Access-Client-Secret`; the backend treats it as a service
     account, permitted only on `POST /api/v1/ingest`
     (see `SERVICE_ALLOWED_ROUTES` in `auth/security.py`).

## Backend wiring

| Setting               | Value                                    | Where used            |
|-----------------------|------------------------------------------|-----------------------|
| `CF_ACCESS_TEAM_DOMAIN` | `yourteam.cloudflareaccess.com`        | JWKS URL + issuer check |
| `CF_ACCESS_AUD`       | Application audience tag (dashboard)     | `aud` claim check     |
| `ADMIN_EMAILS`        | JSON list of admin emails                | `/admin/*` gate       |

`jwt.py` fetches the JWKS from
`https://<team domain>/cdn-cgi/access/certs`, caches it for 6 hours
(with a 5-minute rotation grace window), and validates:

* RS256 signature against the cached CF public keys
* `exp` in the future
* `aud == CF_ACCESS_AUD`
* `iss == https://<CF_ACCESS_TEAM_DOMAIN>`

The validated identity (email, user id) rides on the request; the RBAC
middleware rejects requests with no credential headers before any
handler runs. Local development bypasses Access with `X-Dev-User`
headers only when `ENVIRONMENT=development`.

## Operator checklist

- [ ] Application created, domain matches the `_redirects` target
- [ ] Google + GitHub + OTP login methods enabled
- [ ] Allow policy restricted to the organisation domain
- [ ] Service token created for the ingest CLI
- [ ] `CF_ACCESS_TEAM_DOMAIN` / `CF_ACCESS_AUD` set as Fly secrets
- [ ] Direct-to-Fly DNS removed (Access is the only path)
