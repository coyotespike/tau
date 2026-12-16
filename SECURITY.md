# Security Policy

## Threat Model & Honest Isolation Boundaries

`tau` is designed as a single-user control plane for official agent CLIs. Please understand its exact security boundaries before deploying:

- **Same-UID child processes are NOT OS-sandboxed by `env_clear()`:** Scrubbing child environment variables prevents accidental secret inheritance (such as Telegram bot tokens or HTTP trigger tokens), but any child CLI running under the same Unix user can still read files accessible to that user under `$HOME`.
- **Untrusted external ingress (email, SMS, webhooks):** Any profile handling untrusted third-party input **must** run under a dedicated Unix user (`run_as_user = "acp-untrusted"`) with its own `$HOME`, zero read access to the hub user's home directory, `approval_policy = "deny_all"`, and `policy_locked = true` (plus OS-level hardening such as `systemd` `ProtectHome=tmpfs`).
- **Telegram allowlist:** `tau` strictly drops all Telegram updates unless `chat.type == "private"` AND both `from.id` and `chat.id` appear in `security.allowed_telegram_user_ids`.
- **Approval broker safety:** `approval_allow_always` defaults to `"hide"`, callback data uses atomic SQLite compare-and-swap (CAS), verbatim tool commands are HTML-escaped inside `<pre>`, and unresolved approvals are voided on restart.
- **Localhost HTTP `/trigger`:** Bound strictly to `127.0.0.1`, validates the `Host` header against `allowed_hosts` (mitigating DNS rebinding), caps body size to 64 KiB, and enforces scoped per-source Bearer tokens via constant-time comparison.
- **Secrets storage:** Store gateway tokens in `~/.config/tau/secrets.env` with mode `0600` (`tau init` sets this automatically). Never place workspaces inside `~/.ssh`, `~/.config/tau`, `~/.gemini`, `~/.claude`, or `~/.codex`.

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, use GitHub Security Advisories ("Report a vulnerability" in the repository's **Security** tab) or contact the maintainers privately with:

- A clear description of the vulnerability and affected component (e.g., `src/approval.rs`, `src/http.rs`, `src/telegram.rs`, `src/kanban.rs`).
- Steps to reproduce or a minimal proof of concept.
- Potential impact and any suggested remediation.

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
