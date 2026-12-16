# Contributing to `tau`

Thank you for your interest in contributing to `tau`!

## Non-Negotiable Architecture & Compliance Invariants

Before opening a pull request, make sure your change preserves `tau`'s core design guarantees (see [SPEC.md](./SPEC.md)):

1. **No credential extraction or OAuth proxying:** `tau` never reads, copies, mints, or forwards vendor OAuth tokens and never calls ACP `authenticate`.
2. **Official vendor binaries own the loop and tools:** `tau` advertises `clientCapabilities: { fs: false, terminal: false }`, rejects unexpected agent→client tool requests with JSON-RPC `-32601`, and never injects tool schemas or system-prompt role directives into hub-authored prompts.
3. **Non-blocking ACP demux:** Streaming updates flow over `tokio::sync::watch` so slow UI consumers (e.g., Telegram HTTP 429s) can never stall `session/request_permission` delivery.
4. **Zero-side-effect failover:** Automatic backend failover may occur **only** if zero `ToolActivitySeen` and zero `PermissionRequest` events were observed in the turn.
5. **Strict workspace & secret hygiene:** Never accept workspaces inside `~/.gemini`, `~/.claude`, `~/.codex`, `~/.config/tau`, or `~/.ssh`, and never forward `gateway_secrets_file` to child processes.

## Development Workflow

```bash
# Run the full test suite (must pass with 0 compiler warnings)
cargo test

# Lint shell scripts if you touched deploy/ or install.sh
bash -n install.sh deploy/*.sh

# Build release binary
cargo build --release
```

## Pull Request Guidelines

- Keep PRs focused and well-scoped.
- Add or update regression tests in `tests/integration_tests.rs` or `tests/phase4_and_torture_tests.rs` for any protocol, approval, security, or config change.
- Never commit personal Telegram user IDs, bot tokens, private IP addresses, or host-specific paths.
- Ensure `cargo test` passes 100% with zero warnings.
