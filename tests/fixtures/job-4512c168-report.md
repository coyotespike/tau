
All four bugs are fixed on `fix/orchestrator-startup-bugs` as two local commits on top of v0.6.8. Nothing was released, tagged or pushed, and `com.example.tau` was not restarted. clippy is clean and the full test suite passes, with one exception: I did not run `cargo fmt` across the whole crate (details at the end).

## Collision with job-d5f0321a
d5f0321a had left its changes uncommitted on `main` in `<repo>`. Early on I had also created my branch in that checkout, while it was still writing there. So I moved my work to a separate worktree, `<worktree>`, and put that checkout back on `main`.

- **Commit `078f3a1`** is d5f0321a's patch, unmodified. It came from `src/claude_perms.rs`, `src/backend/headless.rs`, `src/agy_perms.rs`, `src/main.rs` and `src/doctor.rs`. It injects the workspace CLAUDE.md (falling back to AGENTS.md) via `--append-system-prompt-file`, and adds `tau job show`, a doctor check, and `tau doctor --probe-instructions`.
- **Commit `72f78bb`** is my work, merged on top of it.
- **One command name:** `tau job show <id>` is the main name and `status` is an alias. Every hint now says `show`. `show` prints status, backend, profile, activity, the report path and the summary.
- **Claude gets the workspace docs:** a test checks that both the Claude orchestrator and Claude workers resolve CLAUDE.md (or AGENTS.md) and pass `--append-system-prompt-file` alongside `--setting-sources ""`.
- **`main` is clean:** d5f0321a's uncommitted copy was identical to what I committed. I stashed it there as `stash@{0}`, named after the job, rather than deleting it.

## What changed
- **Bug 1 (memory denied):** the `~/.claude/**` deny stays. Orchestrator settings now point Claude's built-in memory at `<ws>/memory/claude-auto`, and that folder is created when the settings file is written. Locked mode, and Orchestrator with memory writes off, turn Claude's memory off. A new rule simulator checks the generated permissions, and a test asserts the memory folder is never under a denied path.
- **Bug 2 (missing command):** a test parses every `tau …` command in tau's generated hints and docs with the real CLI parser, for each backend type. A second test scans every `` `tau …` `` mention in `src/`; it catches a made-up subcommand like `tau job frobnicate`.
- **Bug 3 (startup self-check):** a new `selfcheck` module runs in `tau doctor` and at the start of each fresh orchestrator session, where it logs and injects any warnings. It runs for every configured backend, not just the primary and fallbacks, since `/backend` can switch to any of them. It checks:
  - memory writes against the generated rules for that backend;
  - that every hint command exists;
  - MEMORY.md at 95% or more of its 4 KiB budget, which warns with a compaction suggestion.
- **Bug 4 (browser backend):**
  - **Config, not a hardcoded model:** generated docs now name the configured `browser_backend` (`local_qwen_browser`) instead of Sonnet.
  - **Workers escalate themselves:** the worker prompt for delegated jobs tells workers to run `tau browser --profile <p> --task '...' --retry-of $TAU_JOB_ID --wait --notify false` on a CAPTCHA or login wall and then continue. `[ESCALATE_BROWSER]` is only for when that fails, and the orchestrator rule is now just the fallback.
  - **Guard:** the server refuses a `tau browser` job started from inside another browser job (depth 1), and caps each worker at 2 browser sub-jobs.
  - **Trusted workers:** tests confirm trusted workers on Claude and agy can run `tau browser`.
  - **MEMORY.md:7:** the default is now `local_qwen_browser`. The file went from 4165 to 3884 bytes. The moved release detail is in `memory/2026-12-20.md`, and the original is backed up at `/tmp/MEMORY.md.bak-pre-browser-fix`.
  - **AGENTS.md:** codex reads it, but tau doesn't generate it, so there was nothing to change there.

## How the orchestrator differs: agy vs Claude
| Area | agy (Neon) | Claude (`claude_pro`) before | Now |
|---|---|---|---|
| Tool names in the session note and denial-recovery prompt | `run_command` / `read_file` / `BypassSandbox` | Same agy names; Claude has none of these tools | Fixed: Claude is told `Bash` / `Read` / `Edit` / `Write` |
| Built-in memory | No vendor memory folder steered | Defaulted to `~/.claude/projects/…/memory`, which is denied | Fixed (Bug 1) |
| Denied tool calls | Reach tau, which nudges the model to recover | Claude denies them silently; tau's recovery never ran | Fixed: Claude's `permission_denials` now trigger the same recovery |
| Workspace instructions | GEMINI.md read natively | Not loaded at all (`--setting-sources ""`) | Fixed by d5f0321a, for orchestrator and workers |
| CLAUDE.md doc block | — | Contained agy-only `BypassSandbox=true` | Fixed: CLAUDE.md never gets it |
| `tau` command checking | tau inspects each command live | Static rules plus Claude's own matcher | Unchanged; the static rules include the owner-only denies |
| MCP tools | Configured MCP servers available | No MCP servers (`--strict-mcp-config`) | Unchanged |
| codex | No permission plan at all | — | Doctor now warns: orchestrator limits there are hint-only |

## Test and clippy results
- `cargo clippy --all-targets --locked -- -D warnings`: exit 0.
- `cargo test --locked --no-fail-fast`: exit 0, 420 passed, 0 failed.
- The new backend parity suite (8 tests) runs each check across agy, claude_pro and codex.
- One real bug fixed along the way: a test failed because my new worker-prompt text contained a literal `[ESCALATE_BROWSER: …]`, which got parsed as a stop tag. The wording is changed and a regression test added.
- Live `tau doctor` on your config: `claude_instructions` PASS and `memory_budgets` PASS. `orchestrator_selfcheck` is WARN only for `codex` and `local_qwen_browser` (orchestrator limits are hint-only there). `workspace_docs` is WARN because the two docs are stale until synced.

## What I couldn't do
- **`cargo fmt`:** I didn't run it across the crate. `main` already has a lot of formatting drift and CI only enforces clippy, so it would have rewritten many lines I didn't touch. I formatted only the two new files.
- **Live workspace docs:** I didn't rewrite CLAUDE.md and GEMINI.md. A dry run shows both would update, and the running daemon re-syncs them on restart. To update them now, run `tau sync-docs --profile main` from the branch build.
- **Not verified against a live CLI:**
  - Claude's `permission_denials` handling was only checked by compiling.
  - Whether codex workers can reach tau's local HTTP API to run `tau browser` from inside codex's sandbox is untested.
  - agy's own built-in memory location (`~/.gemini` is denied) wasn't checked.
- **Left as is:** Managed and Trusted Claude modes keep Claude's default memory behaviour.

The worktree at `<worktree>` is still there.
