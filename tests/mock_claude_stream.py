#!/usr/bin/env python3
"""Deterministic mock Claude CLI (`claude -p --output-format stream-json --verbose`) for tests.

Controlled via MOCK_CLAUDE_SCENARIO environment variable:
  - "normal" (default): emits init session_id, assistant text, and success result.
    Also echoes whether `--resume <sid>` was passed in argv so tests verify resume continuity.
  - "exit_143": emits init, writes stderr hint, exits with code 143 (SIGTERM class).
  - "permission_denials": emits init, assistant empty text, and result with `permission_denials`
    containing a claimed-allowed Claude auto-memory Write denial.
  - "hint_drift": emits init, a `user` tool_result containing clap `unrecognized subcommand`
    exit-2 output from `tau job status`, and final assistant text.
"""

import json
import os
import sys


def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main():
    scenario = os.environ.get("MOCK_CLAUDE_SCENARIO", "normal")
    argv = sys.argv[1:]
    resumed = None
    for i, a in enumerate(argv):
        if a.startswith("--resume="):
            resumed = a.split("=", 1)[1]
            break
        if a == "--resume" and i + 1 < len(argv):
            resumed = argv[i + 1]
            break

    session_id = resumed or "mock-claude-sess-001"
    emit({"type": "system", "subtype": "init", "session_id": session_id})

    if scenario == "exit_143":
        sys.stderr.write("terminated with signal 15 (exit 143)\n")
        sys.stderr.flush()
        sys.exit(143)

    if scenario == "permission_denials":
        emit({
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": "",
            "session_id": session_id,
            "permission_denials": [
                {
                    "tool_name": "Write",
                    "tool_use_id": "toolu_mock_auto_mem",
                    "tool_input": {
                        "file_path": "/Users/tester/.claude/projects/-tmp-ws/memory/MEMORY.md"
                    },
                }
            ],
        })
        sys.exit(0)

    if scenario == "hint_drift":
        emit({
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_mock_clap",
                        "content": "error: unrecognized subcommand 'status'\n\nUsage: tau job <COMMAND>\nexit code 2",
                    }
                ],
            },
        })
        emit({
            "type": "assistant",
            "session_id": session_id,
            "message": {
                "content": [{"type": "text", "text": "Handled clap error."}]
            },
        })
        emit({
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": "Handled clap error.",
            "session_id": session_id,
        })
        sys.exit(0)

    reply = f"ok resumed={resumed or 'none'}"
    emit({
        "type": "assistant",
        "session_id": session_id,
        "message": {"content": [{"type": "text", "text": reply}]},
    })
    emit({
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": reply,
        "session_id": session_id,
    })
    sys.exit(0)


if __name__ == "__main__":
    main()
