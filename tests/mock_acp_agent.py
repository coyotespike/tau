#!/usr/bin/env python3
"""Deterministic mock ACP stdio server reproducing Antigravity ACP Server v1.5.32 wire shapes."""

import json
import os
import subprocess
import sys
import threading
import time

MODE = os.environ.get("MOCK_ACP_MODE", "resume")  # "resume" or "load_only"
ADVERTISE_CATALOG = os.environ.get("MOCK_ACP_ADVERTISE_CATALOG", "0") == "1"
SESSIONS = {}
NEXT_SID = 1
SEND_LOCK = threading.Lock()


def mock_config_options():
    if not ADVERTISE_CATALOG:
        return []
    return [
        {
            "id": "model",
            "name": "Model",
            "category": "model",
            "options": [
                {"value": "gemini-4-neon", "name": "Gemini 4 Neon"},
                {"value": "gemini-4-hydrogen", "name": "Gemini 4 Hydrogen"},
                {"value": "claude-sonnet-5-5", "name": "Claude Sonnet 5.5"},
                {"value": "claude-opus-5-5", "name": "Claude Opus 5.5"},
            ],
        },
        {
            "id": "thought_level",
            "name": "Thought Level",
            "category": "thought_level",
            "options": [
                {"value": "low", "name": "Low"},
                {"value": "medium", "name": "Medium"},
                {"value": "high", "name": "High"},
                {"value": "xhigh", "name": "Max"},
            ],
        },
    ]


def send(obj):
    with SEND_LOCK:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()


def read_msg():
    line = sys.stdin.readline()
    if not line:
        return None
    return json.loads(line)


def main():
    global NEXT_SID
    while True:
        msg = read_msg()
        if msg is None:
            break
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            caps = params.get("clientCapabilities") or {}
            # Verify tau advertises fs=false, terminal=false
            assert (caps.get("fs") or {}).get("readTextFile") is False
            assert (caps.get("fs") or {}).get("writeTextFile") is False
            assert caps.get("terminal") is False
            session_caps = (
                {"load": {}, "close": {}}
                if MODE == "load_only"
                else {"resume": {}, "load": {}, "close": {}}
            )
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": 1,
                    "agentInfo": {"name": "Mock ACP Server", "version": "1.0.0"},
                    "agentCapabilities": {
                        "loadSession": True,
                        "sessionCapabilities": session_caps,
                    },
                },
            })

        elif method == "session/new":
            sid = f"mock-sess-{NEXT_SID}"
            NEXT_SID += 1
            SESSIONS[sid] = {"config": {}, "history": []}
            result = {"sessionId": sid}
            if ADVERTISE_CATALOG:
                result["configOptions"] = mock_config_options()
            send({"jsonrpc": "2.0", "id": req_id, "result": result})

        elif method == "session/resume":
            sid = params["sessionId"]
            SESSIONS.setdefault(sid, {"config": {}, "history": []})
            result = {"sessionId": sid}
            if ADVERTISE_CATALOG:
                result["configOptions"] = mock_config_options()
            send({"jsonrpc": "2.0", "id": req_id, "result": result})

        elif method == "session/load":
            sid = params["sessionId"]
            SESSIONS.setdefault(sid, {"config": {}, "history": []})
            # Emit replay notifications BEFORE returning session/load response (tests P0-8 suppression!)
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "STALE_REPLAY_MUST_BE_SUPPRESSED"},
                    },
                },
            })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": sid}})

        elif method == "session/set_config_option":
            sid = params["sessionId"]
            SESSIONS.setdefault(sid, {"config": {}, "history": []})["config"][params["configId"]] = params["value"]
            send({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": []}})

        elif method == "session/close":
            sid = params.get("sessionId")
            SESSIONS.pop(sid, None)
            send({"jsonrpc": "2.0", "id": req_id, "result": {"closed": True}})

        elif method is None and req_id == "idle-perm-1":
            # Response to unsolicited post-turn permission request emitted while Idle
            outcome = (msg.get("result") or {}).get("outcome") or {}
            chosen = outcome.get("optionId") or outcome.get("outcome", "unknown")
            sid = SESSIONS.get("_last_unsolicited_sid", "mock-sess-1")
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": f"IDLE_PERM_RESOLVED={chosen}"},
                    },
                },
            })

        elif method == "session/prompt":
            sid = params["sessionId"]
            text = (params.get("prompt") or [{}])[0].get("text", "")
            sess = SESSIONS.setdefault(sid, {"config": {}, "history": []})
            sess["history"].append(text)
            # Match mock TRIGGER_* directives only against non-context-bridge / non-preamble lines
            # while still preserving full `text` for the default ECHO response.
            trigger_lines = []
            in_recent_jobs = False
            for ln in text.splitlines():
                if ln.startswith("[Recent background jobs "):
                    in_recent_jobs = True
                    continue
                if in_recent_jobs:
                    if ln.endswith("]"):
                        in_recent_jobs = False
                    continue
                if ln.startswith("[Background job ") or ln.startswith("[Worker execution guidelines:") or ln.startswith("[Runtime permissions:") or ln.startswith("[Done when:") or ln.startswith("[Verification command"):
                    continue
                trigger_lines.append(ln)
            trigger_text = "\n".join(trigger_lines)

            # Emit an unknown future sessionUpdate variant to verify serde tolerance
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": sid, "update": {"sessionUpdate": "future_widget_update", "foo": 123}},
            })

            if text.startswith("[Background job ") and "TRIGGER_NO_REPLY_ON_INJECT" in text:
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": "NO_REPLY"},
                        },
                    },
                })
                send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
                continue

            if not text.startswith("[Background job ") and "TRIGGER_ENV:" in trigger_text:
                env_key = trigger_text.split("TRIGGER_ENV:", 1)[1].split()[0].strip()
                env_val = os.environ.get(env_key, "")
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": f"ENV:{env_key}={env_val}"},
                        },
                    },
                })
                send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
                continue

            if not text.startswith("[Background job ") and "TRIGGER_DELAY_MS:" in trigger_text:
                spec = trigger_text.split("TRIGGER_DELAY_MS:", 1)[1].split()[0].strip()
                parts = spec.split(":", 2)
                ms = int(parts[0])
                marker = parts[1] if len(parts) > 1 else "DONE"
                ready_file = parts[2] if len(parts) > 2 else ""
                if ready_file:
                    with open(ready_file, "w") as rf:
                        rf.write("started")
                        rf.flush()
                time.sleep(ms / 1000.0)
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": f"DELAYED:{marker}"},
                        },
                    },
                })
                send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
                continue

            if "TRIGGER_SLOW_TURN" in trigger_text:
                # Signal that the turn is active, then wait until `session/cancel` arrives.
                if "TRIGGER_SLOW_TURN_READY:" in trigger_text:
                    ready_path = trigger_text.split("TRIGGER_SLOW_TURN_READY:", 1)[1].split()[0].strip()
                    with open(ready_path, "w") as rf:
                        rf.write(sid)
                        rf.flush()
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": "SLOW_TURN_STARTED"},
                        },
                    },
                })
                while True:
                    next_msg = read_msg()
                    if next_msg is None:
                        return
                    if next_msg.get("method") == "session/cancel":
                        sess["cancelled"] = sess.get("cancelled", 0) + 1
                        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled"}})
                        break
                continue

            if "TRIGGER_UNSOLICITED_AFTER_TURN" in trigger_text:
                SESSIONS["_last_unsolicited_sid"] = sid
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": "INITIAL_TURN_DONE"},
                        },
                    },
                })
                send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})

                def emit_unsolicited(target_sid):
                    time.sleep(0.15)
                    send({
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": target_sid,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": "UNSOLICITED_IDLE_UPDATE"},
                            },
                        },
                    })
                    send({
                        "jsonrpc": "2.0",
                        "id": "idle-perm-1",
                        "method": "session/request_permission",
                        "params": {
                            "sessionId": target_sid,
                            "toolCall": {
                                "name": "run_command",
                                "kind": "execute",
                                "title": "Unsolicited idle permission request",
                                "rawInput": {"CommandLine": "echo idle-perm"},
                            },
                            "options": [
                                {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                                {"optionId": "deny", "name": "Deny", "kind": "reject_once"},
                            ],
                        },
                    })

                t = threading.Thread(target=emit_unsolicited, args=(sid,), daemon=True)
                t.start()
                continue

            if "TRIGGER_BACKPRESSURE_BURST" in text:
                # Write ~130 KiB to stderr (exceeds 64 KiB OS pipe buffer) to verify continuous stderr drain
                stderr_line = "STDERR_BURST_" + ("X" * 115) + "\n"
                for _ in range(1050):
                    sys.stderr.write(stderr_line)
                sys.stderr.flush()

                # Send 1,000 rapid session/update (agent_message_chunk) notifications
                for i in range(1000):
                    send({
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": f"chunk-{i};"},
                            },
                        },
                    })

                # Send session/request_permission with string ID "bp-1"
                send({
                    "jsonrpc": "2.0",
                    "id": "bp-1",
                    "method": "session/request_permission",
                    "params": {
                        "sessionId": sid,
                        "toolCall": {
                            "name": "run_command",
                            "kind": "execute",
                            "title": "Backpressure permission test",
                            "rawInput": {"CommandLine": "echo bp-1"},
                        },
                        "options": [
                            {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                            {"optionId": "deny", "name": "Deny", "kind": "reject_once"},
                        ],
                    },
                })
                perm_reply = read_msg()
                assert perm_reply["id"] == "bp-1"
                send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
                continue

            if "TRIGGER_ORPHAN_GRANDCHILD:" in text:
                pidfile = text.split("TRIGGER_ORPHAN_GRANDCHILD:", 1)[1].strip()
                # Spawn grandchild in the SAME process group (do NOT pass start_new_session=True)
                gc = subprocess.Popen(["/bin/sleep", "60"])
                with open(pidfile, "w") as f:
                    f.write(str(gc.pid))
                    f.flush()
                send({
                    "jsonrpc": "2.0",
                    "id": "orphan-1",
                    "method": "session/request_permission",
                    "params": {
                        "sessionId": sid,
                        "toolCall": {
                            "name": "run_command",
                            "kind": "execute",
                            "title": "Orphan grandchild test",
                            "rawInput": {"CommandLine": "/bin/sleep 60"},
                        },
                        "options": [
                            {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                            {"optionId": "deny", "name": "Deny", "kind": "reject_once"},
                        ],
                    },
                })
                # Intentionally ignore permission reply & session/cancel until killed by tau's killpg escalation
                while True:
                    time.sleep(1)

            if "TRIGGER_CHAOS_PID:" in text:
                pidfile = text.split("TRIGGER_CHAOS_PID:", 1)[1].strip()
                with open(pidfile, "w") as f:
                    f.write(str(os.getpid()))
                    f.flush()
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": "ECHO_PID_OK"},
                        },
                    },
                })
                send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
                continue

            if "TRIGGER_UNKNOWN_INBOUND" in text:
                # Verify tau answers unknown agent->client requests with -32601 instead of hanging!
                send({"jsonrpc": "2.0", "id": "fs-req-9", "method": "fs/read_text_file", "params": {"path": "/etc/passwd"}})
                err_reply = read_msg()
                assert err_reply["id"] == "fs-req-9"
                assert err_reply["error"]["code"] == -32601
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "REJECTED_32601_OK"}},
                    },
                })
                send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
                continue

            if "TRIGGER_PERM_NO_REJECT" in text:
                send({
                    "jsonrpc": "2.0",
                    "id": "no-rej-1",
                    "method": "session/request_permission",
                    "params": {
                        "sessionId": sid,
                        "toolCall": {
                            "name": "run_command",
                            "kind": "execute",
                            "title": "Permission with only allow option",
                            "rawInput": {"CommandLine": "echo only-allow"},
                        },
                        "options": [
                            {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                        ],
                    },
                })
                perm_reply = read_msg()
                assert perm_reply["id"] == "no-rej-1"
                outcome = (perm_reply.get("result") or {}).get("outcome") or {}
                if outcome.get("outcome") == "cancelled":
                    # Mirror Antigravity ACP Server v1.5.32: wait for session/cancel
                    next_msg = read_msg()
                    assert next_msg and next_msg.get("method") == "session/cancel"
                    send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled"}})
                    continue
                chosen = outcome.get("optionId", "none")
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"PERM_OUTCOME={chosen}"}},
                    },
                })
                send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
                continue

            if "TRIGGER_PERM" in text:
                # Send STRING id "1" just like Antigravity ACP Server v1.5.32!
                send({
                    "jsonrpc": "2.0",
                    "id": "1",
                    "method": "session/request_permission",
                    "params": {
                        "sessionId": sid,
                        "toolCall": {
                            "name": "run_command",
                            "kind": "execute",
                            "title": "Run dangerous test command",
                            "rawInput": {"CommandLine": "ls /Users/alice/.ssh"},
                        },
                        "options": [
                            {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                            {"optionId": "deny", "name": "Deny", "kind": "reject_once"},
                        ],
                    },
                })
                perm_reply = read_msg()
                assert perm_reply["id"] == "1"
                outcome = (perm_reply.get("result") or {}).get("outcome") or {}
                if outcome.get("outcome") == "cancelled":
                    # Wait for session/cancel notification if coming next
                    next_msg = read_msg()
                    assert next_msg and next_msg.get("method") == "session/cancel"
                    send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled"}})
                    continue
                chosen = outcome.get("optionId", "none")
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"PERM_OUTCOME={chosen}"}},
                    },
                })
                send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
                continue

            if "SHOW_SESSION_INFO" in trigger_text:
                reply = (
                    f"SID={sid}|CANCELLED={sess.get('cancelled', 0)}"
                    f"|HISTORY_COUNT={len(sess.get('history', []))}|ECHO:{text}"
                )
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply}},
                    },
                })
                send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "stopReason": "end_turn",
                        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                    },
                })
                continue

            cfg = SESSIONS.get(sid, {}).get("config", {})
            reply = f"ECHO:{text}|MODEL={cfg.get('model', 'unset')}"
            if ADVERTISE_CATALOG:
                reply += f"|EFFORT={cfg.get('thought_level', 'unset')}"
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply}},
                },
            })
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                },
            })


if __name__ == "__main__":
    main()
