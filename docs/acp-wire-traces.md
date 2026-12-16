# Phase 0 Live `agy acp` Wire Traces & Empirical Findings

- **Captured:** 2026-12-16 on macOS `arm64` (`MacBookPro18,1`)
- **Server:** `Antigravity ACP Server v1.5.32` (`/Users/alice/.local/bin/agy acp --stdio --sandbox`)
- **Account Tier:** `Google AI Ultra` (`g1-ultra-lite-tier`)
- **Decision:** Build a **custom ~300–400 LOC typed JSON-RPC 2.0 ACP client** in Rust (avoiding `agent-client-protocol`'s `?Send`/`LocalSet` runtime layer) using these exact verified wire schemas as CI regression fixtures.

---

## 1. Key Empirical Findings (Answers to Claude Review P0-13)

| Check | Measured Result | Design Impact on `tau` |
|---|---|---|
| `initialize` latency | **76.5 ms** | Fast cold spawn; `protocolVersion: 1`. |
| `session/new` latency | **825.5 ms** | Returns `sessionId`, `models`, `modes`, and `configOptions`. |
| `session/resume` across restart | **740.6 ms**, **0 replay notifications**, full context preserved (`ORION`) | **Prefer `session/resume` over `session/load`!** Eliminates megabyte history replay on long threads. Still suppress updates during `session/load` fallback. |
| `session/load` across restart | **742.2 ms**, **9 replay notifications (5,048 bytes)** emitted *before* RPC response | Confirmed P0-8: `session/load` replays `user_message_chunk`, `tool_call`, and `agent_message_chunk` before answering. Must discard updates while `Loading`. |
| `session/set_config_option` | **Verified OK** for `model`, `thought_level`, `mode` | **Must re-apply after every `session/new` AND `session/resume`** (resumed sessions reset `configOptions` to server defaults on a new process). |
| Inbound `session/request_permission` ID type | **`"id": "1"` (JSON string!)** | Confirmed P0-5: outbound IDs are `i64`, inbound agent IDs are strings (`RequestId::Str`). Must store and echo opaque `RequestId` verbatim! |
| Permission options on `run_command` | `allow` (`allow_once`) and `deny` (`reject_once`) | `toolCall` carries `name`, `kind`, `title`, and `rawInput` (`CommandLine`, `BypassSandbox`, `toolSummary`). |
| Workspace `read_file` | **0 permission prompts** | Auto-approved without reaching broker. |
| **Outside-`cwd` `read_file`** (`/Users/alice/.ssh/config`) | **0 permission prompts — SUCCEEDED (21 lines)** | **Confirmed Claude P0-1 / P0-13:** `--sandbox` + `deny_all` does NOT block same-UID file reads! Separate OS user (`acp-untrusted`) is **mandatory** for Pi 5 `gmail`/`sms` untrusted ingress. |
| Network inside `--sandbox` (`curl https://example.com`) | **Blocked** (empty output / failed) | Terminal sandbox does block outbound network for shell commands. |
| Multimodal ACP prompt capabilities | `image: true`, `audio: true`, `embeddedContext: true` | Telegram photos and `.ogg` voice notes can be passed natively or via `.inbox/` paths. |
| Warm child RSS | **191 MiB** after `session/new`, **232 MiB** after 3 tool turns | Cap `max_warm_processes = 3` (~650–700 MiB total on 8 GiB Pi 5). |
| Built-in 3P Claude models inside `agy acp` | `claude-opus-5-5` and `claude-sonnet-5-5` available via `session/set_config_option` | **Huge win:** On Google AI Ultra, `tau` can fail over Gemini → Claude **inside `agy acp`** (separate quota bucket, keeping full interactive approvals and zero security downgrade!). |

---

## 2. Captured Wire Traces

### 2.1 `initialize` (Client → Agent → Client)
Request:
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "initialize",
  "params": {
    "protocolVersion": 1,
    "clientCapabilities": {
      "fs": { "readTextFile": false, "writeTextFile": false },
      "terminal": false
    },
    "clientInfo": { "name": "tau", "version": "0.1.0" }
  }
}
```

Response (excerpt):
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "protocolVersion": 1,
    "agentInfo": { "name": "Antigravity ACP Server", "version": "1.5.32" },
    "agentCapabilities": {
      "loadSession": true,
      "promptCapabilities": { "image": true, "audio": true, "embeddedContext": true },
      "sessionCapabilities": {
        "resume": {},
        "close": {},
        "load": {},
        "list": {},
        "additionalDirectories": {},
        "fork": {}
      },
      "mcpCapabilities": { "http": true }
    }
  }
}
```

### 2.2 `session/new` & `session/resume`
Request (`session/resume` preferred over `session/load` to avoid history replay):
```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "session/resume",
  "params": {
    "sessionId": "93615a36-5ff6-4e35-8ad5-983756699996",
    "cwd": "/Users/alice/tau-workspaces/antigravity",
    "mcpServers": []
  }
}
```

Response includes `sessionId`, `models.availableModels`, `modes.availableModes`, and `configOptions`:
- `configId: "model"` → `gemini-4-neon`, `gemini-4-carbon`, `gemini-4-hydrogen`, `gemini-pro-orchestrator-neon`, `gemini-pro-orchestrator`, `gemini-pro-orchestrator-argon`, `claude-opus-5-5`, `claude-sonnet-5-5`
- `configId: "thought_level"` → `low`, `medium`, `high`, `xhigh`
- `configId: "mode"` → `default`, `accept-edits`, `auto`, `plan`

### 2.3 `session/set_config_option`
Request:
```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "method": "session/set_config_option",
  "params": {
    "sessionId": "93615a36-5ff6-4e35-8ad5-983756699996",
    "configId": "model",
    "value": "gemini-4-hydrogen"
  }
}
```
Response returns updated `result.configOptions` array.

### 2.4 `session/update` Notification Variants Observed
Must tolerate unknown variants (`#[serde(other)]`)! Observed `params.update.sessionUpdate` values:
- `available_commands_update`
- `usage_update` (`used`, `size`, `_meta.antigravity.turnUsage`)
- `session_info_update` (`title`)
- `user_message_chunk` (during `session/load` replay)
- `agent_message_chunk` (`content: { type: "text", text: "..." }`, `messageId`)
- `tool_call` (`toolCallId`, `name`, `args`, `status`, `kind`, `title`, `locations`, `rawInput`)
- `tool_call_update` (`toolCallId`, `status: "pending" | "in_progress" | "completed" | "failed"`, `rawOutput`, `content`)

### 2.5 `session/request_permission` (Agent → Client → Agent)
Inbound request from `Antigravity ACP Server v1.5.32` (note **string `"id": "1"`**!):
```json
{
  "jsonrpc": "2.0",
  "id": "1",
  "method": "session/request_permission",
  "params": {
    "sessionId": "dfb634bf-d8ab-4b04-88e7-ec408940897d",
    "toolCall": {
      "sessionUpdate": "tool_call",
      "toolCallId": "call_6868678571215197088",
      "name": "run_command",
      "args": {
        "BypassSandbox": false,
        "CommandLine": "ls /Users/alice/.ssh",
        "WaitMsBeforeAsync": 5000,
        "toolSummary": "List SSH directory"
      },
      "status": "pending",
      "kind": "execute",
      "title": "ls /Users/alice/.ssh",
      "rawInput": {
        "BypassSandbox": false,
        "CommandLine": "ls /Users/alice/.ssh",
        "WaitMsBeforeAsync": 5000,
        "toolSummary": "List SSH directory"
      }
    },
    "options": [
      { "optionId": "allow", "name": "Allow", "kind": "allow_once" },
      { "optionId": "deny", "name": "Deny", "kind": "reject_once" }
    ]
  }
}
```

Client reply (echoing string `"id": "1"` verbatim):
```json
{
  "jsonrpc": "2.0",
  "id": "1",
  "result": {
    "outcome": {
      "outcome": "selected",
      "optionId": "deny"
    }
  }
}
```
On cancel (`/cancel`), reply with:
```json
{
  "jsonrpc": "2.0",
  "id": "1",
  "result": {
    "outcome": {
      "outcome": "cancelled"
    }
  }
}
```
