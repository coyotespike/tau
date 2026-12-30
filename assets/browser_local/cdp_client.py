#!/usr/bin/env python3
"""
Standalone Chrome DevTools Protocol (CDP) client (Python 3 stdlib only).

Connects to a visible local Chrome instance over CDP (default http://127.0.0.1:9333),
opens an isolated working tab without distorting the visible window's native DPR/viewport,
supports flattened Target auto-attach and sessionId routing for cross-origin iframes (OOPIFs),
dispatches real CDP input/navigation/screenshot commands, and closes only its own tab
cleanly in `finally`.
"""

import base64
import hashlib
import json
import os
import socket
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple


KEY_DEFINITIONS: Dict[str, Tuple[str, str, int, Optional[str]]] = {
    # name_lower -> (key, code, windowsVirtualKeyCode, text)
    "enter": ("Enter", "Enter", 13, "\r"),
    "return": ("Enter", "Enter", 13, "\r"),
    "tab": ("Tab", "Tab", 9, None),
    "escape": ("Escape", "Escape", 27, None),
    "esc": ("Escape", "Escape", 27, None),
    "backspace": ("Backspace", "Backspace", 8, None),
    "delete": ("Delete", "Delete", 46, None),
    "space": (" ", "Space", 32, " "),
    " ": (" ", "Space", 32, " "),
    "arrowup": ("ArrowUp", "ArrowUp", 38, None),
    "up": ("ArrowUp", "ArrowUp", 38, None),
    "arrowdown": ("ArrowDown", "ArrowDown", 40, None),
    "down": ("ArrowDown", "ArrowDown", 40, None),
    "arrowleft": ("ArrowLeft", "ArrowLeft", 37, None),
    "left": ("ArrowLeft", "ArrowLeft", 37, None),
    "arrowright": ("ArrowRight", "ArrowRight", 39, None),
    "right": ("ArrowRight", "ArrowRight", 39, None),
    "pageup": ("PageUp", "PageUp", 33, None),
    "pagedown": ("PageDown", "PageDown", 34, None),
    "home": ("Home", "Home", 36, None),
    "end": ("End", "End", 35, None),
}

# Chrome DevTools Protocol Input.dispatchKeyEvent modifiers bitmask.
MODIFIER_BITS: Dict[str, int] = {
    "alt": 1,
    "option": 1,
    "control": 2,
    "ctrl": 2,
    "meta": 4,
    "command": 4,
    "cmd": 4,
    "shift": 8,
}

# Editing commands for Meta/Control shortcuts on macOS & desktop Chrome.
EDITING_SHORTCUT_COMMANDS: Dict[str, List[str]] = {
    "a": ["selectAll"],
    "c": ["copy"],
    "v": ["paste"],
    "x": ["cut"],
    "z": ["undo"],
}


class SimpleWebSocket:
    """Minimal RFC 6455 WebSocket client for localhost Chrome CDP."""

    def __init__(self, ws_url: str, timeout: float = 30.0):
        parsed = urllib.parse.urlparse(ws_url)
        if parsed.scheme != "ws":
            raise ValueError(f"Only ws:// is supported, got: {ws_url}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query

        self.timeout = timeout
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"\r\n"
        )
        self.sock.sendall(req.encode("ascii"))

        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake failed: EOF")
            buf += chunk

        header_bytes, rest = buf.split(b"\r\n\r\n", 1)
        status_line = header_bytes.split(b"\r\n", 1)[0].decode("latin1")
        if " 101 " not in status_line:
            raise ConnectionError(f"WebSocket upgrade rejected: {status_line}")

        expected_accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected_accept.encode("ascii") not in header_bytes:
            raise ConnectionError("WebSocket Sec-WebSocket-Accept mismatch")

        self._rx_buf = bytearray(rest)

    def _recv_exact(self, n: int) -> bytes:
        while len(self._rx_buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self._rx_buf)))
            if not chunk:
                raise ConnectionError("WebSocket closed unexpectedly")
            self._rx_buf.extend(chunk)
        out = bytes(self._rx_buf[:n])
        del self._rx_buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask_key = os.urandom(4)
        length = len(payload)
        header = bytearray()
        header.append(0x80 | opcode)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def recv_text(self) -> str:
        fragments: List[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask_key = self._recv_exact(4) if masked else None
            payload = self._recv_exact(length)
            if mask_key:
                payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

            if opcode == 0x8:
                raise ConnectionError("WebSocket closed by peer")
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            fragments.append(payload)
            if fin:
                return b"".join(fragments).decode("utf-8", errors="replace")

    def close(self) -> None:
        try:
            self._send_frame(0x8, b"")
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass


def check_cdp_reachable(cdp_url: str, timeout: float = 5.0) -> Dict[str, Any]:
    """Verify Chrome CDP HTTP endpoint is reachable and return /json/version payload."""
    url = f"{cdp_url.rstrip('/')}/json/version"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Chrome CDP returned HTTP {resp.status} at {url}")
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"Chrome CDP is unreachable at {cdp_url} ({exc}). "
            f"Start visible Chrome with --remote-debugging-port before running tau-local-browser."
        ) from exc


def list_cdp_page_targets(cdp_url: str) -> List[Dict[str, Any]]:
    """Return all open 'page' targets from the Chrome CDP /json/list endpoint."""
    with urllib.request.urlopen(f"{cdp_url.rstrip('/')}/json/list", timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [t for t in data if isinstance(t, dict) and t.get("type") == "page"]


def close_cdp_target(cdp_url: str, target_id: str) -> bool:
    """Close a Chrome CDP target by ID via /json/close/{id} (best-effort with 1 retry)."""
    tid = str(target_id or "").strip()
    if not tid:
        return False
    base = cdp_url.rstrip("/")
    for _ in range(2):
        try:
            req = urllib.request.Request(f"{base}/json/close/{tid}")
            with urllib.request.urlopen(req, timeout=5) as _:
                return True
        except Exception:
            time.sleep(0.15)
    return False


def count_cdp_page_tabs(cdp_url: str) -> int:
    """Count open 'page' targets on the Chrome CDP endpoint."""
    try:
        return len(list_cdp_page_targets(cdp_url))
    except Exception:
        return -1


def parse_modifier_mask(modifiers: Optional[Sequence[str]]) -> int:
    """Convert modifier names (e.g. ['Meta', 'Shift']) to a CDP modifier bitmask."""
    if not modifiers:
        return 0
    mask = 0
    for item in modifiers:
        key = str(item or "").strip().lower()
        mask |= MODIFIER_BITS.get(key, 0)
    return mask


FRAME_OWNER_RECT_JS = """
function() {
  const cs = window.getComputedStyle(this);
  const r = this.getBoundingClientRect();
  const bl = parseFloat(cs.borderLeftWidth) || 0;
  const bt = parseFloat(cs.borderTopWidth) || 0;
  const pl = parseFloat(cs.paddingLeft) || 0;
  const pt = parseFloat(cs.paddingTop) || 0;
  const br = parseFloat(cs.borderRightWidth) || 0;
  const bb = parseFloat(cs.borderBottomWidth) || 0;
  const pr = parseFloat(cs.paddingRight) || 0;
  const pb = parseFloat(cs.paddingBottom) || 0;

  let ox = r.left + bl + pl;
  let oy = r.top + bt + pt;
  const w = Math.max(0, r.width - bl - pl - br - pr);
  const h = Math.max(0, r.height - bt - pt - bb - pb);
  let visible = (
    cs.display !== "none" &&
    cs.visibility !== "hidden" &&
    parseFloat(cs.opacity) !== 0 &&
    w >= 4 &&
    h >= 4
  );

  // If this <iframe> lives inside a same-origin ancestor iframe within the same session,
  // accumulate the ancestor iframe offsets up to this session's root window.
  let win = this.ownerDocument && this.ownerDocument.defaultView;
  let guard = 0;
  while (win && win !== window && guard < 8) {
    guard += 1;
    let fe = null;
    try {
      fe = win.frameElement;
    } catch (e) {
      break;
    }
    if (!fe) break;
    const pwin = fe.ownerDocument && fe.ownerDocument.defaultView;
    const pcs = pwin ? pwin.getComputedStyle(fe) : null;
    const fr = fe.getBoundingClientRect();
    const fbl = pcs ? (parseFloat(pcs.borderLeftWidth) || 0) : 0;
    const fbt = pcs ? (parseFloat(pcs.borderTopWidth) || 0) : 0;
    const fpl = pcs ? (parseFloat(pcs.paddingLeft) || 0) : 0;
    const fpt = pcs ? (parseFloat(pcs.paddingTop) || 0) : 0;
    if (pcs && (pcs.display === "none" || pcs.visibility === "hidden" || parseFloat(pcs.opacity) === 0)) {
      visible = false;
    }
    ox += fr.left + fbl + fpl;
    oy += fr.top + fbt + fpt;
    win = pwin;
  }

  return {
    x: ox,
    y: oy,
    w,
    h,
    visible,
    src: this.getAttribute("src") || "",
    title: this.getAttribute("title") || "",
    name: this.getAttribute("name") || ""
  };
}
"""


def match_attach_target(pages: List[Dict[str, Any]], selector: str) -> Dict[str, Any]:
    """Pick exactly one page target by exact CDP target id or unique http(s) URL prefix.

    Raises RuntimeError (fail closed) on zero or multiple matches, or when the target has no
    DevTools websocket (already claimed by an exclusive client).
    """
    sel = (selector or "").strip()
    if not sel:
        raise RuntimeError("attach refused: empty tab selector")
    matches = [t for t in pages if t.get("id") == sel]
    if not matches and sel.lower().startswith(("http://", "https://")):
        matches = [t for t in pages if str(t.get("url") or "").startswith(sel)]
    if len(matches) != 1:
        raise RuntimeError(
            f"attach refused: {len(matches)} page targets match {sel!r} (need exactly 1)"
        )
    if "webSocketDebuggerUrl" not in matches[0]:
        raise RuntimeError("attach refused: target already has an exclusive DevTools client")
    return matches[0]


class CDPBrowserTab:
    """Isolated tab controller over Chrome DevTools Protocol (with flattened OOPIF support)."""

    def __init__(self, cdp_url: str, settle_s: float = 0.45):
        self.cdp_url = cdp_url.rstrip("/")
        self.settle_s = settle_s
        self.target_id: Optional[str] = None
        # False when attached to a pre-existing user tab: close() must then only detach.
        self.owns_target: bool = True
        # Host of an attached user tab at attach time ("" for non-http tabs); None when tau owns
        # the tab. 1Password fills on an attached tab are bound to this host (runner.py).
        self.attached_host: Optional[str] = None
        self.ws: Optional[SimpleWebSocket] = None
        self._msg_id = 0
        self.last_dialog_type: str = ""
        self.last_dialog_text: str = ""
        self.last_dialog: Optional[Dict[str, str]] = None
        # sessionId -> {"sessionId", "targetId", "type", "url", "title", "parentSessionId"}
        self.attached_targets: Dict[str, Dict[str, Any]] = {}

    def consume_last_dialog(self) -> Optional[Dict[str, str]]:
        """Return and clear the most recently dismissed JavaScript dialog record."""
        dlg = self.last_dialog
        self.last_dialog = None
        self.last_dialog_type = ""
        self.last_dialog_text = ""
        return dlg

    def open_tab(self, start_url: str = "about:blank") -> None:
        encoded = urllib.parse.quote(start_url, safe=":/?#[]@!$&'()*+,;=-._~")
        url = f"{self.cdp_url}/json/new?{encoded}"
        target = None
        for method in ("PUT", "GET"):
            try:
                req = urllib.request.Request(url, method=method)
                with urllib.request.urlopen(req, timeout=10) as resp:
                    target = json.loads(resp.read().decode("utf-8"))
                    break
            except urllib.error.HTTPError as e:
                if method == "PUT" and e.code == 405:
                    continue
                raise
        if not target or "webSocketDebuggerUrl" not in target:
            raise RuntimeError(f"Failed to open CDP tab: {target}")
        # Activate the newly created tab before opening the WebSocket so a background/App-Nap
        # Chrome window wakes its renderer promptly instead of stalling Page/Runtime enable.
        tid = target.get("id")
        if tid:
            try:
                act_req = urllib.request.Request(f"{self.cdp_url}/json/activate/{tid}")
                with urllib.request.urlopen(act_req, timeout=3) as _:
                    pass
            except Exception:
                pass
        self.owns_target = True
        self.attached_host = None
        self._connect(target)

    def list_page_targets(self) -> List[Dict[str, Any]]:
        return list_cdp_page_targets(self.cdp_url)

    def connect_target(
        self,
        target: Dict[str, Any],
        *,
        owns_target: bool = True,
        attached_host: Optional[str] = None,
    ) -> str:
        """Connect to a known CDP page target dict and bring it to front."""
        if not target or "webSocketDebuggerUrl" not in target:
            raise RuntimeError(f"Failed to connect to CDP target: {target}")
        tid = target.get("id")
        if tid:
            try:
                act_req = urllib.request.Request(f"{self.cdp_url}/json/activate/{tid}")
                with urllib.request.urlopen(act_req, timeout=3) as _:
                    pass
            except Exception:
                pass
        self.owns_target = owns_target
        self.attached_host = attached_host
        self._connect(target)
        if self.target_id:
            try:
                self.send("Target.activateTarget", {"targetId": self.target_id})
            except Exception:
                pass
        return self.target_id or ""

    def detach(self) -> None:
        """Disconnect WebSocket cleanly without closing the underlying Chrome tab."""
        if self.ws:
            self.ws.close()
            self.ws = None
        self.attached_targets.clear()

    def attach_tab(self, selector: str) -> str:
        """Attach to an EXISTING page target by exact target id or unique http(s) URL prefix.

        Fails closed on zero or ambiguous matches. Never creates or closes targets.
        """
        pages = self.list_page_targets()
        target = match_attach_target(pages, selector)
        parsed = urllib.parse.urlparse(str(target.get("url") or ""))
        self.attached_host = (
            (parsed.hostname or "").lower() if parsed.scheme in ("http", "https") else ""
        )
        self.owns_target = False
        self._connect(target)
        return self.target_id or ""

    def _connect(self, target: Dict[str, Any]) -> None:
        self.target_id = target["id"]
        self.attached_targets.clear()
        self.ws = SimpleWebSocket(target["webSocketDebuggerUrl"], timeout=30.0)
        self.send("Page.enable")
        self.send("Runtime.enable")
        try:
            self.send("DOM.enable")
        except (TimeoutError, socket.timeout):
            raise
        except Exception:
            pass
        try:
            self.send(
                "Target.setAutoAttach",
                {
                    "autoAttach": True,
                    "waitForDebuggerOnStart": False,
                    "flatten": True,
                },
            )
        except (TimeoutError, socket.timeout):
            raise
        except Exception:
            pass
        try:
            self.send("Page.bringToFront")
        except (TimeoutError, socket.timeout):
            raise
        except Exception:
            pass
        try:
            self.send("Emulation.setFocusEmulationEnabled", {"enabled": True})
        except (TimeoutError, socket.timeout):
            raise
        except Exception:
            pass

    def _prune_detached_children(self, parent_sid: str) -> None:
        to_remove = [
            sid
            for sid, info in self.attached_targets.items()
            if info.get("parentSessionId") == parent_sid
        ]
        for child_sid in to_remove:
            self.attached_targets.pop(child_sid, None)
            self._prune_detached_children(child_sid)

    def _handle_event(self, msg: Dict[str, Any]) -> None:
        method = msg.get("method")
        if not method:
            return
        params = msg.get("params") or {}
        event_sid = msg.get("sessionId")

        if method == "Page.javascriptDialogOpening":
            dialog_type = str(params.get("type") or "dialog")
            dialog_msg = str(params.get("message") or "")
            self.last_dialog_type = dialog_type
            self.last_dialog_text = dialog_msg
            self.last_dialog = {
                "type": dialog_type,
                "message": dialog_msg,
                "action": "dismissed",
            }
            self._send_no_wait(
                "Page.handleJavaScriptDialog",
                {"accept": False},
                session_id=event_sid,
            )
            return

        if method == "Target.attachedToTarget":
            sid = params.get("sessionId")
            tinfo = params.get("targetInfo") or {}
            if sid:
                ttype = str(tinfo.get("type") or "")
                self.attached_targets[sid] = {
                    "sessionId": sid,
                    "targetId": str(tinfo.get("targetId") or ""),
                    "type": ttype,
                    "url": str(tinfo.get("url") or ""),
                    "title": str(tinfo.get("title") or ""),
                    "parentSessionId": event_sid,
                }
                # Enable nested OOPIF auto-attach and DOM/Runtime on attached iframe targets.
                if ttype == "iframe":
                    try:
                        self._send_no_wait(
                            "Target.setAutoAttach",
                            {
                                "autoAttach": True,
                                "waitForDebuggerOnStart": False,
                                "flatten": True,
                            },
                            session_id=sid,
                        )
                        self._send_no_wait("Runtime.enable", session_id=sid)
                        self._send_no_wait("DOM.enable", session_id=sid)
                    except Exception:
                        pass
            return

        if method == "Target.detachedFromTarget":
            sid = params.get("sessionId")
            if sid:
                self.attached_targets.pop(sid, None)
                self._prune_detached_children(sid)
            return

        if method == "Target.targetInfoChanged":
            tinfo = params.get("targetInfo") or {}
            tid = str(tinfo.get("targetId") or "")
            if tid:
                for info in self.attached_targets.values():
                    if info.get("targetId") == tid:
                        if "url" in tinfo:
                            info["url"] = str(tinfo.get("url") or "")
                        if "title" in tinfo:
                            info["title"] = str(tinfo.get("title") or "")
                        if "type" in tinfo:
                            info["type"] = str(tinfo.get("type") or "")

    def _send_no_wait(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> int:
        if not self.ws:
            raise RuntimeError("CDP WebSocket not connected")
        self._msg_id += 1
        req_id = self._msg_id
        payload: Dict[str, Any] = {"id": req_id, "method": method}
        if params:
            payload["params"] = params
        if session_id:
            payload["sessionId"] = session_id
        self.ws.send_text(json.dumps(payload))
        return req_id

    def send(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        req_id = self._send_no_wait(method, params, session_id=session_id)
        while True:
            raw = self.ws.recv_text()
            msg = json.loads(raw)
            if "method" in msg and "id" not in msg:
                self._handle_event(msg)
                continue
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP error in {method}: {msg['error']}")
                return msg.get("result", {})

    def list_iframe_sessions(self) -> List[Dict[str, Any]]:
        """Return currently attached child iframe target records (shallow copy)."""
        return [
            dict(info)
            for info in self.attached_targets.values()
            if info.get("type") == "iframe"
        ]

    def _resolve_oopif_local_owner_rect(
        self,
        frame_id: str,
        parent_session_id: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        """Compute an OOPIF's content-box rect in its parent session's CSS viewport coordinates."""
        if not frame_id:
            return None
        try:
            owner = self.send(
                "DOM.getFrameOwner",
                {"frameId": frame_id},
                session_id=parent_session_id,
            )
        except Exception:
            return None

        backend_node_id = owner.get("backendNodeId")
        if not backend_node_id:
            return None

        # Primary path: resolve the <iframe> DOM node and read getBoundingClientRect() + border/padding
        # so scroll offsets, fixed positioning, and same-origin intermediate iframes are exact.
        try:
            resolved = self.send(
                "DOM.resolveNode",
                {"backendNodeId": backend_node_id},
                session_id=parent_session_id,
            )
            obj_id = (resolved.get("object") or {}).get("objectId")
            if obj_id:
                res = self.send(
                    "Runtime.callFunctionOn",
                    {
                        "objectId": obj_id,
                        "functionDeclaration": FRAME_OWNER_RECT_JS,
                        "returnByValue": True,
                    },
                    session_id=parent_session_id,
                )
                val = (res.get("result") or {}).get("value")
                if isinstance(val, dict):
                    return val
        except Exception:
            pass

        # Fallback path: DOM.getBoxModel content quad adjusted by parent scroll offsets.
        try:
            bm = self.send(
                "DOM.getBoxModel",
                {"backendNodeId": backend_node_id},
                session_id=parent_session_id,
            )
            model = bm.get("model") or {}
            content = model.get("content") or []
            if len(content) >= 8:
                xs = [float(content[0]), float(content[2]), float(content[4]), float(content[6])]
                ys = [float(content[1]), float(content[3]), float(content[5]), float(content[7])]
                scroll = self.eval_js(
                    "({sx: window.scrollX || 0, sy: window.scrollY || 0})",
                    session_id=parent_session_id,
                ) or {"sx": 0.0, "sy": 0.0}
                x = min(xs) - float(scroll.get("sx", 0.0))
                y = min(ys) - float(scroll.get("sy", 0.0))
                w = max(0.0, max(xs) - min(xs))
                h = max(0.0, max(ys) - min(ys))
                return {
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "visible": w >= 4.0 and h >= 4.0,
                    "src": "",
                    "title": "",
                    "name": "",
                }
        except Exception:
            pass

        return None

    def get_oopif_viewport_rect(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Compute the attached OOPIF's content-box rect in TOP-LEVEL CSS viewport coordinates,
        walking any nested parentSessionId chain.
        """
        chain: List[Dict[str, Any]] = []
        cur_sid: Optional[str] = session_id
        seen = set()
        while cur_sid and cur_sid not in seen:
            seen.add(cur_sid)
            info = self.attached_targets.get(cur_sid)
            if not info:
                return None
            chain.append(info)
            cur_sid = info.get("parentSessionId")

        if not chain:
            return None

        # Walk from outermost attached frame down to the target session.
        total_x = 0.0
        total_y = 0.0
        last_w = 0.0
        last_h = 0.0
        visible = True
        meta_src = ""
        meta_title = ""
        meta_name = ""

        for info in reversed(chain):
            frame_id = info.get("targetId") or ""
            parent_sid = info.get("parentSessionId")
            rect = self._resolve_oopif_local_owner_rect(frame_id, parent_sid)
            if rect is None:
                # Try querying Page.getFrameTree on the child session to confirm frameId.
                try:
                    ft = self.send("Page.getFrameTree", session_id=info["sessionId"])
                    alt_fid = ((ft.get("frameTree") or {}).get("frame") or {}).get("id")
                    if alt_fid and alt_fid != frame_id:
                        rect = self._resolve_oopif_local_owner_rect(alt_fid, parent_sid)
                except Exception:
                    rect = None
            if rect is None:
                return None
            total_x += float(rect.get("x", 0.0))
            total_y += float(rect.get("y", 0.0))
            last_w = float(rect.get("w", 0.0))
            last_h = float(rect.get("h", 0.0))
            if not rect.get("visible", True):
                visible = False
            meta_src = str(rect.get("src") or meta_src)
            meta_title = str(rect.get("title") or meta_title)
            meta_name = str(rect.get("name") or meta_name)

        return {
            "x": total_x,
            "y": total_y,
            "w": last_w,
            "h": last_h,
            "visible": visible,
            "src": meta_src,
            "title": meta_title,
            "name": meta_name,
        }

    def scroll_oopif_owner_into_view(self, session_id: str) -> bool:
        """Best-effort scroll the <iframe> element owning `session_id` into view."""
        info = self.attached_targets.get(session_id)
        if not info:
            return False
        frame_id = info.get("targetId") or ""
        parent_sid = info.get("parentSessionId")
        if not frame_id:
            return False
        try:
            owner = self.send(
                "DOM.getFrameOwner",
                {"frameId": frame_id},
                session_id=parent_sid,
            )
            backend_node_id = owner.get("backendNodeId")
            if not backend_node_id:
                return False
            resolved = self.send(
                "DOM.resolveNode",
                {"backendNodeId": backend_node_id},
                session_id=parent_sid,
            )
            obj_id = (resolved.get("object") or {}).get("objectId")
            if not obj_id:
                return False
            self.send(
                "Runtime.callFunctionOn",
                {
                    "objectId": obj_id,
                    "functionDeclaration": 'function() { this.scrollIntoView({block: "center", inline: "center"}); return true; }',
                    "returnByValue": True,
                },
                session_id=parent_sid,
            )
            return True
        except Exception:
            return False

    def navigate(self, url: str, wait_s: float = 2.5) -> None:
        self.send("Page.navigate", {"url": url})
        self.wait_ready(timeout_s=max(wait_s, 8.0), settle_s=max(self.settle_s, 0.5))

    def wait_ready(self, timeout_s: float = 8.0, settle_s: Optional[float] = None) -> None:
        if settle_s is None:
            settle_s = self.settle_s
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                res = self.eval_js("document.readyState")
                if res == "complete":
                    break
            except Exception:
                pass
            time.sleep(0.12)
        if settle_s > 0:
            time.sleep(settle_s)

    def eval_js(self, expr: str, session_id: Optional[str] = None) -> Any:
        res = self.send(
            "Runtime.evaluate",
            {
                "expression": expr,
                "returnByValue": True,
                "awaitPromise": True,
            },
            session_id=session_id,
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def click_css(self, x: float, y: float) -> None:
        """Dispatch a real mouse move + left click at top-level CSS viewport coordinates (x, y)."""
        cx = round(float(x), 2)
        cy = round(float(y), 2)
        self.send(
            "Input.dispatchMouseEvent",
            {"type": "mouseMoved", "x": cx, "y": cy, "button": "none"},
        )
        self.send(
            "Input.dispatchMouseEvent",
            {"type": "mousePressed", "x": cx, "y": cy, "button": "left", "clickCount": 1},
        )
        self.send(
            "Input.dispatchMouseEvent",
            {"type": "mouseReleased", "x": cx, "y": cy, "button": "left", "clickCount": 1},
        )

    def scroll_wheel(self, x: float, y: float, delta_x: float, delta_y: float) -> None:
        """Dispatch a real CDP mouseWheel scroll event at CSS coordinates (x, y)."""
        self.send(
            "Input.dispatchMouseEvent",
            {
                "type": "mouseWheel",
                "x": round(float(x), 2),
                "y": round(float(y), 2),
                "deltaX": round(float(delta_x), 2),
                "deltaY": round(float(delta_y), 2),
            },
        )

    def insert_text(self, text: str) -> None:
        """Insert text into the currently focused element via CDP Input.insertText."""
        self.send("Input.insertText", {"text": text})

    def press_key(
        self,
        key_name: str,
        modifiers: Optional[Sequence[str]] = None,
        commands: Optional[Sequence[str]] = None,
    ) -> None:
        """Dispatch a real CDP keyDown + keyUp pair with optional modifiers and editing commands."""
        raw = str(key_name or "").strip()
        if not raw:
            return
        mod_mask = parse_modifier_mask(modifiers)

        spec = KEY_DEFINITIONS.get(raw.lower())
        if spec:
            key, code, vk, txt = spec
        elif len(raw) == 1:
            key = raw
            code = f"Key{raw.upper()}" if raw.isalpha() else ""
            vk = ord(raw.upper())
            txt = raw
        else:
            key = raw
            code = raw
            vk = 0
            txt = None

        # Do not attach literal text when Control or Meta shortcut modifiers are held.
        has_cmd_or_ctrl = bool(mod_mask & (2 | 4))
        effective_commands: Optional[List[str]] = list(commands) if commands else None
        if effective_commands is None and has_cmd_or_ctrl and len(raw) == 1:
            shortcut = EDITING_SHORTCUT_COMMANDS.get(raw.lower())
            if shortcut:
                effective_commands = list(shortcut)

        down_params: Dict[str, Any] = {
            "type": "keyDown",
            "key": key,
            "code": code,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
        }
        up_params: Dict[str, Any] = {
            "type": "keyUp",
            "key": key,
            "code": code,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
        }
        if mod_mask:
            down_params["modifiers"] = mod_mask
            up_params["modifiers"] = mod_mask
        if txt is not None and not has_cmd_or_ctrl:
            down_params["text"] = txt
            down_params["unmodifiedText"] = txt
        if effective_commands:
            down_params["commands"] = effective_commands

        self.send("Input.dispatchKeyEvent", down_params)
        self.send("Input.dispatchKeyEvent", up_params)

    def clear_focused(self) -> None:
        """
        Clear the currently focused input/editor via CDP-native key events
        (Select All via Meta+a on macOS / Control+a elsewhere + commands=['selectAll'],
        followed by Backspace). Works seamlessly across cross-origin OOPIFs.
        """
        primary_mod = "Meta" if sys.platform == "darwin" else "Control"
        self.press_key("a", modifiers=[primary_mod], commands=["selectAll"])
        self.press_key("Backspace")

    def capture_screenshot_png(self) -> bytes:
        """Capture current viewport as PNG bytes (native DPR; caller resizes as needed)."""
        res = self.send(
            "Page.captureScreenshot",
            {"format": "png", "fromSurface": True},
        )
        return base64.b64decode(res["data"])

    def close(self) -> None:
        self.detach()
        if self.target_id and not self.owns_target:
            # Detach only: never close a tab the user opened.
            self.target_id = None
        elif self.target_id:
            tid = self.target_id
            self.target_id = None
            close_cdp_target(self.cdp_url, tid)
