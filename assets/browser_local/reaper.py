#!/usr/bin/env python3
"""
Detached idle-reaper watcher for tau-local-browser's on-demand mlx_vlm.server.

Monitors ~/.local/state/tau-local-browser/last_activity and active.<pid> markers.
After `idle_timeout` seconds with no active runners and no model activity,
acquires server.lock, verifies server.pid belongs to the current user and runs
mlx_vlm.server, unloads Metal weights via POST /unload, terminates mlx_vlm.server
cleanly, cleans up PID/port files, and exits.
"""

import argparse
import fcntl
import os
import signal
import stat
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

DEFAULT_STATE_DIR = Path.home() / ".local" / "state" / "tau-local-browser"


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [reaper pid={os.getpid()}] {msg}", flush=True)


def ensure_private_state_dir(state_dir: Path) -> Path:
    """Create or validate a private 0700 state directory owned by the current user (never a symlink)."""
    state_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(state_dir, 0o700)
    except FileExistsError:
        pass
    st = os.lstat(state_dir)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"Refusing to use non-directory or symlink state dir: {state_dir}")
    if st.st_uid != os.getuid():
        raise RuntimeError(
            f"Refusing to use state dir {state_dir}: owned by uid {st.st_uid}, expected {os.getuid()}"
        )
    os.chmod(state_dir, 0o700)
    return state_dir


def open_private_file(path: Path, flags: int, mode_str: str) -> Any:
    """Open a regular file owned by current UID with O_NOFOLLOW and mode 0600."""
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags | o_nofollow, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Refusing to use non-regular state file: {path}")
        if st.st_uid != os.getuid():
            raise RuntimeError(
                f"Refusing to use state file {path}: owned by uid {st.st_uid}, expected {os.getuid()}"
            )
        os.fchmod(fd, 0o600)
    except Exception:
        os.close(fd)
        raise
    return os.fdopen(fd, mode_str, encoding="utf-8")


def read_private_text(path: Path) -> Optional[str]:
    try:
        with open_private_file(path, os.O_RDONLY, "r") as fp:
            return fp.read()
    except Exception:
        return None


def write_private_text(path: Path, content: str) -> None:
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    fd = os.open(
        str(tmp_path),
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | o_nofollow,
        0o600,
    )
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(content)
            fp.flush()
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return False
    except OSError:
        return False


def is_owned_mlx_server_pid(pid: int) -> bool:
    """Verify via `ps` that `pid` is owned by current UID and runs `mlx_vlm.server`."""
    if pid <= 0:
        return False
    try:
        res = subprocess.run(
            ["ps", "-ww", "-p", str(pid), "-o", "uid=,args="],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except Exception:
        return False
    if res.returncode != 0:
        return False
    line = res.stdout.strip()
    if not line:
        return False
    parts = line.split(None, 1)
    if len(parts) < 2:
        return False
    try:
        uid = int(parts[0])
    except ValueError:
        return False
    if uid != os.getuid():
        return False
    return "mlx_vlm.server" in parts[1]


def read_int(path: Path) -> Optional[int]:
    raw = read_private_text(path)
    if raw is None:
        return None
    try:
        return int(raw.strip())
    except Exception:
        return None


def read_float(path: Path) -> Optional[float]:
    raw = read_private_text(path)
    if raw is None:
        return None
    try:
        return float(raw.strip())
    except Exception:
        return None


def has_active_runners(state_dir: Path) -> bool:
    active = False
    for marker in state_dir.glob("active.*"):
        suffix = marker.name.split(".", 1)[1]
        if not suffix.isdigit():
            continue
        pid = int(suffix)
        if pid_alive(pid):
            active = True
        else:
            try:
                marker.unlink()
            except OSError:
                pass
    return active


def unload_server(port: int) -> None:
    url = f"http://127.0.0.1:{port}/unload"
    req = urllib.request.Request(
        url,
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            log(f"POST /unload -> HTTP {resp.status}")
    except Exception as exc:
        log(f"POST /unload best-effort note: {exc}")


def _signal_verified_mlx_pid(pid: int, sig: int) -> bool:
    """Send `sig` to `pid` (or its own process group if session leader) ONLY after verifying identity."""
    if not is_owned_mlx_server_pid(pid):
        log(f"refusing to signal pid={pid}: not an owned mlx_vlm.server process")
        return False
    try:
        pgid = os.getpgid(pid)
    except OSError:
        pgid = -1
    try:
        if pgid == pid and pgid != os.getpgrp():
            os.killpg(pgid, sig)
        else:
            os.kill(pid, sig)
        return True
    except OSError:
        return False


def stop_server_pid(pid: int) -> None:
    if not pid_alive(pid):
        return
    if not _signal_verified_mlx_pid(pid, signal.SIGTERM):
        return
    deadline = time.time() + 10.0
    while time.time() < deadline:
        if not pid_alive(pid):
            log(f"mlx_vlm.server pid={pid} exited cleanly after SIGTERM")
            return
        time.sleep(0.25)
    if _signal_verified_mlx_pid(pid, signal.SIGKILL):
        log(f"mlx_vlm.server pid={pid} force-killed via SIGKILL")


def main() -> int:
    ap = argparse.ArgumentParser(description="Idle reaper for tau-local-browser mlx_vlm.server")
    ap.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--idle-timeout", type=int, default=600)
    args = ap.parse_args()

    state_dir = ensure_private_state_dir(Path(os.path.expanduser(args.state_dir)))

    reaper_lock_path = state_dir / "reaper.lock"
    reaper_lock_fp = open_private_file(reaper_lock_path, os.O_RDWR | os.O_CREAT, "a+")
    try:
        fcntl.flock(reaper_lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        # Another reaper is already active for this state_dir.
        reaper_lock_fp.close()
        return 0

    reaper_pid_path = state_dir / "reaper.pid"
    server_pid_path = state_dir / "server.pid"
    server_port_path = state_dir / "server.port"
    last_activity_path = state_dir / "last_activity"
    idle_timeout_path = state_dir / "idle_timeout"
    server_lock_path = state_dir / "server.lock"

    write_private_text(reaper_pid_path, f"{os.getpid()}\n")
    log(f"armed for port={args.port} default_idle_timeout={args.idle_timeout}s")

    try:
        while True:
            cur_timeout = read_int(idle_timeout_path)
            if cur_timeout is None or cur_timeout <= 0:
                cur_timeout = args.idle_timeout

            sleep_s = min(10.0, max(1.0, cur_timeout / 4.0))
            time.sleep(sleep_s)

            server_pid = read_int(server_pid_path)
            if server_pid is None or not pid_alive(server_pid) or not is_owned_mlx_server_pid(server_pid):
                log(f"mlx_vlm.server (pid={server_pid}) is no longer running; exiting reaper")
                try:
                    server_pid_path.unlink(missing_ok=True)
                    server_port_path.unlink(missing_ok=True)
                except OSError:
                    pass
                return 0

            if has_active_runners(state_dir):
                continue

            last_ts = read_float(last_activity_path)
            if last_ts is None:
                last_ts = time.time()
                write_private_text(last_activity_path, f"{last_ts:.3f}\n")
                continue

            idle_for = time.time() - last_ts
            if idle_for < cur_timeout:
                continue

            # Acquire server.lock to avoid racing with a newly starting runner.
            with open_private_file(server_lock_path, os.O_RDWR | os.O_CREAT, "a+") as slock:
                fcntl.flock(slock.fileno(), fcntl.LOCK_EX)
                try:
                    if has_active_runners(state_dir):
                        continue
                    fresh_ts = read_float(last_activity_path) or last_ts
                    fresh_timeout = read_int(idle_timeout_path) or cur_timeout
                    if (time.time() - fresh_ts) < fresh_timeout:
                        continue
                    fresh_pid = read_int(server_pid_path)
                    if fresh_pid is None or not pid_alive(fresh_pid) or not is_owned_mlx_server_pid(fresh_pid):
                        server_pid_path.unlink(missing_ok=True)
                        server_port_path.unlink(missing_ok=True)
                        return 0

                    active_port = read_int(server_port_path) or args.port
                    log(
                        f"idle for {time.time() - fresh_ts:.1f}s >= {fresh_timeout}s; "
                        f"unloading and stopping mlx_vlm.server pid={fresh_pid} on :{active_port}"
                    )
                    unload_server(active_port)
                    stop_server_pid(fresh_pid)
                    server_pid_path.unlink(missing_ok=True)
                    server_port_path.unlink(missing_ok=True)
                    return 0
                finally:
                    fcntl.flock(slock.fileno(), fcntl.LOCK_UN)
    finally:
        try:
            if read_int(reaper_pid_path) == os.getpid():
                reaper_pid_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            fcntl.flock(reaper_lock_fp.fileno(), fcntl.LOCK_UN)
            reaper_lock_fp.close()
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
