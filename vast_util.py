"""Shared helpers for launch.py and watchdog.py.

Everything talks to Vast through the `vastai` CLI, which reads the API key
from its own config file. The key is never read, printed or logged here:
only whitelisted fields of `show user` are returned, and the CLI's
--explain / --curl options (which echo the key) are never used.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / ".state"
STATE_FILE = STATE_DIR / "state.json"
STATUS_FILE = STATE_DIR / "watchdog_status.json"
CAMPAIGN_FILE = STATE_DIR / "campaign.json"   # credit before the first launch: the $5 cap is cumulative
PID_FILE = STATE_DIR / "watchdog.pid"
KEY_FILE = STATE_DIR / "id_ed25519"
KNOWN_HOSTS = STATE_DIR / "known_hosts"
RESULTS_DIR = ROOT / "results"

LABEL = "probe_audit"
BUDGET_USD = 7.0          # cumulative cap; $5 until 2026-12-07, then $7 (amendment 6 and its addendum)
LIFETIME_H = 2.0          # hard cap on instance lifetime
BANDWIDTH_RESERVE = 0.25  # USD set aside for model download and result upload
RETRIEVE_MARGIN_S = 10 * 60  # salvage starts this long before the hard deadline
REMOTE_DIR = "/workspace"
# Windows: child console programs (vastai, ssh, scp) must not pop up a console window each time.
NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def vast(*args, timeout=120):
    """Run a vastai command. Returns (returncode, stdout, stderr)."""
    exe = shutil.which("vastai")
    if not exe:
        raise RuntimeError("vastai CLI not found on PATH")
    r = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8", creationflags=NO_WINDOW,
                       errors="replace", timeout=timeout)
    return r.returncode, r.stdout.lstrip("﻿"), r.stderr


def vast_json(*args, timeout=120):
    rc, out, err = vast(*args, "--raw", timeout=timeout)
    if rc != 0:
        raise RuntimeError(f"vastai {' '.join(args[:2])} failed (rc={rc}): {err.strip()[:300]}")
    return json.loads(out)


def credit():
    """Account credit in USD. Only this one field is taken from `show user`."""
    return float(vast_json("show", "user").get("credit"))


def instances():
    data = vast_json("show", "instances")
    return data if isinstance(data, list) else data.get("instances", [])


def instance(iid):
    """The instance dict, or None once it no longer exists."""
    for inst in instances():
        if inst.get("id") == iid:
            return inst
    return None


def destroy(iid, attempts=5):
    """Destroy the instance and confirm it is gone. Returns True on confirmed removal."""
    for n in range(attempts):
        try:
            rc, out, err = vast("destroy", "instance", str(iid), "-y")
            log(f"destroy attempt {n + 1}: rc={rc} {(out or err).strip()[:200]}")
            time.sleep(5)
            if instance(iid) is None:
                return True
        except Exception as e:
            log(f"destroy attempt {n + 1} error: {e!r}")
        time.sleep(10)
    return False


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def deadlines(state):
    """(soft, hard) epoch seconds. Hard = lifetime or budget, whichever comes first."""
    budget = state.get("budget_usd", BUDGET_USD)   # what is left of the cap after earlier launches
    lifetime = state.get("lifetime_h", LIFETIME_H)
    reserve = state.get("bandwidth_reserve", BANDWIDTH_RESERVE)
    hours = max(0.0, min(lifetime, (budget - reserve) / state["dph_total"]))
    hard = state["created_at"] + hours * 3600
    return hard - state.get("retrieve_margin_s", RETRIEVE_MARGIN_S), hard


def spent_estimate(state, now=None):
    now = now or time.time()
    return (now - state["created_at"]) / 3600 * state["dph_total"]


def ssh_base(state):
    return ["-i", str(KEY_FILE), "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={KNOWN_HOSTS}",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]


def ssh(state, command, timeout=60):
    cmd = ["ssh", *ssh_base(state), "-p", str(state["ssh_port"]), f"root@{state['ssh_host']}", command]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW,
                       timeout=timeout, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout, r.stderr


def scp(state, sources, dest, timeout, recursive=False, upload=False):
    remote = lambda p: f"root@{state['ssh_host']}:{p}"
    srcs = list(sources) if upload else [remote(s) for s in sources]
    target = remote(dest) if upload else str(dest)
    cmd = ["scp", *ssh_base(state), "-P", str(state["ssh_port"]), *(["-r"] if recursive else []), *srcs, target]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW,
                       timeout=timeout, stdin=subprocess.DEVNULL)
    return r.returncode, r.stderr


def parse_ssh_url(text):
    m = re.search(r"ssh://root@([^:\s]+):(\d+)", text)
    return (m.group(1), int(m.group(2))) if m else None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pid_alive(pid):
    """Whether a process with this PID exists. Never signals the process."""
    if sys.platform == "win32":
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"], creationflags=NO_WINDOW,
                           capture_output=True, text=True, errors="replace")
        return f'"{pid}"' in r.stdout
    return Path(f"/proc/{pid}").exists()
