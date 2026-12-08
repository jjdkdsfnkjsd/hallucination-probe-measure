#!/usr/bin/env python
"""ORGAD-AUDIT watchdog (from TP-AUDIT): enforces the spending cap for the instance in .state/state.json.

Started by launch.py right after the instance is created. Loop:
  - job finished (DONE) or failed (FAILED)  -> retrieve -> sha256 verify -> destroy
  - soft deadline (hard minus the margin)   -> retrieve what exists -> sha256 verify -> destroy
  - hard deadline (budget left or lifetime, whichever first) -> destroy, whatever state retrieval is in
The instance is always destroyed on the way out. No process is ever killed by
name: a PID file guards against a second watchdog, and stopping the remote job
is done by destroying the instance.

  python watchdog.py            run (normally started by launch.py)
  python watchdog.py --status   print state and deadlines, change nothing
"""
import argparse
import os
import sys
import time

import vast_util as V

POLL_S = 60
MAX_RETRIEVE_TRIES = 8

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def keep_awake(on):
    """Windows: hold (or release) a power request so idle sleep cannot pause this process.

    Same mechanism powercfg /requests lists. It changes no power settings and Windows
    drops the request by itself when this process exits, so nothing needs restoring
    even after a crash. It does not override closing the lid or pressing the power button.
    """
    if sys.platform != "win32":
        return None
    import ctypes
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags)))


def sync(state, budget_s):
    """Copy finished files of /workspace/out that are missing locally or differ in size, one by one.

    Called on every poll while the job runs, so that the final retrieval has little left to copy. Instance 64404403
    (2026-12-07) lost a complete run: about 2 GB were copied only at the soft deadline, the link gave 0.7 MB/s, the
    connection was reset and nothing was retried. Returns (copied, still_missing).
    """
    dest = V.RESULTS_DIR / state["run_id"] / "out"
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rc, out, _ = V.ssh(state, f"cd {V.REMOTE_DIR}/out && stat -c '%s %n' * 2>/dev/null", timeout=45)
    if rc != 0:
        return 0, -1
    todo = []
    for line in out.splitlines():
        size, _, name = line.strip().partition(" ")
        if not size.isdigit() or ".tmp" in name or "/" in name:
            continue
        if not ((dest / name).is_file() and (dest / name).stat().st_size == int(size)):
            todo.append(name)
    copied = 0
    for name in todo:
        left = budget_s - (time.time() - t0)
        if left < 20:
            break
        try:
            rc, _ = V.scp(state, [f"{V.REMOTE_DIR}/out/{name}"], dest, timeout=min(300, left))
            copied += rc == 0
        except Exception:
            pass
    return copied, len(todo) - copied


def retrieve(state, budget_s):
    """Copy /workspace/out and job.log, verify sha256 against the instance. Returns (ok, detail)."""
    dest = V.RESULTS_DIR / state["run_id"]
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    left = lambda: max(10, budget_s - (time.time() - t0))

    # Hashes are computed on the instance first, so they describe what was there before the copy.
    rc, remote_sums, err = V.ssh(state, f"cd {V.REMOTE_DIR}/out && sha256sum $(ls | grep -v '\\.tmp')",
                                 timeout=min(180, left()))
    if rc != 0:
        return False, f"remote sha256sum failed: {err.strip()[:200]}"
    try:
        V.scp(state, [f"{V.REMOTE_DIR}/job.log"], dest, timeout=min(120, left()))
    except Exception:
        pass
    dest = dest / "out"
    dest.mkdir(parents=True, exist_ok=True)

    expected = dict(reversed(line.split(None, 1)) for line in remote_sums.splitlines() if line.strip())
    expected = {name.strip().lstrip("*"): digest for name, digest in expected.items()}
    # only the files that are missing or differ are copied, each on its own, so a reset connection loses one file at most
    for name, digest in expected.items():
        if (dest / name).is_file() and V.sha256_file(dest / name) == digest:
            continue
        if left() <= 10:
            break
        try:
            V.scp(state, [f"{V.REMOTE_DIR}/out/{name}"], dest, timeout=min(300, left()))
        except Exception:
            pass
    bad = [n for n, digest in expected.items()
           if not (dest / n).is_file() or V.sha256_file(dest / n) != digest]
    (dest / "SHA256SUMS.verified").write_text(
        "".join(f"{d}  {n}\n" for n, d in sorted(expected.items()) if n not in bad), encoding="utf-8")
    if bad:
        return False, f"sha256 mismatch or missing: {bad[:5]}"
    chunks = sum(1 for n in expected if n.endswith(".npz"))
    return True, f"{len(expected)} files verified ({chunks} chunks) in {dest}"


def markers(state):
    rc, out, _ = V.ssh(state, f"cd {V.REMOTE_DIR}/out 2>/dev/null && ls DONE FAILED 2>/dev/null; "
                              f"ls {V.REMOTE_DIR}/out 2>/dev/null | grep -c 'npz$'", timeout=45)
    if rc == 255:  # ssh itself failed
        return None
    return dict(done="DONE" in out.split(), failed="FAILED" in out.split(),
                chunks=out.strip().splitlines()[-1] if out.strip() else "0")


def run():
    state = V.read_json(V.STATE_FILE)
    if not state:
        sys.exit("no .state/state.json: nothing to watch")
    if V.PID_FILE.exists():
        old = V.PID_FILE.read_text().strip()
        if old.isdigit() and int(old) != os.getpid() and V.pid_alive(int(old)):
            sys.exit(f"watchdog already running with pid {old}")
    V.PID_FILE.write_text(str(os.getpid()))
    V.log(f"keep-awake power request: {keep_awake(True)}")
    iid = state["instance_id"]
    soft, hard = V.deadlines(state)
    V.log(f"watchdog pid {os.getpid()} watching instance {iid}: soft {time.strftime('%H:%M:%S', time.localtime(soft))}, "
          f"hard {time.strftime('%H:%M:%S', time.localtime(hard))}, ${state['dph_total']:.3f}/h")

    status = dict(instance_id=iid, reason=None, retrieved=False, detail=None, destroyed=False)
    tries = 0
    try:
        while True:
            now = time.time()
            state = V.read_json(V.STATE_FILE) or state   # launch.py adds the ssh address later
            if now >= hard:
                status["reason"] = "hard deadline"
                break
            try:
                if V.instance(iid) is None:
                    status.update(reason="instance no longer exists", destroyed=True)
                    break
            except Exception as e:
                V.log(f"instance lookup failed: {e!r}")

            m = None
            if "ssh_host" in state:
                try:
                    m = markers(state)
                except Exception as e:
                    V.log(f"marker check failed: {e!r}")
            reason = ("job finished" if m and m["done"] else "job failed" if m and m["failed"]
                      else "soft deadline" if now >= soft else None)
            V.log(f"elapsed {(now - state['created_at']) / 60:.0f} min, est. spend ${V.spent_estimate(state, now):.2f}, "
                  f"chunks {m['chunks'] if m else '?'}, {reason or 'running'}")
            if reason:
                status["reason"] = reason
                if "ssh_host" in state:
                    tries += 1
                    try:
                        ok, detail = retrieve(state, budget_s=hard - time.time() - 120)
                    except Exception as e:
                        ok, detail = False, repr(e)
                    V.log(f"retrieve attempt {tries}: {'ok' if ok else 'FAILED'}: {detail}")
                    status.update(retrieved=ok, detail=detail)
                    # retried until it works or the hard deadline is near: files already verified are not copied again
                    if ok or tries >= MAX_RETRIEVE_TRIES or time.time() >= hard - 90:
                        break
                    time.sleep(5)
                    continue
                else:
                    break
            elif m is not None:
                try:
                    budget = min(240, hard - time.time() - 180)
                    if budget > 30:
                        copied, missing = sync(state, budget)
                        if copied or missing:
                            V.log(f"sync: copied {copied}, still to copy {missing}")
                except Exception as e:
                    V.log(f"sync failed: {e!r}")
            time.sleep(max(1, min(POLL_S, hard - time.time())))
    finally:
        if not status["destroyed"]:
            status["destroyed"] = V.destroy(iid)
            V.log("instance destroyed" if status["destroyed"]
                  else "DESTROY NOT CONFIRMED: destroy the instance in the Vast console now")
        try:
            status["credit_after"] = V.credit()
            status["credit_used"] = round(state["credit_before"] - status["credit_after"], 4)
        except Exception as e:
            V.log(f"credit lookup failed: {e!r}")
        status["finished_at"] = time.time()
        V.write_json(V.STATUS_FILE, status)
        V.log(f"final: {status}")
        keep_awake(False)
        if V.PID_FILE.exists() and V.PID_FILE.read_text().strip() == str(os.getpid()):
            V.PID_FILE.unlink()


def show_status():
    state = V.read_json(V.STATE_FILE)
    if not state:
        print("no .state/state.json: nothing launched from this checkout")
        return
    soft, hard = V.deadlines(state)
    pid = V.PID_FILE.read_text().strip() if V.PID_FILE.exists() else None
    print(f"instance {state['instance_id']} ({state['gpu_name']}, ${state['dph_total']:.3f}/h)")
    print(f"exists on Vast: {V.instance(state['instance_id']) is not None}")
    print(f"watchdog pid: {pid} alive: {bool(pid and pid.isdigit() and V.pid_alive(int(pid)))}")
    print(f"hard deadline: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(hard))}, "
          f"est. spend so far ${V.spent_estimate(state):.2f}")
    print(f"last watchdog status: {V.read_json(V.STATUS_FILE)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    if ap.parse_args().status:
        show_status()
    else:
        run()
