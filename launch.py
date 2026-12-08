#!/usr/bin/env python
"""ORGAD-AUDIT launcher: rent one GPU on Vast, start the watchdog, upload and start the job.

  python launch.py MODE          dry run: shows the offer it would rent. Rents nothing.
  python launch.py MODE --go     rents the instance and starts the run. Costs money.

MODE: bench  (50 questions, greedy + K=30 resamples; throughput only, cap $0.50)
      greedy (AnswerableMath_test, greedy answers and features)
      s1     (K=30 resamples at T=1; needs --layers)
      train  (AnswerableMath train split, greedy answers and features; added in amendment 1)

Spending is bounded by watchdog.py, started the moment the instance exists. The $5 cap is
cumulative over all launches (credit difference since the first launch, .state/campaign.json).
"""
import argparse
import subprocess
import sys
import time

import vast_util as V

IMAGE = "vllm/vllm-openai:v0.34.0"   # same image as TP-AUDIT (known to start on these hosts); only torch + transformers are used
DISK_GB = 60
GPU_NAMES = ["RTX_4090", "RTX_5090", "L40S", "RTX_6000Ada", "A40", "RTX_A6000", "RTX_3090_Ti", "RTX_3090"]
MAX_DPH = 0.70
DATA = V.ROOT / "LLMsKnow" / "data"
MODES = {
    "bench": dict(run_args="--modes greedy,s1 --limit 50", lifetime_h=1.0, budget_usd=0.45,   # $0.50 cap minus the $0.05 of the failed first launch
                  bandwidth_reserve=0.10, retrieve_margin_s=5 * 60, data="AnswerableMath_test.csv"),
    "greedy": dict(run_args="--modes greedy", lifetime_h=1.5, data="AnswerableMath_test.csv"),
    "s1": dict(run_args="--modes s1 --seed 0", lifetime_h=3.0, data="AnswerableMath_test.csv"),
    "train": dict(run_args="--modes greedy --data AnswerableMath.csv", lifetime_h=2.0, data="AnswerableMath.csv"),
    # amendment 2: re-forward of stored answers, train-split greedy, S2 on 200 questions (extra.py)
    # 2026-12-07 rerun after instance 64404403 (results lost at retrieval): S2 before train, so that the step that may be
    # cut by the deadline is the train split (a probe can be trained on the questions that finished), not the S2 sample.
    # Amendment 5 (2026-12-07): the train split is dropped; S1 and greedy are re-forwarded with the unified
    # representations, then S2 runs over all 650 questions in a fixed order (first 200 = preregistered E2-B set).
    # Amendment 6 (2026-12-07): the cap is lifted; the train split (1,950 questions) is generated again, with the unified
    # representations; greedy test answers are re-forwarded at the same layers. S1 is not re-forwarded (--in-s1 none).
    "extra": dict(run_args="--script extra.py --steps refwd,train --in-s1 none", lifetime_h=2.75, bandwidth_reserve=0.12,
                  retrieve_margin_s=12 * 60, data="AnswerableMath.csv"),
    # Amendment 6 addendum item 7 (optional, post-hoc exploratory): 100 fixed test questions sampled with max_new_tokens 512
    "tok": dict(run_args="--script extra.py --steps tok --in-greedy none --in-s1 none --tok-skip 50 --chunk 10", lifetime_h=1.0, bandwidth_reserve=0.12,
                retrieve_margin_s=10 * 60, data="AnswerableMath_test.csv"),
}


def slim_inputs(greedy_dir, s1_dir):
    """Token ids of the stored answers, for extra.py's re-forward step. Returns the two files written."""
    import glob
    import json
    files = []
    for name, d in (("in_greedy.jsonl", greedy_dir), ("in_s1.jsonl", s1_dir)):
        prefix = "greedy" if name == "in_greedy.jsonl" else "s1"
        paths = sorted(glob.glob(str(V.ROOT / d / f"{prefix}_*.jsonl")))
        if not paths:
            sys.exit(f"no {prefix}_*.jsonl under {d}")
        dest = V.STATE_DIR / name
        n = 0
        with open(dest, "w", encoding="utf-8") as out:
            for p in paths:
                for line in open(p, encoding="utf-8"):
                    r = json.loads(line)
                    out.write(json.dumps(dict(qid=r["qid"], question=r["question"], prompt_tokens=r["prompt_tokens"],
                                              answers=[s["token_ids"] for s in r["samples"]]), ensure_ascii=False) + "\n")
                    n += 1
        print(f"{name}: {n} questions, {dest.stat().st_size / 1e6:.1f} MB")
        files.append(dest)
    return files
MAX_INET_COST = 0.006    # USD per GB, each direction (the 15 GB model download then costs under $0.10)
EXTRA_FILES = []         # extra mode: slim input files, filled in main()
BOOT_TIMEOUT_S = 15 * 60
SSH_TIMEOUT_S = 6 * 60


def find_offer(max_dph):
    common = (f"num_gpus=1 rentable=true verified=true reliability>0.98 disk_space>={DISK_GB} gpu_ram>=23 "
              f"cuda_max_good>=13.0 inet_down>=500 inet_down_cost<={MAX_INET_COST} inet_up_cost<={MAX_INET_COST}")
    offers = []
    for n in GPU_NAMES:
        offers += V.vast_json("search", "offers", f"gpu_name={n} dph_total<={max_dph:.3f} {common}",
                              "-o", "dph_total", "--storage", str(DISK_GB))
    # Instance 64370329 (CN host) was still pulling the image after 15 minutes, so hosts in China are skipped.
    offers = [o for o in offers if o.get("dph_total", 99) <= max_dph and not str(o.get("geolocation") or "").endswith("CN")]
    # faster cards first when the price is close: order by price per unit of Vast's dlperf score
    return sorted(offers, key=lambda o: o["dph_total"] / max(o.get("dlperf") or 1.0, 1.0))


def describe(o):
    return (f"offer {o['id']}: {o['gpu_name']} {o['gpu_ram'] / 1024:.0f}GB, ${o['dph_total']:.3f}/h, dlperf {o.get('dlperf', 0):.0f}, "
            f"{o.get('geolocation')}, down {o.get('inet_down', 0):.0f} Mbps, reliability {o.get('reliability2', 0):.3f}")


def ensure_key():
    V.STATE_DIR.mkdir(exist_ok=True)
    if not V.KEY_FILE.exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", V.LABEL, "-f", str(V.KEY_FILE)],
                       check=True, stdin=subprocess.DEVNULL, creationflags=V.NO_WINDOW)
    pub = V.KEY_FILE.with_suffix(".pub").read_text().strip()
    # Instance 64369125 refused the key after `attach ssh` alone (Permission denied for 6 minutes), so the
    # public key is also registered on the account: Vast then installs it when an instance is created.
    rc, out, err = V.vast("show", "ssh-keys", "--raw")
    if pub.split()[1] not in out:
        rc, out, err = V.vast("create", "ssh-key", pub)
        V.log(f"registered the public key on the account: rc={rc} {(out or err).strip()[:120]}")
    return pub


def try_login(state, iid, pubkey, counter=[0]):
    rc, out, err = V.ssh(state, "true")
    if rc == 0:
        return True
    counter[0] += 1
    V.log(f"ssh not ready: {err.strip().splitlines()[-1][:120] if err.strip() else rc}")
    if counter[0] % 6 == 0:
        rc, out, err = V.vast("attach", "ssh", str(iid), pubkey)
        V.log(f"re-attached the ssh key: rc={rc} {(out or err).strip()[:120]}")
    return False


def start_watchdog():
    logf = open(V.STATE_DIR / "watchdog.log", "a", encoding="utf-8")
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    p = subprocess.Popen([sys.executable, str(V.ROOT / "watchdog.py")], stdout=logf, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True, cwd=str(V.ROOT),
                         start_new_session=(sys.platform != "win32"))
    return p.pid


def wait_for(what, fn, timeout, every=15):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            v = fn()
            if v:
                return v
        except Exception as e:
            V.log(f"waiting for {what}: {e!r}")
        time.sleep(every)
    raise TimeoutError(f"{what} not ready after {timeout}s")


def go(offer, mode, extra_args):
    cfg = MODES[mode]
    state = V.read_json(V.STATE_FILE)
    if state and V.instance(state["instance_id"]) is not None:
        sys.exit(f"instance {state['instance_id']} from an earlier launch still exists; refusing to launch another")
    before = {i["id"] for i in V.instances()}
    if before:
        sys.exit(f"instances already exist on the account ({sorted(before)}); refusing to launch")
    credit0 = V.credit()
    campaign = V.read_json(V.CAMPAIGN_FILE)
    if not campaign:
        campaign = dict(credit_start=credit0)
        V.write_json(V.CAMPAIGN_FILE, campaign)
    budget_left = V.BUDGET_USD - max(0.0, campaign["credit_start"] - credit0)
    if credit0 < budget_left + 1:
        sys.exit(f"credit ${credit0:.2f} is below what is left of the cap plus margin")
    if budget_left - V.BANDWIDTH_RESERVE < offer["dph_total"] * 0.5:
        sys.exit(f"only ${budget_left:.2f} of the ${V.BUDGET_USD:.2f} cap is left: not enough for a run")
    V.log(f"budget left under the cap: ${budget_left:.2f}")
    budget_left = min(budget_left, cfg.get("budget_usd", budget_left))
    pubkey = ensure_key()

    rc, out, err = V.vast("create", "instance", str(offer["id"]), "--image", IMAGE, "--disk", str(DISK_GB),
                          "--ssh", "--direct", "--label", V.LABEL, "--cancel-unavail", "--raw")
    created_at = time.time()
    new = {i["id"] for i in V.instances()} - before
    if len(new) != 1:
        for iid in new:  # ambiguous: do not leave anything running
            V.destroy(iid)
        sys.exit(f"create did not yield exactly one new instance (rc={rc}): {(out or err).strip()[:300]}")
    iid = new.pop()
    state = dict(instance_id=iid, offer_id=offer["id"], gpu_name=offer["gpu_name"], dph_total=offer["dph_total"],
                 created_at=created_at, credit_before=credit0, budget_usd=budget_left, lifetime_h=cfg["lifetime_h"],
                 **{k: cfg[k] for k in ("bandwidth_reserve", "retrieve_margin_s") if k in cfg},
                 mode=mode, run_args=f"{cfg['run_args']} {extra_args}".strip(),
                 run_id=time.strftime("%Y%m%d_%H%M%S", time.localtime(created_at)) + "_" + mode, image=IMAGE)
    V.write_json(V.STATE_FILE, state)
    V.STATUS_FILE.unlink(missing_ok=True)
    wd_pid = start_watchdog()   # the spending cap is enforced from here on
    soft, hard = V.deadlines(state)
    V.log(f"instance {iid} created at ${offer['dph_total']:.3f}/h; watchdog pid {wd_pid}; "
          f"hard deadline {time.strftime('%H:%M:%S', time.localtime(hard))}")

    try:
        rc, out, err = V.vast("attach", "ssh", str(iid), pubkey)
        V.log(f"attach ssh key: rc={rc} {(out or err).strip()[:120]}")
        wait_for("instance running", lambda: (V.instance(iid) or {}).get("actual_status") == "running", BOOT_TIMEOUT_S)
        host, port = wait_for("ssh url", lambda: V.parse_ssh_url(V.vast("ssh-url", str(iid))[1]), 120)
        state.update(ssh_host=host, ssh_port=port)
        V.write_json(V.STATE_FILE, state)
        wait_for("ssh login", lambda: try_login(state, iid, pubkey), SSH_TIMEOUT_S, every=10)
        files = [V.ROOT / "run.py", V.ROOT / "remote.sh", DATA / cfg["data"],
                 V.ROOT / "LLMsKnow" / "src" / "extract_exact_answer.py"]
        if mode in ("extra", "tok"):
            files += [V.ROOT / "extra.py", V.ROOT / "numparse.py", DATA / "AnswerableMath_test.csv", *EXTRA_FILES]
        rc, err = V.scp(state, [str(f) for f in files], f"{V.REMOTE_DIR}/", timeout=300, upload=True)
        if rc != 0:
            raise RuntimeError(f"upload failed: {err.strip()[:300]}")
        try:   # the start command may not return (TP-AUDIT instance 63471122); the job is checked separately
            V.ssh(state, f"cd {V.REMOTE_DIR} && (setsid nohup bash remote.sh {state['run_args']} > job.log 2>&1 < /dev/null &) "
                         f"> /dev/null 2>&1 < /dev/null", timeout=30)
        except subprocess.TimeoutExpired:
            V.log("start command did not return within 30 s; checking the job directly")
        wait_for("job log", lambda: "started" in V.ssh(
            state, f"test -s {V.REMOTE_DIR}/job.log && echo started", timeout=30)[1], 120, every=10)
    except BaseException as e:
        V.log(f"launch failed after the instance was created: {e!r}")
        if "ssh_host" in state:   # salvage remote logs first, then destroy
            dest = V.RESULTS_DIR / state["run_id"] / "launch_failure"
            dest.mkdir(parents=True, exist_ok=True)
            try:
                rc, out, err = V.ssh(state, f"cd {V.REMOTE_DIR}; ls -la . out 2>&1; echo ---; "
                                            f"ps -eo pid,etime,args | grep -v ' ps ' | head -40", timeout=45)
                (dest / "remote_state.txt").write_text(out + err, encoding="utf-8")
                V.scp(state, [f"{V.REMOTE_DIR}/job.log"], dest, timeout=60)
                V.log(f"remote logs saved to {dest}")
            except Exception as e2:
                V.log(f"could not salvage remote logs: {e2!r}")
        V.log("destroying the instance now")
        gone = V.destroy(iid)
        V.log("instance destroyed" if gone else "DESTROY NOT CONFIRMED: check the Vast console now")
        raise
    V.log(f"job started on instance {iid}. Results will land in results/{state['run_id']}/out/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=sorted(MODES))
    ap.add_argument("--go", action="store_true", help="actually rent the instance (costs money)")
    ap.add_argument("--max-dph", type=float, default=MAX_DPH)
    ap.add_argument("--layers", default="", help="s1: comma-separated layers whose features are saved (first = main)")
    ap.add_argument("--layer-o", type=int, default=-1, help="s1: layer for the original-extraction-path features")
    ap.add_argument("--greedy-dir", default="", help="extra: results/<run>/out of the greedy test run")
    ap.add_argument("--s1-dir", default="", help="extra: results/<run>/out of the S1 run")
    ap.add_argument("--offer", type=int, default=0, help="rent this offer id instead of the best ranked one")
    args = ap.parse_args()
    if args.mode == "s1" and not args.layers:
        sys.exit("s1 needs --layers")
    extra = f"--layers {args.layers}" if args.layers else ""
    if args.layer_o >= 0:
        extra += f" --layer-o {args.layer_o}"
    if args.mode == "extra":
        if not (args.greedy_dir and args.s1_dir and args.layers and args.layer_o >= 0):
            sys.exit("extra needs --greedy-dir, --s1-dir, --layers and --layer-o")
        EXTRA_FILES.extend(slim_inputs(args.greedy_dir, args.s1_dir))
        extra += f" --det-layer {args.layers.split(',')[0]}"
    if args.mode == "tok":
        if not (args.layers and args.layer_o >= 0):
            sys.exit("tok needs --layers and --layer-o")
        extra += f" --det-layer {args.layers.split(',')[0]}"

    offers = find_offer(args.max_dph)
    print(f"mode {args.mode}, image {IMAGE}, run.py {MODES[args.mode]['run_args']} {extra}")
    print(f"budget cap ${V.BUDGET_USD:.2f} (cumulative), credit ${V.credit():.2f}, instances currently up: {len(V.instances())}")
    if not offers:
        sys.exit("no offer fits the price and bandwidth limits right now")
    for o in offers[:8]:
        print("  " + describe(o))
    best = next((o for o in offers if o["id"] == args.offer), None) if args.offer else offers[0]
    if best is None:
        sys.exit("that offer id is not in the current list")
    print(f"would rent offer {best['id']}; lifetime cap {MODES[args.mode]['lifetime_h']} h")
    if not args.go:
        print("dry run: nothing was rented. Use --go to launch.")
        return
    go(best, args.mode, extra)


if __name__ == "__main__":
    main()
