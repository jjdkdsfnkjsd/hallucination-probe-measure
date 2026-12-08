#!/usr/bin/env python
"""Check every stored output: sha256 against the run's sha256.txt where one exists, file count, size, and that each file loads.

  python verify_outputs.py            # writes OUTPUT_MANIFEST.json and copies the result JSONs to summaries/<run>__<name>
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ["20261206_180337_greedy", "20261206_184537_s1", "20261207_005833_extra", "20261207_035918_extra", "20261207_102953_tok", "20261207_110439_tok"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def loads(p):
    try:
        if p.suffix == ".npz":
            with np.load(p) as z:
                for k in z.files:
                    a = z[k]
                    if a.size:
                        a.reshape(-1)[-1]
            return True, f"{len(z.files)} arrays"
        if p.suffix == ".npy":
            return True, str(np.load(p).shape)
        if p.suffix == ".jsonl":
            n = sum(1 for l in open(p, encoding="utf-8") if json.loads(l) is not None)
            return True, f"{n} records"
        if p.suffix == ".json":
            json.loads(p.read_text(encoding="utf-8"))
            return True, "json"
        if p.suffix in (".png", ".svg", ".txt", ".md"):
            return p.stat().st_size > 0, "non-empty"
        return True, "not checked"
    except Exception as e:
        return False, repr(e)[:200]


def main():
    man = dict(runs={}, figures={}, documents={})
    ok_all = True
    (ROOT / "summaries").mkdir(exist_ok=True)
    for run in RUNS:
        d = ROOT / "results" / run / "out"
        ref = {}
        for sums in ("SHA256SUMS.verified", "SHA256SUMS", "sha256.txt"):
            for line in ((d / sums).read_text().splitlines() if (d / sums).exists() else []):
                parts = line.split()
                if len(parts) >= 2:
                    ref[parts[-1].lstrip("*").split("/")[-1]] = parts[0]
        files = {}
        for p in sorted(d.iterdir()):
            if not p.is_file():
                continue
            h = sha(p)
            good, info = loads(p)
            match = None if p.name not in ref else ref[p.name] == h
            files[p.name] = dict(bytes=p.stat().st_size, sha256=h, matches_remote_sha256=match, loads=good, info=info)
            ok_all &= good and match is not False
            if p.name.startswith("results_") and p.suffix == ".json":
                shutil.copy2(p, ROOT / "summaries" / f"{run}__{p.name}")
        man["runs"][run] = dict(files=len(files), bytes=sum(f["bytes"] for f in files.values()),
                                with_remote_sha256=sum(f["matches_remote_sha256"] is not None for f in files.values()),
                                remote_sha256_mismatch=[k for k, f in files.items() if f["matches_remote_sha256"] is False],
                                not_loading=[k for k, f in files.items() if not f["loads"]], detail=files)
        r = man["runs"][run]
        print(f"{run}: {r['files']} files, {r['bytes'] / 1e6:.1f} MB, remote sha256 checked on {r['with_remote_sha256']}, "
              f"mismatch {len(r['remote_sha256_mismatch'])}, not loading {len(r['not_loading'])}")
    for p in sorted((ROOT / "figures").glob("*")):
        good, info = loads(p)
        man["figures"][p.name] = dict(bytes=p.stat().st_size, sha256=sha(p), loads=good)
        ok_all &= good
    for name in ("FINDINGS.md", "BLOG_EVIDENCE_MAP.md", "BPR_EXPLORATORY.md", "prereg.md", "runs.json"):
        p = ROOT / name
        if p.exists():
            man["documents"][name] = dict(bytes=p.stat().st_size, sha256=sha(p))
    for p in sorted((ROOT / "g2_audit").rglob("*")):
        if p.is_file():
            man["documents"][f"g2_audit/{p.relative_to(ROOT / 'g2_audit').as_posix()}"] = dict(bytes=p.stat().st_size, sha256=sha(p))
    for p in sorted((ROOT / "g3_validation").rglob("*")):
        if p.is_file():
            man["documents"][f"g3_validation/{p.relative_to(ROOT / 'g3_validation').as_posix()}"] = dict(bytes=p.stat().st_size, sha256=sha(p))
    for p in sorted((ROOT / "label_audit").glob("*")):
        man["documents"][f"label_audit/{p.name}"] = dict(bytes=p.stat().st_size, sha256=sha(p))
    print(f"figures: {len(man['figures'])} files; documents: {len(man['documents'])}")
    man["all_ok"] = bool(ok_all)
    (ROOT / "OUTPUT_MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("ALL OK" if ok_all else "PROBLEMS FOUND")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
