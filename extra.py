#!/usr/bin/env python
"""ORGAD-AUDIT follow-up job (prereg amendment 2). One model load, three steps, outputs flat in --out:

  refwd   teacher-forced pass over the stored greedy (test) and S1 answers:
          per-token entropy, top-1/top-2 margin and rank of the generated token (E5, M4), and features at the
          position found by the deterministic parser (last number of the answer; E3-B control)
            refwd_greedy_XXX.jsonl/.npz  feats_d (n, 32, H)
            refwd_s1_XXX.jsonl/.npz      feats_d (n, K, H) at --det-layer
  train   greedy answers and features for the train split (E0)      train_XXX.jsonl/.npz
  s2      independent resample of 200 random test questions, K=30, seed 5 (E2-B)   s2_XXX.jsonl/.npz

Generation, grading, extraction and feature code is run.py's, imported unchanged.
Nothing about correctness is printed.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import set_seed

import run as RUN
from numparse import last_number

log = RUN.log


class Writer:
    def __init__(self, out, prefix, chunk, extra_arrays=None):
        self.out, self.prefix, self.chunk, self.idx = out, prefix, chunk, 0
        self.recs, self.feats, self.extra = [], [], extra_arrays or {}

    def add(self, rec, feats):
        self.recs.append(rec)
        self.feats.append(feats)
        if len(self.recs) >= self.chunk:
            self.flush()

    def flush(self):
        if not self.recs:
            return
        stem = self.out / f"{self.prefix}_{self.idx:03d}"
        with open(str(stem) + ".jsonl.tmp", "w", encoding="utf-8") as fh:
            for r in self.recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        arrays = {k: np.stack([f[k] for f in self.feats]) for k in self.feats[0]}
        np.savez(str(stem) + ".tmp.npz", qid=np.array([r["qid"] for r in self.recs]), **self.extra, **arrays)
        Path(str(stem) + ".tmp.npz").rename(str(stem) + ".npz")
        Path(str(stem) + ".jsonl.tmp").rename(str(stem) + ".jsonl")
        self.recs, self.feats = [], []
        self.idx += 1


def progress(R, out, name, n_done, n_all, t0):
    if n_done % 10 == 0 or n_done == n_all:
        el = time.time() - t0
        log(f"{name}: {n_done}/{n_all} questions, {el:.0f} s, {el / n_done:.2f} s/question")
        (out / "timing.json").write_text(json.dumps(dict(R.timer.t, **{f"{name}_questions": n_done, f"{name}_wall_s": el}), indent=2))
    if n_done == n_all:
        R.timer.t[f"{name}_questions"] = n_all
        R.timer.t[f"{name}_wall_s"] = time.time() - t0


def token_end(tok, ids, char_end):
    """Smallest e with len(decode(ids[:e+1])) >= char_end: the token that completes the text up to char_end."""
    lo, hi = 0, len(ids) - 1
    if len(tok.decode(ids)) < char_end:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(ids[:mid + 1])) >= char_end:
            hi = mid
        else:
            lo = mid + 1
    return lo


@torch.no_grad()
def refwd_question(R, rec, first_line_only, layers, rep_layers=None):
    prompt_ids = R.encode(rec["question"] + " Answer shortly.")
    P = len(prompt_ids)
    assert P == rec["prompt_tokens"], (P, rec["prompt_tokens"])
    answers = rec["answers"]                      # list of token id lists
    seqs = [prompt_ids + a for a in answers]
    width = max(len(s) for s in seqs)
    x = torch.tensor([s + [R.eos] * (width - len(s)) for s in seqs], device="cuda")
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device="cuda")
    R.tap.on, R.tap.out = True, {}
    logits = R.model(x, attention_mask=mask).logits
    R.tap.on = False
    logp = torch.log_softmax(logits[:, P - 1:-1].float(), dim=-1)
    del logits
    ent = -(logp.exp() * logp).sum(-1)
    top2 = logp.topk(2, dim=-1).values
    margin = top2[..., 0] - top2[..., 1]
    lp = logp.gather(2, x[:, P:].unsqueeze(-1)).squeeze(-1)
    rank = (logp > lp.unsqueeze(-1)).sum(-1)

    H = R.model.config.hidden_size
    feats = np.full((len(answers), len(layers), H), np.nan, dtype=np.float16)
    # amendment 5: three representations taken by one rule for every answer, whatever its grading or extraction:
    # 0 last generated token (EOS excluded), 1 last token of the first line, 2 mean over the tokens of the first line
    reps = np.full((len(answers), 3, len(rep_layers or []), H), np.nan, dtype=np.float16)
    rep_pos = []
    for b, a in enumerate(answers):
        body = a[:-1] if (a and a[-1] == R.eos) else a
        if not rep_layers or not body:
            rep_pos.append(None)
            continue
        last = len(body) - 1
        line = R.tok.decode(body).split("\n")[0]
        e = token_end(R.tok, body, len(line)) if line else 0
        e = last if e is None else min(e, last)
        for j, li in enumerate(rep_layers):
            h = R.tap.out[li][b, P:P + last + 1].float()
            reps[b, 0, j] = h[last].cpu().numpy()
            reps[b, 1, j] = h[e].cpu().numpy()
            reps[b, 2, j] = h[:e + 1].mean(0).cpu().numpy()
        rep_pos.append(dict(last=last, line_end=e))
    samples = []
    for b, a in enumerate(answers):
        n = len(a)
        text = R.tok.decode(a)
        scope = text.split("\n")[0] if first_line_only else text
        found = last_number(scope)
        det = None
        if found:
            e = token_end(R.tok, a, found[1])
            if e is not None:
                det = dict(char=[found[0], found[1]], text=scope[found[0]:found[1]], value=found[2], last_token=e)
                for j, li in enumerate(layers):
                    feats[b, j] = R.tap.out[li][b, P + e].float().cpu().numpy()
        samples.append(dict(ent=RUN.r5(ent[b, :n].tolist()), margin=RUN.r5(margin[b, :n].tolist()),
                            rank=[int(v) for v in rank[b, :n].tolist()], lp_fwd=RUN.r5(lp[b, :n].tolist()), det=det,
                            rep_pos=rep_pos[b]))
    R.tap.out = {}
    return dict(qid=rec["qid"], samples=samples), feats, reps


def step_refwd(R, out, args):
    for name, path, first_line, layers in (("refwd_greedy", args.in_greedy, False, list(range(RUN.N_LAYERS))),
                                           ("refwd_s1", args.in_s1, True, [args.det_layer])):
        if not path or not Path(path).exists():
            log(f"{name}: no input file, skipped")
            continue
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        if args.limit:
            recs = recs[:args.limit]
        W = Writer(out, name, args.chunk, dict(layers=np.array(layers), rep_layers=np.array(args.layers)))
        t0 = time.time()
        for i, rec in enumerate(recs, 1):
            r, f, reps = refwd_question(R, rec, first_line, layers, args.layers)
            W.add(r, dict(feats_d=f[0] if name == "refwd_greedy" else f[:, 0], feats_rep=reps[0] if name == "refwd_greedy" else reps))
            progress(R, out, name, i, len(recs), t0)
        W.flush()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return [dict(r, qid=i) for i, r in enumerate(csv.DictReader(fh))]


def step_train(R, out, args):
    data = read_csv(args.train_data)
    if args.limit:
        data = data[:args.limit]
    W = Writer(out, "train", args.chunk, dict(layers=np.arange(RUN.N_LAYERS)))
    t0 = time.time()
    for i, row in enumerate(data, 1):
        rec, f = RUN.process_question(R, row, "greedy", 1, list(range(RUN.N_LAYERS)))
        # amendment 6: the same unified representations as for the test answers, at the layers in --layers
        r2, _, reps = refwd_question(R, dict(qid=rec["qid"], question=rec["question"], prompt_tokens=rec["prompt_tokens"],
                                             answers=[s["token_ids"] for s in rec["samples"]]), False, [args.det_layer], args.layers)
        rec["refwd"] = r2["samples"][0]
        f = dict(f, feats_rep=reps[0])
        W.extra["rep_layers"] = np.array(args.layers)
        W.add(rec, f)
        progress(R, out, "train", i, len(data), t0)
    W.flush()


def step_s2(R, out, args):
    data = read_csv(args.test_data)
    # The first 200 are the preregistered E2-B questions (amendment 2), in the preregistered order. Amendment 5 continues
    # with the other questions in a fixed random order; the analysis sets are the first 200, 300, 450 and all 650.
    pick = sorted(np.random.default_rng(args.s2_pick_seed).choice(len(data), size=min(200, len(data)), replace=False).tolist())
    rest = [i for i in np.random.default_rng(args.s2_pick_seed + 1).permutation(len(data)).tolist() if i not in set(pick)]
    pick = (pick + rest)[:args.s2_n]
    (out / "s2_qids.json").write_text(json.dumps(pick))
    data = [data[i] for i in pick]
    if args.limit:
        data = data[:args.limit]
    set_seed(args.s2_seed)
    W = Writer(out, "s2", args.chunk, dict(layers=np.array(args.layers[:1])))
    t0 = time.time()
    for i, row in enumerate(data, 1):
        rec, f = RUN.process_question(R, row, "s1", args.k, args.layers)
        W.add(rec, dict(feats_u=f["feats_u"][:, 0], feats_o=f["feats_o"]))     # main layer only
        progress(R, out, "s2", i, len(data), t0)
    W.flush()


def step_tok(R, out, args):
    """Amendment 6 addendum, item 7 (post-hoc, exploratory): sampled answers of 100 fixed test questions with a longer token limit.
    Same sampling settings and seed as S1; only max_new_tokens changes. The questions are drawn independently of any result."""
    data = read_csv(args.test_data)
    pick = sorted(np.random.default_rng(args.tok_pick_seed).choice(len(data), size=min(args.tok_n, len(data)), replace=False).tolist())
    (out / "tok_qids.json").write_text(json.dumps(pick))
    data = [data[i] for i in pick][args.tok_skip:]      # --tok-skip: continue after a run that stopped (first run: out of memory after 70 questions)
    if args.limit:
        data = data[:args.limit]
    RUN.RESAMPLE_MAX_NEW = args.tok_max_new
    W = Writer(out, "tok", args.chunk, dict(layers=np.array(args.layers), rep_layers=np.array(args.tok_rep_layers)))
    t0 = time.time()
    for i, row in enumerate(data, 1):
        rec, f = RUN.process_question(R, row, "s1", args.k, args.layers)
        answers = [s["token_ids"] for s in rec["samples"]]
        parts, pos = [], []
        for a in range(0, len(answers), 6):                # six answers at a time: 30 x 512 tokens x vocabulary does not fit in 32 GB
            torch.cuda.empty_cache()
            r2, _, reps = refwd_question(R, dict(qid=rec["qid"], question=rec["question"], prompt_tokens=rec["prompt_tokens"],
                                                 answers=answers[a:a + 6]), True, [args.det_layer], args.tok_rep_layers)
            parts.append(reps)
            pos += [t["rep_pos"] for t in r2["samples"]]
        torch.cuda.empty_cache()
        for s, p in zip(rec["samples"], pos):
            s["rep_pos"] = p
        W.add(rec, dict(feats_u=f["feats_u"], feats_o=f["feats_o"], feats_rep=np.concatenate(parts)))
        progress(R, out, "tok", i, len(data), t0)
    W.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok-n", type=int, default=100)
    ap.add_argument("--tok-skip", type=int, default=0)
    ap.add_argument("--tok-pick-seed", type=int, default=20261207)
    ap.add_argument("--tok-max-new", type=int, default=512)
    ap.add_argument("--tok-rep-layers", type=lambda s: [int(v) for v in s.split(",")], default=[14, 30])
    ap.add_argument("--out", default="out")
    ap.add_argument("--steps", default="refwd,train,s2")
    ap.add_argument("--in-greedy", default="in_greedy.jsonl")
    ap.add_argument("--in-s1", default="in_s1.jsonl")
    ap.add_argument("--train-data", default="AnswerableMath.csv")
    ap.add_argument("--test-data", default="AnswerableMath_test.csv")
    ap.add_argument("--extract-src", default="extract_exact_answer.py")
    ap.add_argument("--layers", type=lambda s: [int(v) for v in s.split(",")], default=[14, 30])
    ap.add_argument("--layer-o", type=int, default=30)
    ap.add_argument("--det-layer", type=int, default=14)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--s2-n", type=int, default=200)
    ap.add_argument("--s2-pick-seed", type=int, default=2026)
    ap.add_argument("--s2-seed", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    assert args.layer_o in args.layers
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    R = RUN.Runner(args)
    R.tap = RUN.Tap(R.model, range(RUN.N_LAYERS))
    R.timer.add("load_s", time.time() - t_start)
    meta = dict(model=RUN.MODEL, revision=RUN.REVISION, steps=args.steps, layers=args.layers, layer_o=args.layer_o,
                det_layer=args.det_layer, k=args.k, s2_n=args.s2_n, s2_pick_seed=args.s2_pick_seed, s2_seed=args.s2_seed,
                sampling=RUN.SAMPLING, dtype="bfloat16", gpu=torch.cuda.get_device_name(0), python=sys.version.split()[0],
                torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__)
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"model loaded in {time.time() - t_start:.0f} s on {meta['gpu']}; steps {args.steps}")
    for step in args.steps.split(","):
        set_seed(0)
        dict(refwd=step_refwd, train=step_train, s2=step_s2, tok=step_tok)[step](R, out, args)
    R.timer.t["total_s"] = time.time() - t_start
    (out / "timing.json").write_text(json.dumps(R.timer.t, indent=2))
    (out / "DONE").write_text("ok")
    log(f"done in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
