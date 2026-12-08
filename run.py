#!/usr/bin/env python
"""ORGAD-AUDIT remote job: generation, exact-answer extraction, features and token probabilities.

  python run.py --out out --modes greedy            greedy answers for AnswerableMath_test (RQ1, RQ5)
  python run.py --out out --modes s1 --layers 14    K=30 resamples at T=1 with features at the given layers (RQ3, RQ4)
  python run.py --out out --modes greedy,s1 --limit 50   throughput benchmark

Follows github.com/technion-cs-nlp/LLMsKnow at bee3ec5 (generate_model_answers.py, resampling.py,
extract_exact_answer.py, probing_utils.py, compute_correctness.py). Those modules import wandb and
baukit at import time, so the relevant logic is ported here instead of imported; the few-shot
extraction prompt is read verbatim from the original extract_exact_answer.py at run time.
Differences from the original, all recorded in prereg.md section 7:
  - the K resamples of a question are drawn in one generate() call (num_return_sequences=K);
  - the extraction model's outputs are batched and stopped at the first newline (only the first
    line is used by the original parser);
  - features are read with forward hooks on model.layers[i].mlp instead of baukit.TraceDict.
Nothing about correctness is printed: the benchmark must not reveal accuracy.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import csv

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList, set_seed

MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
REVISION = "f34bdf28eac2f42ef39caa783a0790ca99ba9bc8"
N_LAYERS = 32
GREEDY_MAX_NEW = 200     # generate_model_answers.py: load_data() sets 200 for math
RESAMPLE_MAX_NEW = 100   # resampling.py calls generate_model_answers() without max_new_tokens -> default 100
EXTRACT_MAX_NEW = 100    # probing_utils.generate() default
SAMPLING = dict(do_sample=True, temperature=1.0, top_k=50, top_p=1.0)   # probing_utils.generate() defaults


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Timer:
    def __init__(self):
        self.t = {}

    def add(self, key, seconds):
        self.t[key] = self.t.get(key, 0.0) + seconds


# ---------------------------------------------------------------- original logic, ported
def correct_math(answer, label):
    """compute_correctness.compute_correctness_math, one answer."""
    return int((str(label) in answer.lower()) or (str(int(label)) in answer.lower()))


def gold_match(answer, label):
    """extract_exact_answer.extract_exact_answer, branch correctness == 1, numeric gold answer."""
    found = str(round(label))
    idx = answer.lower().find(found)
    if idx == -1:
        found = str(label)
        idx = answer.lower().find(found)
    if idx == -1:
        return "", 0
    return answer[idx:idx + len(found)], 1


def load_extraction_template(path):
    src = Path(path).read_text(encoding="utf-8")
    a = src.index('prompt = f"""') + len('prompt = f"""')
    b = src.index('"""', a)
    tpl = src[a:b]
    assert "{question}" in tpl and "{model_answer}" in tpl
    return tpl


def parse_extraction(text):
    """extract_exact_answer.py, mistral branch."""
    return text.replace(".</s>", "").replace("</s>", "").split("\n")[0].split("(")[0].strip().strip(".")


def usable(exact, valid):
    """probing_utils.exact_answer_is_valid"""
    return valid == 1 and exact != "NO ANSWER" and isinstance(exact, str) and len(exact.strip()) > 0


def exact_span(tok, ids, lower, exact):
    """probing_utils.get_indices_of_exact_answer with prompt given: (first, last) token index in ids, or None."""
    full = tok.decode(ids[lower:])
    idx = full.lower().find(exact.lower().strip())
    if idx == -1:
        return None
    true_exact = full[idx:idx + len(exact)]
    if not true_exact or true_exact not in full:
        return None
    higher = len(ids) - 1
    while higher >= lower and true_exact in tok.decode(ids[lower:higher + 1]):
        higher -= 1
    higher += 1
    while lower <= higher and true_exact in tok.decode(ids[lower:higher + 1]):
        lower += 1
    lower -= 1
    if not (0 <= lower <= higher < len(ids)):
        return None
    return lower, higher


# ---------------------------------------------------------------- model helpers
class Tap:
    """Forward hooks on the MLP block output of the chosen layers (LAYERS_TO_TRACE['mlp'] in the original)."""

    def __init__(self, model, layers):
        self.on, self.out, self.layers = False, {}, list(layers)
        for i in self.layers:
            model.model.layers[i].mlp.register_forward_hook(self._hook(i))

    def _hook(self, i):
        def fn(module, inputs, output):
            if self.on:
                self.out[i] = output
        return fn


class StopAtNewline(StoppingCriteria):
    def __init__(self, newline_ids, eos_id, prompt_len, device):
        self.ids = torch.tensor(sorted(set(newline_ids) | {eos_id}), device=device)
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        return torch.isin(input_ids[:, self.prompt_len:], self.ids).any(dim=1)


class Runner:
    def __init__(self, args):
        self.args = args
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        log("loading model")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.bfloat16)
        self.model.to("cuda").eval()
        self.eos = self.tok.eos_token_id
        self.newline_ids = [i for i in range(len(self.tok)) if "\n" in self.tok.decode([i])]
        self.template = load_extraction_template(args.extract_src)
        self.timer = Timer()
        self.tap = None

    def encode(self, prompt):
        enc = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, return_dict=True)
        ids = enc["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids)

    @torch.no_grad()
    def generate(self, prompt_ids, n, max_new, sample):
        """n continuations of one prompt. Returns per continuation (token ids incl. EOS, logprobs, raw logits)."""
        x = torch.tensor([prompt_ids], device="cuda")
        kw = dict(SAMPLING, num_return_sequences=n) if sample else dict(do_sample=False)
        out = self.model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, output_logits=True,
                                  return_dict_in_generate=True, pad_token_id=self.eos, **kw)
        seqs = out.sequences[:, len(prompt_ids):]
        logits = torch.stack(out.logits, dim=0).float()        # (T, n, V), raw scores before top-k
        logp = torch.log_softmax(logits, dim=-1)
        res = []
        for b in range(seqs.shape[0]):
            ids = seqs[b].tolist()
            if self.eos in ids:
                ids = ids[:ids.index(self.eos) + 1]
            t = torch.arange(len(ids), device="cuda")
            j = torch.tensor(ids, device="cuda")
            res.append((ids, logp[t, b, j].tolist(), logits[t, b, j].tolist()))
        return res

    @torch.no_grad()
    def extract(self, question, answers):
        """LLM extraction (branch correctness != 1 of the original) for each answer: up to 5 sampled attempts."""
        result = [("", 0)] * len(answers)
        pending = list(range(len(answers)))
        for _ in range(5):
            if not pending:
                break
            prompts = [self.encode(self.template.replace("{question}", question).replace("{model_answer}", answers[i]))
                       for i in pending]
            width = max(len(p) for p in prompts)
            x = torch.tensor([[self.eos] * (width - len(p)) + p for p in prompts], device="cuda")
            mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device="cuda")
            stop = StoppingCriteriaList([StopAtNewline(self.newline_ids, self.eos, width, "cuda")])
            out = self.model.generate(x, attention_mask=mask, max_new_tokens=EXTRACT_MAX_NEW, pad_token_id=self.eos,
                                      stopping_criteria=stop, **SAMPLING)
            still = []
            for row, i in enumerate(pending):
                ids = out[row, width:].tolist()
                if self.eos in ids:
                    ids = ids[:ids.index(self.eos) + 1]
                exact = parse_extraction(self.tok.decode(ids))
                valid = int(exact.lower() in answers[i].lower() or exact == "NO ANSWER")
                result[i] = (exact, valid)
                if not valid:
                    still.append(i)
                self.timer.add("extract_tokens", len(ids))
            self.timer.add("extract_calls", len(pending))
            pending = still
        return result

    @torch.no_grad()
    def forward(self, seqs, prompt_len):
        """Teacher-forced pass over full sequences (prompt + answer). Returns ({layer: (B, T, H)}, lp_fwd per sequence)."""
        width = max(len(s) for s in seqs)
        x = torch.tensor([s + [self.eos] * (width - len(s)) for s in seqs], device="cuda")
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device="cuda")
        self.tap.on, self.tap.out = True, {}
        logits = self.model(x, attention_mask=mask).logits
        self.tap.on = False
        logp = torch.log_softmax(logits[:, prompt_len - 1:-1].float(), dim=-1)    # predicts positions prompt_len..
        tgt = x[:, prompt_len:]
        lp = logp.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
        lp_fwd = [lp[b, :len(s) - prompt_len].tolist() for b, s in enumerate(seqs)]
        return self.tap.out, lp_fwd

    def locate(self, full_ids, prompt_len, exact, valid):
        if not usable(exact, valid):
            return None
        return exact_span(self.tok, full_ids, prompt_len, exact)


def r5(xs):
    return [round(float(v), 5) for v in xs]


def process_question(R, row, mode, k, layers):
    """One question: generate, grade, extract, locate, forward. Returns (record, feature dict)."""
    T = R.timer
    question, label = row["question"], float(eval(row["answer"])[0])
    prompt = question + " Answer shortly."          # math_preprocess, instruct model
    prompt_ids = R.encode(prompt)
    P = len(prompt_ids)
    t0 = time.time()
    if mode == "greedy":
        gens = R.generate(prompt_ids, 1, GREEDY_MAX_NEW, sample=False)
    else:
        gens = R.generate(prompt_ids, k, RESAMPLE_MAX_NEW, sample=True)
    T.add(f"{mode}_gen_s", time.time() - t0)
    T.add(f"{mode}_gen_tokens", sum(len(g[0]) for g in gens))
    T.add(f"{mode}_answers", len(gens))

    texts = [R.tok.decode(g[0]) for g in gens]
    # extract_exact_answer.py: greedy answers of an instruct model are used whole, resampled answers only up to the first newline
    for_extraction = texts if mode == "greedy" else [t.split("\n")[0] for t in texts]
    correct = [correct_math(t, label) for t in texts]
    correct_x = [correct_math(t, label) for t in for_extraction]
    t0 = time.time()
    uni = R.extract(question, for_extraction)                       # same extractor for every answer (main analysis)
    T.add(f"{mode}_extract_s", time.time() - t0)
    orig = [gold_match(a, label) if c else u for a, c, u in zip(for_extraction, correct_x, uni)]   # original path

    t0 = time.time()
    fulls = [prompt_ids + g[0] for g in gens]
    span_u = [R.locate(f, P, *u) for f, u in zip(fulls, uni)]
    span_o = [R.locate(f, P, *o) for f, o in zip(fulls, orig)]
    T.add(f"{mode}_locate_s", time.time() - t0)

    t0 = time.time()
    hidden, lp_fwd = R.forward(fulls, P)
    n, H = len(gens), R.model.config.hidden_size
    feats = {}
    if mode == "greedy":       # all layers at end of question and at both exact-answer positions
        f = np.full((3, N_LAYERS, H), np.nan, dtype=np.float16)
        for li in range(N_LAYERS):
            h = hidden[li][0].float()
            f[0, li] = h[P - 1].cpu().numpy()
            if span_u[0]:
                f[1, li] = h[min(len(fulls[0]) - 1, span_u[0][1])].cpu().numpy()
            if span_o[0]:
                f[2, li] = h[min(len(fulls[0]) - 1, span_o[0][1])].cpu().numpy()
        feats["feats"] = f
    else:                      # chosen layers at the exact-answer last token of every resample
        fu = np.full((n, len(layers), H), np.nan, dtype=np.float16)
        fo = np.full((n, H), np.nan, dtype=np.float16)
        for j, li in enumerate(layers):
            h = hidden[li].float()
            for b in range(n):
                if span_u[b]:
                    fu[b, j] = h[b, min(len(fulls[b]) - 1, span_u[b][1])].cpu().numpy()
                if li == R.args.layer_o and span_o[b]:
                    fo[b] = h[b, min(len(fulls[b]) - 1, span_o[b][1])].cpu().numpy()
        feats["feats_u"], feats["feats_o"] = fu, fo
    T.add(f"{mode}_forward_s", time.time() - t0)

    samples = []
    for b in range(n):
        ids, lp, lg = gens[b]
        samples.append(dict(
            text=texts[b], n_tokens=len(ids), hit_max=int(R.eos not in ids), correct=correct[b],
            correct_extraction_text=correct_x[b],
            exact_u=uni[b][0], valid_u=uni[b][1], exact_o=orig[b][0], valid_o=orig[b][1],
            span_u=[span_u[b][0] - P, span_u[b][1] - P] if span_u[b] else None,     # token offsets within the answer
            span_o=[span_o[b][0] - P, span_o[b][1] - P] if span_o[b] else None,
            token_ids=ids, lp_gen=r5(lp), logit_gen=r5(lg), lp_fwd=r5(lp_fwd[b])))
    rec = dict(qid=int(row["qid"]), id=str(row["id"]), question=question, label=label, prompt_tokens=P, samples=samples)
    return rec, feats


def run_mode(R, data, mode, out, args):
    layers = list(range(N_LAYERS)) if mode == "greedy" else args.layers
    recs, feats = [], []
    t_mode = time.time()

    def flush(chunk_idx):
        if not recs:
            return
        stem = out / f"{mode}_{chunk_idx:03d}"
        with open(str(stem) + ".jsonl.tmp", "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        arrays = {k: np.stack([f[k] for f in feats]) for k in feats[0]}
        np.savez(str(stem) + ".tmp.npz", qid=np.array([r["qid"] for r in recs]), layers=np.array(layers), **arrays)
        Path(str(stem) + ".tmp.npz").rename(str(stem) + ".npz")
        Path(str(stem) + ".jsonl.tmp").rename(str(stem) + ".jsonl")
        recs.clear()
        feats.clear()

    chunk_idx = 0
    for n_done, row in enumerate(data, 1):
        rec, f = process_question(R, row, mode, args.k, layers)
        recs.append(rec)
        feats.append(f)
        if len(recs) >= args.chunk:
            flush(chunk_idx)
            chunk_idx += 1
        if n_done % 10 == 0 or n_done == len(data):
            el = time.time() - t_mode
            log(f"{mode}: {n_done}/{len(data)} questions, {el:.0f} s, {el / n_done:.2f} s/question")
            R.timer.add("_", 0)
            (out / "timing.json").write_text(json.dumps(dict(R.timer.t, **{f"{mode}_questions": n_done,
                                                                         f"{mode}_wall_s": el}), indent=2))
    flush(chunk_idx)
    R.timer.t[f"{mode}_questions"] = len(data)
    R.timer.t[f"{mode}_wall_s"] = time.time() - t_mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--modes", default="greedy")
    ap.add_argument("--data", default="AnswerableMath_test.csv")
    ap.add_argument("--extract-src", default="extract_exact_answer.py")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--layers", type=lambda s: [int(v) for v in s.split(",")], default=[15])
    ap.add_argument("--layer-o", type=int, default=-1,
                    help="s1: layer of the original-extraction-path features (must be in --layers; default: first of --layers)")
    args = ap.parse_args()
    if args.layer_o < 0:
        args.layer_o = args.layers[0]
    assert args.layer_o in args.layers
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    with open(args.data, newline="", encoding="utf-8") as fh:
        data = [dict(r, qid=i) for i, r in enumerate(csv.DictReader(fh))]
    if args.limit:
        data = data[:args.limit]
    R = Runner(args)
    R.tap = Tap(R.model, range(N_LAYERS))
    R.timer.add("load_s", time.time() - t_start)
    example = R.encode(data[0]["question"] + " Answer shortly.")
    meta = dict(model=MODEL, revision=REVISION, modes=args.modes, data=args.data, n_questions=len(data), k=args.k,
                seed=args.seed, layers=args.layers, layer_o=args.layer_o, greedy_max_new=GREEDY_MAX_NEW, resample_max_new=RESAMPLE_MAX_NEW,
                extract_max_new=EXTRACT_MAX_NEW, sampling=SAMPLING, dtype="bfloat16",
                gpu=torch.cuda.get_device_name(0), python=sys.version.split()[0], torch=torch.__version__,
                transformers=transformers.__version__, numpy=np.__version__,
                example_prompt_decoded=R.tok.decode(example), example_prompt_ids_head=example[:8],
                example_prompt_ids_tail=example[-6:], n_newline_token_ids=len(R.newline_ids),
                extraction_template=R.template)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"model loaded in {time.time() - t_start:.0f} s on {meta['gpu']}; {len(data)} questions; modes {args.modes}")

    for mode in args.modes.split(","):
        set_seed(args.seed)     # resampling.py: set_seed(args.seed) before the model is loaded and sampled
        run_mode(R, data, mode, out, args)
    R.timer.t["total_s"] = time.time() - t_start
    (out / "timing.json").write_text(json.dumps(R.timer.t, indent=2))
    (out / "DONE").write_text("ok")
    log(f"done in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
