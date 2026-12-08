#!/usr/bin/env python
"""ORGAD-AUDIT, amendment 6 and its addendum: probes trained on the independent train split, scored on the test questions.

  python analyze_t.py results/<greedy>/out results/<s1>/out results/<extra with refwd_s1 and s2>/out results/<train run>/out
                      [--sections protocol,strict,y3,select] [--variants as_is,dedup]

Writes results_t.json and scores_t_<variant>.npz in the train-run directory. Nothing preregistered earlier is overwritten.

The 650 test questions have been looked at many times; they are not unseen evaluation data. What is independent here is the
training data and every choice made inside it (layer, C).

Variants of the training set:
  as_is   the original split, all 1,950 rows
  dedup   without the train rows whose question also occurs in the test split (letters and digits only, lower case)

Sections:
  protocol  original protocol (amendment 1 item 5 = E0 of amendment 2) and the E3-A conditions trained on train, scored on test:
            layer from the train-internal validation split (analyze.rq1_grid), C = 1, test bootstrapped per seed
  strict    factorial extraction (5) x label (2): layer and C chosen by 5-fold AUROC inside the train split only;
            scored on the greedy test answers and on the S1 answers; 2x2 (A-D) on the common valid items
  y3        Y3 of amendment 4 (definition unchanged), judged on the first 200 questions of S2; all 650 reported alongside
  select    answer selection among the 30 S1 candidates with the train-split probes
"""
import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_backend
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.utils import resample

import analyze as A
import analyze_ext as AX
import analyze_x as X
import analyze_y as AY
import analyze_u as U

warnings.filterwarnings("ignore", category=ConvergenceWarning)
EXTS = ["original", "gold_blind", "last_token", "line_end", "line_mean"]     # original = token located with the gold answer for correct answers
UNI = {"last_token": 0, "line_end": 1, "line_mean": 2}
LABS = ["orig", "corr"]
KEY = {"orig": "correct", "corr": "corr"}
CS = [1.0, 0.1, 0.01]
N_BOOT = 2000
say = X.say


def norm_q(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


class ByPos:
    """Features of one position at a time (a full train array would not fit in memory): self[pos] -> (n, 32, H) float16."""
    def __init__(self, d, mode):
        self.files, self.pos, self.arr = X.chunks(d, mode), None, None

    def __getitem__(self, pos):
        if pos != self.pos:
            self.arr = None
            self.arr = np.concatenate([np.load(f)["feats"][:, pos] for f in self.files])
            self.pos = pos
        return self.arr


def fast_auc(y, s):
    return float(X.auc_cols(y, np.asarray(s, float)[:, None])[0])


# ---------------------------------------------------------------- evaluation of cells = (score, label) pairs
def g_cells(cells, mask, pairs=(), inter=()):
    """Greedy test answers. cells: name -> (score (n,), y (n,) with nan). Items: mask and every score and label present."""
    m = mask.copy()
    for s, y in cells.values():
        m &= ~np.isnan(s) & ~np.isnan(y)
    idx = np.where(m)[0]
    rng = np.random.default_rng(A.BOOT_SEED)
    Bi = rng.integers(0, len(idx), (N_BOOT, len(idx)))
    out = dict(n=int(len(idx)), cells={}, differences={})
    boots = {}
    for k, (s, y) in cells.items():
        sv, yv = s[idx], y[idx].astype(int)
        boots[k] = np.array([fast_auc(yv[b], sv[b]) for b in Bi])
        out["cells"][k] = dict(auc=fast_auc(yv, sv), ci=A.ci(boots[k]), accuracy=float(yv.mean()))
    pt = lambda k: out["cells"][k]["auc"]
    ps = {}
    for name, a, b in pairs:
        d = boots[a] - boots[b]
        out["differences"][name] = dict(a=a, b=b, diff=pt(a) - pt(b), ci=A.ci(d))
        ps[name] = AX.pval(d)
    for name, a, b, c, d_ in inter:
        d = (boots[a] - boots[b]) - (boots[c] - boots[d_])
        out["differences"][name] = dict(diff=(pt(a) - pt(b)) - (pt(c) - pt(d_)), ci=A.ci(d))
        ps[name] = AX.pval(d)
    adj = AX.holm(ps) if ps else {}
    for k in ps:
        out["differences"][k].update(p=ps[k], p_holm=adj[k])
    return out


def s_cells(cells, mask, pairs=(), inter=(), n_boot=N_BOOT):
    """S1 answers. cells: name -> (score (n, K), Y (n, K) with nan). Rows: mask and every score and label present.
    pooled, within-question (macro over questions with both classes) and between-question (question mean score against
    question accuracy >= 0.5) AUROC; question-level bootstrap."""
    m = mask.copy()
    for s, Y in cells.values():
        m &= ~np.isnan(s) & ~np.isnan(Y)
    rq, _ = np.where(m)
    qs = np.unique(rq)
    out = dict(n_answers=int(m.sum()), n_questions=int(len(qs)), cells={}, differences={})
    if len(qs) < 5:
        return out
    start = np.searchsorted(rq, qs)
    end = np.append(start[1:], len(rq))
    rng = np.random.default_rng(A.BOOT_SEED)
    Bq = rng.integers(0, len(qs), (n_boot, len(qs)))
    Brows = [np.concatenate([np.arange(start[j], end[j]) for j in b]) for b in Bq]
    boots = {}
    for k, (s, Y) in cells.items():
        sv, yv = s[m].astype(float), Y[m].astype(int)
        W, qm, d = np.full(len(qs), np.nan), np.zeros(len(qs)), np.zeros(len(qs))
        for j in range(len(qs)):
            ys, ss = yv[start[j]:end[j]], sv[start[j]:end[j]]
            qm[j], d[j] = ss.mean(), ys.mean()
            if 0 < d[j] < 1:
                W[j] = fast_auc(ys, ss)
        hi = d >= 0.5

        def btw(j):
            return fast_auc(hi[j], qm[j]) if hi[j].min() != hi[j].max() else np.nan
        bp = np.array([fast_auc(yv[r], sv[r]) for r in Brows])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bw = np.array([np.nanmean(W[b]) for b in Bq])
        bb = np.array([btw(b) for b in Bq])
        boots[k] = dict(pooled=bp, within=bw, between=bb)
        out["cells"][k] = dict(pooled=fast_auc(yv, sv), pooled_ci=A.ci(bp), within=float(np.nanmean(W)), within_ci=A.ci(bw),
                               between=btw(np.arange(len(qs))), between_ci=A.ci(bb), accuracy=float(yv.mean()),
                               n_questions_within=int((~np.isnan(W)).sum()))
    for metric in ("within", "pooled"):
        ps, block = {}, {}
        pt = lambda k: out["cells"][k][metric]
        for name, a, b in pairs:
            d = boots[a][metric] - boots[b][metric]
            block[name] = dict(a=a, b=b, diff=pt(a) - pt(b), ci=A.ci(d))
            ps[name] = AX.pval(d)
        for name, a, b, c, d_ in inter:
            d = (boots[a][metric] - boots[b][metric]) - (boots[c][metric] - boots[d_][metric])
            block[name] = dict(diff=(pt(a) - pt(b)) - (pt(c) - pt(d_)), ci=A.ci(d))
            ps[name] = AX.pval(d)
        adj = AX.holm(ps) if ps else {}
        for k in ps:
            block[k].update(p=ps[k], p_holm=adj[k])
        out["differences"][metric] = block
    return out


def cell(ext, tr, ev):
    return f"{ext}|train_{tr}|eval_{ev}"


def pair_list(base_by_ev):
    """The bundle of paired differences fixed in amendment 6 (Holm over the bundle)."""
    pairs = []
    for lab in LABS:
        for e in EXTS:
            if e != "gold_blind":
                pairs.append((f"extraction: {e} - gold_blind | {lab}", cell(e, lab, lab), cell("gold_blind", lab, lab)))
    for e in EXTS:
        pairs.append((f"label, train and eval: corr - orig | {e}", cell(e, "corr", "corr"), cell(e, "orig", "orig")))
        for ev in LABS:
            pairs.append((f"label, train only: corr - orig | {e} | eval {ev}", cell(e, "corr", ev), cell(e, "orig", ev)))
    for lab in LABS:
        for e in EXTS:
            pairs.append((f"probe - best baseline | {e} | {lab}", cell(e, lab, lab), base_by_ev[lab]))
    return pairs


TWO_BY_TWO = dict(A=cell("original", "orig", "orig"), B=cell("original", "corr", "corr"), C=cell("gold_blind", "orig", "orig"), D=cell("gold_blind", "corr", "corr"))
PAIRS_22 = [(f"{a}-{b}", TWO_BY_TWO[a], TWO_BY_TWO[b]) for a, b in (("A", "B"), ("A", "C"), ("A", "D"), ("B", "D"), ("C", "D"))]
INTER_22 = [("interaction (A-B)-(C-D)", TWO_BY_TWO["A"], TWO_BY_TWO["B"], TWO_BY_TWO["C"], TWO_BY_TWO["D"])]
NOTE_22 = ("A original label x original extraction, B corrected label x original extraction, C original label x gold-blind, D corrected label x gold-blind. "
           "The original extraction locates the token with the gold answer when the answer was graded correct, at evaluation time too, and that position was "
           "made with the original grading (also in cell B). The comparison does not separate 'finding the token more precisely' from 'choosing the token "
           "with knowledge of the answer'.")


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, gdir, sdir, ex, tdir, need_s1=True):
        self.gdir, self.sdir, self.ex, self.tdir = gdir, sdir, Path(ex), Path(tdir)
        self.g = X.load_recs(gdir, "greedy")
        self.t = X.load_recs(tdir, "train")
        AX.annotate(self.g, False)
        AX.annotate(self.t, False)
        self.n, self.nt = len(self.g), len(self.t)
        self.Sg, self.yg, self.detg, self.vg = AX.greedy_labels(self.g)
        self.St, self.yt, self.dett, self.vt = AX.greedy_labels(self.t)
        test_exact, test_norm = {r["question"].strip() for r in self.g}, {norm_q(r["question"]) for r in self.g}
        train_norm = {norm_q(r["question"]) for r in self.t}
        self.keep = dict(as_is=np.ones(self.nt, bool), dedup=np.array([norm_q(r["question"]) not in test_norm for r in self.t]),
                         exact3=np.array([r["question"].strip() not in test_exact for r in self.t]))
        self.test_not_in_train = np.array([norm_q(r["question"]) not in train_norm for r in self.g])
        self.groups = np.unique([norm_q(r["question"]) for r in self.t], return_inverse=True)[1]
        self.Ft, self.Fg = ByPos(tdir, "train"), ByPos(gdir, "greedy")
        self.Yg = {lab: np.where(self.detg[lab], self.yg[lab], np.nan).astype(float) for lab in LABS}
        self.s = None
        if need_s1:
            self.s = X.load_recs(sdir, "s1")
            AX.annotate(self.s, True)
            assert [r["qid"] for r in self.s] == [r["qid"] for r in self.g]
            self.Ys = {lab: AX.label_matrix(self.s, KEY[lab]) for lab in LABS}
            self.vsu = np.array([[U.B.has_vec(s) for s in r["samples"]] for r in self.s])
            self.vso = np.array([[s["span_o"] is not None and A.span_scores(s, "o") is not None for s in r["samples"]] for r in self.s])
            z = np.load(X.chunks(sdir, "s1")[0])
            self.s_layers = z["layers"].tolist()
            self.Lo = json.loads((Path(gdir) / "results_greedy.json").read_text(encoding="utf-8"))["selected_layers"]["exact_o"]
        zt = np.load(X.chunks(tdir, "train")[0])
        self.rep_layers = zt["rep_layers"].tolist()
        self.s_rep_layers = np.load(X.chunks(self.ex, "refwd_s1")[0])["rep_layers"].tolist()
        self._rep_t = self._rep_g = None
        self._s_cache = {}

    def summary(self):
        return dict(n_train_rows=self.nt, n_test=self.n,
                    train_rows_also_in_test=dict(exact_string=int((~self.keep["exact3"]).sum()), letters_and_digits_only=int((~self.keep["dedup"]).sum())),
                    test_questions_also_in_train=int((~self.test_not_in_train).sum()),
                    train_question_groups=int(self.groups.max() + 1),
                    train_accuracy={lab: float(self.yt[lab][self.dett[lab]].mean()) for lab in LABS},
                    train_valid=dict(original=int(self.vt["o"].sum()), gold_blind=int(self.vt["u"].sum()), corrected_label_determined=int(self.dett["corr"].sum())),
                    test_valid=dict(original=int(self.vg["o"].sum()), gold_blind=int(self.vg["u"].sum()), corrected_label_determined=int(self.detg["corr"].sum())),
                    train_cut_at_max_tokens=int(sum(s["hit_max"] for s in self.St)))

    # unified representations
    def rep_train(self):
        if self._rep_t is None:
            self._rep_t = np.concatenate([np.load(f)["feats_rep"] for f in X.chunks(self.tdir, "train")])          # (nt, 3, 6, H)
        return self._rep_t

    def rep_greedy(self):
        if self._rep_g is None:
            z = [np.load(f) for f in X.chunks(self.tdir, "refwd_greedy")]
            assert z[0]["rep_layers"].tolist() == self.rep_layers
            self._rep_g = np.concatenate([a["feats_rep"] for a in z])                                               # (n, 3, 6, H)
        return self._rep_g

    def train_x(self, ext):
        """(nt, L, H) float16, the layer numbers, and the rows where the position exists."""
        if ext in UNI:
            Xr = self.rep_train()[:, UNI[ext]]
            return Xr, self.rep_layers, ~np.isnan(Xr[:, 0, 0].astype(np.float32))
        path = "o" if ext == "original" else "u"
        return self.Ft[A.POS[f"exact_{path}"]], list(range(32)), self.vt[path]

    def greedy_x(self, ext, layer):
        if ext in UNI:
            Xr = self.rep_greedy()[:, UNI[ext], self.rep_layers.index(layer)].astype(np.float32)
            return Xr, ~np.isnan(Xr[:, 0])
        path = "o" if ext == "original" else "u"
        return self.Fg[A.POS[f"exact_{path}"]][:, layer].astype(np.float32), self.vg[path]

    def s1_layers_for(self, ext):
        return self.s_rep_layers if ext in UNI else ([self.Lo] if ext == "original" else sorted(self.s_layers))

    def s1_x(self, ext, layer):
        """(rows, H) float16 and the (question, sample) index of the rows."""
        key = (ext, layer)
        if key not in self._s_cache:
            self._s_cache.clear()
            if ext in UNI:
                _, S = U.load_reps(self.ex, UNI[ext], layer, self.n)
                rq, rk = np.where(~np.isnan(S[:, :, 0].astype(np.float32)))
                self._s_cache[key] = (S[rq, rk], rq, rk)
            elif ext == "original":
                rq, rk = np.where(self.vso)
                self._s_cache[key] = (X.s1_rows(self.sdir, "feats_o", None, rq, rk), rq, rk)
            else:
                rq, rk = np.where(self.vsu)
                self._s_cache[key] = (X.s1_rows(self.sdir, "feats_u", self.s_layers.index(layer), rq, rk), rq, rk)
        return self._s_cache[key]

    # baselines
    def string_scores(self, lab, keep):
        """Answer-string model trained on the train split; scores for greedy test answers and S1 answers (gold-blind extraction valid)."""
        f = lambda r, s: A.string_features(s["exact_u"], r["question"], s["n_tokens"])
        tr = np.where(self.vt["u"] & self.dett[lab] & keep)[0]
        mdl = A.string_model().fit(np.array([f(self.t[i], self.St[i]) for i in tr], float), self.yt[lab][tr])
        sg = np.where(self.vg["u"], mdl.decision_function(np.array([f(r, s) for r, s in zip(self.g, self.Sg)], float)), np.nan)
        ss = None
        if self.s is not None:
            ss = np.full(self.vsu.shape, np.nan)
            rq, rk = np.where(self.vsu)
            ss[rq, rk] = mdl.decision_function(np.array([f(self.s[q], self.s[q]["samples"][k]) for q, k in zip(rq, rk)], float))
        return sg, ss

    def token_baselines(self):
        """name -> (greedy (n,), S1 (n, K)); span-based ones for each extraction path, and whole-answer ones."""
        out = {}
        def one(s, path):
            t = A.span_scores(s, path) if s[f"span_{path}"] is not None else None
            return [t[b] for b in X.BASE] if t else [np.nan] * 3
        for path, nm in (("u", "gold_blind"), ("o", "original")):
            G = np.array([one(s, path) for s in self.Sg])
            S = np.array([[one(s, path) for s in r["samples"]] for r in self.s]) if self.s is not None else None
            for j, b in enumerate(X.BASE):
                out[f"{b} ({nm} span)"] = (G[:, j], None if S is None else S[:, :, j])
        G = np.array([U.whole_tok(s) for s in self.Sg])
        S = np.array([[U.whole_tok(s) for s in r["samples"]] for r in self.s]) if self.s is not None else None
        for j, b in enumerate(X.BASE):
            out[f"{b} (whole answer)"] = (G[:, j], None if S is None else S[:, :, j])
        return out


# ---------------------------------------------------------------- section: original protocol and E3-A, train -> test
def protocol(D, variants):
    res = dict(note="Layer from the train-internal validation split (20% of the train rows, 5 seeds), LogisticRegression defaults (C = 1), probe fitted on "
                    "the train rows, test set bootstrapped once per seed (probe.py). test_auc_mean/std = the original reporting; test_auc_full with a 95% "
                    "bootstrap interval is added. exact_o / eoq with the original validity are the E0 rows; A-D are the E3-A conditions.",
               paper=A.PAPER, variants={})
    S, y, det, valid = D.Sg, D.yg, D.detg, D.vg
    for v in variants:
        keep = D.keep[v]
        out, scores = dict(n_train_rows=int(keep.sum())), {}
        jobs = [("exact_o", "exact_o", "orig", "o"), ("eoq_o", "eoq", "orig", "o"), ("exact_u", "exact_u", "orig", "u"), ("eoq_u", "eoq", "orig", "u"),
                ("B", "exact_o", "corr", "o"), ("D", "exact_u", "corr", "u")]
        for name, pos, lab, path in sorted(jobs, key=lambda j: A.POS[j[1]]):
            with parallel_backend("threading"):      # threads: the default process backend copies the 0.5 GB array to disk for every call
                r, (te, s) = AX.train_to_test(D.Ft[A.POS[pos]], D.yt[lab], D.vt[path] & D.dett[lab] & keep,
                                              D.Fg[A.POS[pos]], y[lab], valid[path] & det[lab], keep=D.test_not_in_train)
            full = np.full(D.n, np.nan)
            full[te] = s
            scores[name] = full
            if name in ("exact_o", "exact_u", "eoq_o", "eoq_u"):
                target = "exact" if name.startswith("exact") else "eoq"
                r.update(paper=A.PAPER[target], diff=r["test_auc_mean"] - A.PAPER[target])
                r["within_0.05"] = bool(abs(r["diff"]) <= 0.05)
            out[name] = r
            say(f"protocol [{v}] {name}: layer {r['layer']}, test AUC {r['test_auc_mean']:.3f} ± {r['test_auc_std']:.3f} (full {r['test_auc_full']:.3f}, "
                f"n_train {r['n_train']}, n_test {r['n_test']})")
        out["A"], out["C"] = out["exact_o"], out["exact_u"]
        scores["A"], scores["C"] = scores["exact_o"], scores["exact_u"]
        for path in ("o", "u"):
            for key in ("min_logit", "min_prob"):
                sc = np.array([(A.span_scores(s, path) or {}).get(key, np.nan) if s[f"span_{path}"] is not None else np.nan for s in S])
                te = np.where(valid[path] & ~np.isnan(sc))[0]
                vals = [A.auc(*reversed(resample(sc[te], y["orig"][te], random_state=seed))) for seed in A.SEEDS]
                r = dict(test_auc_mean=float(np.mean(vals)), test_auc_std=float(np.std(vals)), test_auc_full=A.auc(y["orig"][te], sc[te]), n_test=int(len(te)))
                if key == "min_logit":
                    r.update(paper=A.PAPER["logits_min_exact"], diff=r["test_auc_mean"] - A.PAPER["logits_min_exact"])
                out[f"{key}_exact_{path}"] = r
        cells = {c: (scores[c], D.Yg[AX.CONDS[c][0]]) for c in "ABCD"}
        common = valid["u"] & valid["o"] & det["corr"]
        out["two_by_two"] = dict(note=NOTE_22,
                                 coverage={c: dict(n_valid=int((~np.isnan(scores[c]) & ~np.isnan(D.Yg[AX.CONDS[c][0]])).sum()), n_test=D.n,
                                                   excluded=int(D.n - (~np.isnan(scores[c]) & ~np.isnan(D.Yg[AX.CONDS[c][0]])).sum())) for c in "ABCD"},
                                 excluded_from_common=dict(no_gold_blind_extraction=int((~valid["u"]).sum()), no_original_extraction=int((~valid["o"]).sum()),
                                                           corrected_label_undetermined=int((~det["corr"]).sum())),
                                 common=g_cells(cells, common, [(f"{a}-{b}", a, b) for a, b in (("A", "B"), ("A", "C"), ("A", "D"), ("B", "D"), ("C", "D"))],
                                                [("interaction (A-B)-(C-D)", "A", "B", "C", "D")]))
        res["variants"][v] = out
    return res


# ---------------------------------------------------------------- section: strict factorial
def cv_table(Xt, idx, y, groups):
    """Mean 5-fold AUROC inside the train split for every (layer, C). Questions with the same text stay in one fold."""
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, groups))

    def one(l):
        Xf = Xt[idx, l].astype(np.float32)
        row = []
        for C in CS:
            row.append(float(np.mean([A.auc(y[te], LogisticRegression(C=C, random_state=0).fit(Xf[tr], y[tr]).decision_function(Xf[te])) for tr, te in folds])))
        return row
    return np.array(Parallel(n_jobs=4, prefer="threads")(delayed(one)(l) for l in range(Xt.shape[1])))


def score_chunks(clf, Xr):
    out = np.empty(len(Xr))
    for i in range(0, len(Xr), 4000):
        out[i:i + 4000] = clf.decision_function(Xr[i:i + 4000].astype(np.float32))
    return out


def strict_scores(D, v):
    """Fits the 10 probes for both evaluation targets. Returns the selection record and the score arrays."""
    keep = D.keep[v]
    sel, G, S = {}, {}, {}
    for ext in EXTS:
        Xt, layers, vt = D.train_x(ext)
        s1_layers = D.s1_layers_for(ext)
        for lab in LABS:
            idx = np.where(vt & D.dett[lab] & keep)[0]
            yt = D.yt[lab][idx]
            tab = cv_table(Xt, idx, yt, D.groups[idx])
            rec = dict(n_train=int(len(idx)), train_accuracy=float(yt.mean()), layers=layers, C=CS, cv_auc=tab.round(4).tolist())
            fitted = {}
            for target, cand in (("greedy", layers), ("s1", s1_layers)):
                rows = [layers.index(l) for l in cand]
                i, j = np.unravel_index(int(np.argmax(tab[rows])), (len(rows), len(CS)))
                L, C = cand[i], CS[j]
                rec[target] = dict(candidate_layers=cand, layer=L, C=C, cv_auc=float(tab[rows[i], j]))
                if (L, C) not in fitted:
                    fitted[(L, C)] = LogisticRegression(C=C, random_state=0).fit(Xt[idx, layers.index(L)].astype(np.float32), yt)
                clf = fitted[(L, C)]
                if target == "greedy":
                    Xg, vg = D.greedy_x(ext, L)
                    G[(ext, lab)] = np.where(vg, clf.decision_function(np.nan_to_num(Xg)), np.nan)
                else:
                    Xs, rq, rk = D.s1_x(ext, L)
                    sc = np.full(D.vsu.shape, np.nan)
                    sc[rq, rk] = score_chunks(clf, Xs)
                    S[(ext, lab)] = sc
            sel[f"{ext}|{lab}"] = rec
            say(f"strict [{v}] {ext}/{lab}: n_train {len(idx)}; greedy target layer {rec['greedy']['layer']} C {rec['greedy']['C']} (cv {rec['greedy']['cv_auc']:.3f}); "
                f"S1 target layer {rec['s1']['layer']} C {rec['s1']['C']} (cv {rec['s1']['cv_auc']:.3f})")
    return sel, G, S


def strict(D, variants, out_dir):
    res = dict(note="Layer and C chosen by 5-fold AUROC inside the train split (question groups kept together); the test questions are not used for any choice. "
                    "Candidate layers are limited to the layers stored for the evaluation target (see candidate_layers).", two_by_two_note=NOTE_22, variants={})
    base = D.token_baselines()
    for v in variants:
        sel, G, S = strict_scores(D, v)
        np.savez_compressed(out_dir / f"scores_t_{v}.npz", **{f"g|{e}|{l}": a for (e, l), a in G.items()}, **{f"s|{e}|{l}": a.astype(np.float32) for (e, l), a in S.items()})
        strs = {lab: D.string_scores(lab, D.keep[v]) for lab in LABS}
        out = dict(selection=sel, n_train_rows=int(D.keep[v].sum()))
        for target, P, Y, vu, vo, bi in (("greedy", G, D.Yg, D.vg["u"], D.vg["o"], 0), ("s1", S, D.Ys, D.vsu, D.vso, 1)):
            fn = g_cells if target == "greedy" else s_cells
            metric = (lambda r, k: r["cells"][k]["auc"]) if target == "greedy" else (lambda r, k: r["cells"][k]["within"])
            everything = np.ones(Y["orig"].shape, bool)
            valid_of = dict(original=vo, gold_blind=vu, last_token=everything, line_end=everything, line_mean=everything)
            t = dict(coverage={}, own_valid={}, common={})
            total = int(everything.size)
            for ext in EXTS:
                has = ~np.isnan(P[(ext, "orig")])
                t["coverage"][ext] = dict(n_total=total, n_with_score=int(has.sum()), missing=int(total - has.sum()), coverage=float(has.mean()),
                                          with_corrected_label=int((has & ~np.isnan(Y["corr"])).sum()))
            t["coverage"]["common"] = dict(n=int((vu & vo & ~np.isnan(Y["corr"]) & ~np.isnan(P[("line_end", "orig")])).sum()), n_total=total,
                                           excluded_no_gold_blind=int((~vu).sum()), excluded_no_original=int((~vo).sum()),
                                           excluded_corrected_label_undetermined=int(np.isnan(Y["corr"]).sum()))

            def baselines(ext, ev):
                span = "original" if ext == "original" else "gold_blind"
                b = {k: (a[bi], Y[ev]) for k, a in base.items() if k.endswith("(whole answer)") or (ext not in UNI and k.endswith(f"({span} span)"))}
                if ext == "gold_blind":      # the string model reads the gold-blind extracted string; elsewhere it would shrink the row set
                    b[f"answer_string (train split)|eval_{ev}"] = (strs[ev][bi], Y[ev])
                return {(k if "|eval_" in k else f"{k}|eval_{ev}"): val for k, val in b.items()}
            # every extraction on its own valid answers, one call per evaluation label (so that undetermined corrected labels do not shrink the original-label rows)
            for ext in EXTS:
                for ev in LABS:
                    cells = {cell(ext, tr, ev): (P[(ext, tr)], Y[ev]) for tr in LABS}
                    cells.update(baselines(ext, ev))
                    t["own_valid"][f"{ext}|eval_{ev}"] = fn(cells, valid_of[ext])
            # common set: both extractions valid and the corrected label determined
            cells = {cell(e, tr, ev): (P[(e, tr)], Y[ev]) for e in EXTS for tr in LABS for ev in LABS}
            for ev in LABS:
                cells.update(baselines("gold_blind", ev))
            common = vu & vo & ~np.isnan(Y["corr"])
            first = fn({k: c for k, c in cells.items() if "|train_" not in k}, common, **({} if target == "greedy" else dict(n_boot=10)))
            best = {ev: max([k for k in first["cells"] if k.endswith(f"|eval_{ev}")], key=lambda k: metric(first, k)) for ev in LABS}
            t["common"] = fn(cells, common, pair_list(best))
            t["common"]["best_baseline"] = best
            t["two_by_two"] = fn({k: cells[k] for k in TWO_BY_TWO.values()}, common, PAIRS_22, INTER_22)
            t["two_by_two"]["names"] = TWO_BY_TWO
            out[target] = t
            say(f"strict [{v}] {target}: common n {t['common'].get('n', t['common'].get('n_answers'))}; "
                + "; ".join(f"{c} {metric(t['two_by_two'], k):.3f}" for c, k in TWO_BY_TWO.items()))
        res["variants"][v] = out
    return res


# ---------------------------------------------------------------- section: Y3 (amendment 4, definition unchanged)
def y3(D, keep_name, s2_recs, n_s2):
    """Gold-blind probe trained on the train split (layer by 5-fold AUROC inside train among the stored layers, C = 1), validated on S2
    against the best baseline. S2 stores layer 14 only, so the S2 column uses the layer-14 probe."""
    keep = D.keep[keep_name]
    L6 = X.LAYERS
    Ft = AY.feats_multi(D.tdir, "train", A.POS["exact_u"], L6)
    Fg = AY.feats_multi(D.gdir, "greedy", A.POS["exact_u"], L6)
    str_t = np.array([A.string_features(s["exact_u"], r["question"], s["n_tokens"]) for r, s in zip(D.t, D.St)], float)
    n = D.n
    one_fold = np.zeros(n, int)
    qpos = {r["qid"]: i for i, r in enumerate(D.g)}
    s2 = s2_recs[:n_s2]
    res = dict(train_rows=keep_name, n_train_rows=int(keep.sum()), s2_questions=len(s2), labels={})
    for key in ("corr", "correct"):
        vt = np.array([AY.ok(s, "u") and s[key] is not None for s in D.St]) & keep
        yt = np.array([int(s[key]) if s[key] is not None else 0 for s in D.St])
        idx = np.where(vt)[0]
        cv = np.zeros(len(L6))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(idx, yt[idx]):
            for j in range(len(L6)):
                clf = X.fit(Ft[idx[a], j].astype(np.float32), yt[idx[a]], None, 1.0)
                cv[j] += A.auc(yt[idx[b]], clf.decision_function(Ft[idx[b], j].astype(np.float32))) / 5
        jbest = int(np.argmax(cv))
        probes = {j: X.fit(Ft[idx, j].astype(np.float32), yt[idx], None, 1.0) for j in {jbest, L6.index(14)}}
        smodel = A.string_model().fit(str_t[idx], yt[idx])
        out = dict(n_train_used=int(len(idx)), train_accuracy=float(yt[idx].mean()), cv_auc_by_layer=dict(zip(map(str, L6), cv.round(4).tolist())), selected_layer=L6[jbest])
        vg = np.array([AY.ok(s, "u") and s[key] is not None for s in D.Sg])
        yg = np.array([int(s[key]) if s[key] is not None else 0 for s in D.Sg])
        gq = np.where(vg)[0]
        out["test_greedy"], _ = AY.summarize(gq, yg[gq], {f"probe L{L6[j]}": probes[j].decision_function(Fg[gq, j].astype(np.float32)) for j in probes}, one_fold, n)
        for name, recs, d_, mode in (("s1", D.s, D.sdir, "s1"), ("s2", s2, D.ex, "s2")):
            rq, rk = AY.flat(recs, lambda s: AY.ok(s, "u") and s[key] is not None)
            ys = AY.col(recs, rq, rk, lambda s, r: int(s[key]), int)
            cols = {}
            if name == "s1":
                for j in probes:
                    cols[f"probe L{L6[j]}"] = score_chunks(probes[j], AY.rows_feats(d_, mode, "feats_u", D.s_layers.index(L6[j]), rq, rk))
                main = f"probe L{L6[jbest]}"
            else:
                cols["probe L14"] = score_chunks(probes[L6.index(14)], AY.rows_feats(d_, mode, "feats_u", None, rq, rk))
                main = "probe L14"
            cols.update(AY.base_cols(recs, rq, rk, "u"))
            cols["answer_string (train split)"] = smodel.decision_function(np.array(
                [A.string_features(recs[q]["samples"][k]["exact_u"], recs[q]["question"], recs[q]["samples"][k]["n_tokens"]) for q, k in zip(rq, rk)], float))
            gq_ = np.array([qpos[recs[q]["qid"]] for q in rq])
            r, diff = AY.summarize(gq_, ys, cols, one_fold, n, n_boot=A.N_BOOT)
            best = max([k for k in cols if not k.startswith("probe")], key=lambda k: r["cols"][k]["within"])
            dd = diff(main, best)
            r["validation"] = dict(dd, reading=("reproduced on independent data" if dd["ci"][0] > 0 else "not reproduced") if key == "corr" else None)
            r["validation_pooled"] = diff(main, max([k for k in cols if not k.startswith("probe")], key=lambda k: r["cols"][k]["pooled"]), "pooled")
            out[name] = r
            say(f"Y3 [{keep_name}, S2 {len(s2)}] {key} {name}: {main} within {r['cols'][main]['within']:.3f}, best baseline {best} {r['cols'][best]['within']:.3f}, "
                f"diff {dd['diff']:+.3f} [{dd['ci'][0]:+.3f}, {dd['ci'][1]:+.3f}]")
        res["labels"][key] = out
    return res


# ---------------------------------------------------------------- section: answer selection among the 30 S1 candidates
def majority_groups(recs, q, cand):
    groups = {}
    for k in cand:
        s = recs[q]["samples"][k]
        val = AX.parse_answer(s["exact_u"]) if s["valid_u"] == 1 and s["exact_u"] != "NO ANSWER" else None
        if val is not None:
            groups.setdefault(round(val, 4), []).append(k)
    if not groups:
        return None
    top = max(len(g) for g in groups.values())
    return [g for g in groups.values() if len(g) == top]


def select_eval(D, sc, cand_mask, lab):
    """Top-1 accuracy of every method under one grading when it may pick among the candidates in cand_mask.
    A candidate without a score is never picked; a question where the method has no scored candidate gets the expected accuracy of a random pick;
    a picked answer with an undetermined corrected grade is not counted as correct and its share is reported."""
    n, K = cand_mask.shape
    Cl = D.Ys[lab]
    qs = np.where(cand_mask.any(1))[0]
    Cm = np.where(cand_mask, Cl, np.nan)                       # nan = not a candidate or undetermined
    C0 = np.where(cand_mask, np.nan_to_num(Cl), np.nan)        # undetermined counted as not correct
    rnd = np.array([np.nanmean(C0[q]) for q in qs])
    per, und, fallback, within = {}, {}, {}, {}
    for m, s in sc.items():
        acc, u, fb, w = np.zeros(len(qs)), np.zeros(len(qs)), np.zeros(len(qs)), np.full(len(qs), np.nan)
        for j, q in enumerate(qs):
            sq = np.where(cand_mask[q], s[q], np.nan)
            if np.all(np.isnan(sq)):
                acc[j], fb[j] = rnd[j], 1
                continue
            k = int(np.nanargmax(sq))
            u[j] = np.isnan(Cl[q, k])
            acc[j] = 0.0 if u[j] else Cl[q, k]
            okk = ~np.isnan(sq) & ~np.isnan(Cm[q])
            if okk.sum() > 1 and 0 < Cm[q][okk].mean() < 1:
                w[j] = fast_auc(Cm[q][okk].astype(int), sq[okk])
        per[m], und[m], fallback[m], within[m] = acc, u, fb, w
    maj, orc = np.zeros(len(qs)), np.zeros(len(qs))
    majfb = np.zeros(len(qs))
    for j, q in enumerate(qs):
        orc[j] = np.nanmax(C0[q])
        tied = majority_groups(D.s, q, np.where(cand_mask[q])[0])
        if tied is None:
            maj[j], majfb[j] = rnd[j], 1
        else:
            maj[j] = np.mean([np.nan_to_num(Cl[q, g]).mean() for g in tied])
    per["random"], per["majority"], per["oracle"] = rnd, maj, orc
    fallback["majority"] = majfb
    g = np.array([s[KEY[lab]] for s in D.Sg], dtype=object)[qs]
    per["greedy"] = np.array([0.0 if x is None else float(x) for x in g])
    und["greedy"] = np.array([x is None for x in g], float)
    rng = np.random.default_rng(A.BOOT_SEED)
    Bi = rng.integers(0, len(qs), (N_BOOT, len(qs)))
    out = dict(n_questions=int(len(qs)), candidates_per_question_mean=float(cand_mask[qs].sum(1).mean()), methods={})
    for m, a in per.items():
        row = dict(accuracy=float(a.mean()), ci=A.ci(a[Bi].mean(1)))
        for ref in ("majority", "greedy", "random"):
            d = a - per[ref]
            row[f"minus_{ref}"] = float(d.mean())
            row[f"minus_{ref}_ci"] = A.ci(d[Bi].mean(1))
        if m in und:
            row["picked_undetermined_share"] = float(und[m].mean())
        if m in fallback:
            row["questions_without_scored_candidate"] = int(fallback[m].sum())
        if m in within:
            w = within[m]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                row.update(within_auc=float(np.nanmean(w)), within_auc_ci=A.ci([np.nanmean(w[b]) for b in Bi]), within_auc_questions=int((~np.isnan(w)).sum()))
        out["methods"][m] = row
    return out


def select(D, variants, out_dir):
    res = dict(note="Probes trained on the train split (layer and C chosen inside train, S1 target) score the 30 sampled answers of every test question. "
                    "greedy = the greedy answer of the same question (not one of the 30). Methods named '<extraction> probe, trained on <label>'.",
               fallback=dict(candidate_without_score="never picked by that method",
                             question_without_any_scored_candidate="the method gets the expected accuracy of a random pick among the candidates (count reported)",
                             majority="groups answers by parsed numeric value; ties get the mean over the tied groups; no parsable answer -> random pick",
                             undetermined_corrected_grade="in 'all' and 'common' a picked answer with an undetermined corrected grade is not counted as correct and "
                                                          "its share is reported; 'determined' removes undetermined candidates from the candidate set instead",
                             candidate_sets="all = all 30; common = candidates valid under both extraction paths (every method has a score); "
                                            "determined = common candidates whose corrected grade is determined"),
               variants={})
    base = D.token_baselines()
    for v in variants:
        z = np.load(out_dir / f"scores_t_{v}.npz")
        sc = {f"{e} probe, trained on {l}": z[f"s|{e}|{l}"].astype(float) for e in EXTS for l in LABS}
        sc["probability (answer tokens, gold-blind span)"] = base["mean_logprob (gold_blind span)"][1]
        sc["probability (whole answer)"] = base["mean_logprob (whole answer)"][1]
        sc["shortest answer"] = -np.array([[float(s["n_tokens"]) for s in r["samples"]] for r in D.s])
        K = D.vsu.shape[1]
        sets = dict(all=np.ones((D.n, K), bool), common=D.vsu & D.vso, determined=D.vsu & D.vso & ~np.isnan(D.Ys["corr"]))
        out = {}
        for name, mask in sets.items():
            for lab in LABS:
                out[f"{name}|graded_{lab}"] = select_eval(D, sc, mask, lab)
                r = out[f"{name}|graded_{lab}"]["methods"]
                say(f"select [{v}] {name}/{lab} n={out[f'{name}|graded_{lab}']['n_questions']}: " + ", ".join(
                    f"{k.split(' probe')[0] if 'probe' in k else k} {r[k]['accuracy']:.3f}" for k in ("greedy", "random", "majority", "probability (whole answer)",
                                                                                                    f"original probe, trained on {lab}", f"gold_blind probe, trained on {lab}",
                                                                                                    f"line_end probe, trained on {lab}", "oracle")))
        res["variants"][v] = out
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("greedy")
    ap.add_argument("s1")
    ap.add_argument("extra")
    ap.add_argument("train")
    ap.add_argument("--sections", default="protocol,strict,y3,select")
    ap.add_argument("--variants", default="as_is,dedup")
    args = ap.parse_args()
    want, variants = args.sections.split(","), args.variants.split(",")
    out_dir = Path(args.train)
    path = out_dir / "results_t.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def save():
        path.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    import watchdog
    watchdog.keep_awake(True)          # the laptop went to sleep during the first attempt; released when the process exits
    D = Data(args.greedy, args.s1, args.extra, args.train)
    res["data"] = D.summary()
    expected = 1950
    if D.nt < expected:
        say(f"PARTIAL DATA: {D.nt} of {expected} train rows (smoke test only)")
        res["data"]["partial"] = True
    say(json.dumps(res["data"]))
    save()
    if "protocol" in want:
        res["protocol"] = protocol(D, variants)
        save()
    if "strict" in want:
        res["strict"] = strict(D, variants, out_dir)
        save()
    if "y3" in want:
        s2 = X.load_recs(args.extra, "s2")
        AX.annotate(s2, True)
        res["y3"] = {f"{k}|s2_{n}": y3(D, k, s2, n) for k, n in (("exact3", 200), ("exact3", 650), ("dedup", 200), ("dedup", 650), ("as_is", 200), ("as_is", 650))}
        save()
    if "select" in want:
        res["select"] = select(D, variants, out_dir)
        save()


if __name__ == "__main__":
    main()
