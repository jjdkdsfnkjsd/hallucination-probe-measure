#!/usr/bin/env python
"""ORGAD-AUDIT analysis (local, CPU). Rules are fixed in prereg.md (section 4, 7 and amendment 1).

  python analyze.py greedy results/<greedy run>/out
        RQ1 (80/20 inside the test split, 5 seeds, every layer), layer selection, RQ5. Writes results_greedy.json.
  python analyze.py full results/<greedy run>/out results/<s1 run>/out [--train results/<train run>/out]
        RQ3, RQ4, RQ2(b) and, with --train, the original protocol. Writes results_full.json.
"""
import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message=".*lbfgs failed to converge.*")

SEEDS = [0, 5, 26, 42, 63]
N_BOOT, N_PERM, BOOT_SEED = 2000, 1000, 12345
POS = {"eoq": 0, "exact_u": 1, "exact_o": 2}     # greedy feature slots
PAPER = {"eoq": 0.72, "exact": 0.92, "logits_min_exact": 0.71}
MARGIN = 0.03


# ---------------------------------------------------------------- loading
def load(out, mode):
    out = Path(out)
    recs, arrays = [], {}
    for f in sorted(out.glob(f"{mode}_*.jsonl")):
        recs += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        z = np.load(f.with_suffix(".npz"))
        for k in z.files:
            arrays.setdefault(k, []).append(z[k])
    layers = arrays.pop("layers")[0].tolist()
    qid = np.concatenate(arrays.pop("qid"))
    assert [r["qid"] for r in recs] == qid.tolist()
    merged = {}
    for k in list(arrays):                       # fill chunk by chunk: peak memory = total + one chunk
        parts = arrays.pop(k)
        out_arr = np.empty((sum(len(p) for p in parts),) + parts[0].shape[1:], parts[0].dtype)
        i = 0
        while parts:
            p = parts.pop(0)
            out_arr[i:i + len(p)] = p
            i += len(p)
        merged[k] = out_arr
    return recs, merged, layers


def auc(y, s):
    y = np.asarray(y)
    if y.min() == y.max():
        return np.nan
    return float(roc_auc_score(y, s))


def ci(vals):
    vals = np.asarray(vals, float)
    vals = vals[~np.isnan(vals)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) else [np.nan, np.nan]


def boot_idx(n, rng):
    return rng.integers(0, n, size=(N_BOOT, n))


def lr_fit(X, y, seed=0):
    return LogisticRegression(random_state=seed).fit(X, y)       # probe.py init_and_train_classifier: defaults


# ---------------------------------------------------------------- token-probability scores
def span_scores(s, which):
    span = s[f"span_{which}"]
    if span is None:
        return None
    a, b = span[0], min(span[1], len(s["lp_gen"]) - 1)
    a = max(a, 0)
    if b < a:
        return None
    lp, lg = np.array(s["lp_gen"][a:b + 1]), np.array(s["logit_gen"][a:b + 1])
    return dict(mean_logprob=float(lp.mean()), min_prob=float(np.exp(lp.min())), min_logit=float(lg.min()),
                mean_logprob_fwd=float(np.mean(s["lp_fwd"][a:b + 1])))


# ---------------------------------------------------------------- answer-string features (RQ5)
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def to_float(tok):
    try:
        return float(tok.replace(",", "").rstrip("."))
    except ValueError:
        return None


def string_features(exact, question, n_answer_tokens):
    """log|x|, digit count, integer or not, reuse of a number from the question, answer length."""
    exact = exact if isinstance(exact, str) else ""
    m = NUM.search(exact)
    x = to_float(m.group(0)) if m else None
    q_nums = {v for v in (to_float(t) for t in NUM.findall(question)) if v is not None}
    return [float(x is not None), np.log10(abs(x) + 1.0) if x is not None else 0.0,
            float(sum(c.isdigit() for c in exact)), float(x is not None and float(x).is_integer()),
            float(x is not None and x in q_nums), float(len(exact)), float(n_answer_tokens)]


STRING_FEATURES = ["has_number", "log10(|x|+1)", "n_digits", "is_integer", "number_in_question", "exact_chars", "answer_tokens"]


def string_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


# ---------------------------------------------------------------- RQ1
def rq1_grid(X, y, valid):
    """AUC[seed, layer] with the original split (compile_probing_indices): 20% validation, then drop invalid."""
    n = len(y)
    n_val = min(1000, round(0.2 * n))

    def one(si, seed, layer):
        tr, va = train_test_split(np.arange(n), test_size=n_val, random_state=seed)
        tr, va = tr[valid[tr]], va[valid[va]]
        clf = lr_fit(X[tr, layer].astype(np.float32), y[tr], seed)
        return si, layer, auc(y[va], clf.predict_proba(X[va, layer].astype(np.float32))[:, 1])

    res = Parallel(n_jobs=-1)(delayed(one)(si, seed, layer) for si, seed in enumerate(SEEDS) for layer in range(X.shape[1]))
    grid = np.zeros((len(SEEDS), X.shape[1]))
    for si, layer, a in res:
        grid[si, layer] = a
    return grid


def baseline_on_splits(score, y, valid):
    n = len(y)
    n_val = min(1000, round(0.2 * n))
    vals = []
    for seed in SEEDS:
        _, va = train_test_split(np.arange(n), test_size=n_val, random_state=seed)
        va = va[valid[va] & ~np.isnan(score[va])]
        vals.append(auc(y[va], score[va]))
    return dict(mean=float(np.mean(vals)), std=float(np.std(vals)), per_seed=vals)


def greedy_tables(recs):
    S = [r["samples"][0] for r in recs]
    y = np.array([s["correct"] for s in S])
    valid_u = np.array([s["span_u"] is not None for s in S])
    valid_o = np.array([s["span_o"] is not None for s in S])
    return S, y, valid_u, valid_o


def run_greedy(args):
    out = Path(args.greedy)
    recs, arr, _ = load(out, "greedy")
    F = arr["feats"]                                   # (n, 3, 32, H) float16
    S, y, valid_u, valid_o = greedy_tables(recs)
    n = len(y)
    res = dict(n=n, accuracy=float(y.mean()), valid_exact_u=int(valid_u.sum()), valid_exact_o=int(valid_o.sum()),
               accuracy_valid_u=float(y[valid_u].mean()), accuracy_valid_o=float(y[valid_o].mean()),
               no_answer_u=int(sum(s["exact_u"] == "NO ANSWER" for s in S)),
               exact_u_equals_o=int(sum(s["exact_u"] == s["exact_o"] for s in S)),
               span_last_token_same=int(sum(s["span_u"] is not None and s["span_o"] is not None and s["span_u"][1] == s["span_o"][1] for s in S)),
               hit_max_tokens=int(sum(s["hit_max"] for s in S)),
               answer_tokens_mean=float(np.mean([s["n_tokens"] for s in S])))
    print(json.dumps(res, indent=1))

    # RQ1: every layer, 5 seeds; rows = extraction path used for the validity filter and the exact position
    rq1 = {}
    for name, pos, valid in (("exact_u", "exact_u", valid_u), ("exact_o", "exact_o", valid_o),
                             ("eoq_valid_u", "eoq", valid_u), ("eoq_valid_o", "eoq", valid_o)):
        grid = rq1_grid(F[:, POS[pos]], y, valid)
        mean = grid.mean(0)
        best = int(np.argmax(mean))
        rq1[name] = dict(layer=best, auc_mean=float(mean[best]), auc_std=float(grid[:, best].std()),
                         per_seed=grid[:, best].tolist(), by_layer_mean=mean.tolist(), by_layer_std=grid.std(0).tolist())
        print(f"RQ1 {name}: best layer {best}, AUC {mean[best]:.3f} ± {grid[:, best].std():.3f}")
    for path, valid in (("u", valid_u), ("o", valid_o)):
        sc = [span_scores(s, path) for s in S]
        for key in ("min_logit", "min_prob", "mean_logprob"):
            v = np.array([d[key] if d else np.nan for d in sc])
            rq1[f"{key}_exact_{path}"] = baseline_on_splits(v, y, valid)
            print(f"RQ1 baseline {key}_exact_{path}: {rq1[f'{key}_exact_{path}']['mean']:.3f} ± {rq1[f'{key}_exact_{path}']['std']:.3f}")
    verdict = {}
    for row, target in (("eoq_valid_u", "eoq"), ("exact_u", "exact"), ("eoq_valid_o", "eoq"), ("exact_o", "exact")):
        diff = rq1[row]["auc_mean"] - PAPER[target]
        verdict[row] = dict(paper=PAPER[target], ours=rq1[row]["auc_mean"], diff=diff, reproduced=bool(abs(diff) <= 0.05))
    for path in ("u", "o"):
        diff = rq1[f"min_logit_exact_{path}"]["mean"] - PAPER["logits_min_exact"]
        verdict[f"min_logit_exact_{path}"] = dict(paper=PAPER["logits_min_exact"], ours=rq1[f"min_logit_exact_{path}"]["mean"],
                                                  diff=diff, reproduced=bool(abs(diff) <= 0.05))
    res["rq1"], res["rq1_verdict"] = rq1, verdict
    res["selected_layers"] = dict(exact_u=rq1["exact_u"]["layer"], exact_o=rq1["exact_o"]["layer"],
                                  eoq=rq1["eoq_valid_u"]["layer"])

    # RQ5: answer string only, and question TF-IDF only; 5-fold cross-fitted, question bootstrap
    rng = np.random.default_rng(BOOT_SEED)
    Xs = np.array([string_features(s["exact_u"], r["question"], s["n_tokens"]) for r, s in zip(recs, S)])
    text = np.array([r["question"] for r in recs])
    oof_s, oof_t = np.zeros(n), np.zeros(n)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(np.arange(n), y):
        oof_s[te] = string_model().fit(Xs[tr], y[tr]).decision_function(Xs[te])
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(text[tr])
        oof_t[te] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(vec.transform(text[tr]), y[tr]) \
            .decision_function(vec.transform(text[te]))
    B = boot_idx(n, rng)
    res["rq5"] = dict(
        features=STRING_FEATURES,
        answer_string=dict(auc=auc(y, oof_s), ci=ci([auc(y[b], oof_s[b]) for b in B])),
        answer_string_valid_u=dict(auc=auc(y[valid_u], oof_s[valid_u])),
        question_tfidf=dict(auc=auc(y, oof_t), ci=ci([auc(y[b], oof_t[b]) for b in B])))
    print("RQ5:", json.dumps(res["rq5"], indent=1))
    (out / "results_greedy.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", out / "results_greedy.json")
    print("layers for S1 (first = main):", s1_layers(res["selected_layers"]))


def s1_layers(sel):
    main = sel["exact_u"]
    cand = [main, sel["exact_o"]] + [main + d for d in (-2, -1, 1, 2)]
    seen = []
    for c in cand:
        if 0 <= c < 32 and c not in seen:
            seen.append(c)
    return ",".join(str(c) for c in seen)


# ---------------------------------------------------------------- RQ2(b)
def clusters(wrong_exacts):
    """resamples_utils.get_error_stats, the clustering of wrong exact answers (verbatim logic)."""
    ctr = {}
    for ans in wrong_exacts:
        flag = 0
        if ans in ctr:
            ctr[ans] += 1
            flag = 1
        else:
            for existing in ctr:
                if (ans.lower() in existing.lower()) or (existing.lower() in ans.lower()):
                    ctr[existing] += 1
                    flag = 1
        if flag == 0:
            ctr[ans] = 1
    return ctr


TYPES = ["A", "B1", "B2", "C1", "C2", "D", "E1", "E2"]


def question_types(samples, n, rule):
    """Type membership (non-exclusive) of one question from n resamples. rule: 'code' or 'paper'."""
    correct = sum(s["correct"] for s in samples)
    ctr = clusters([s["exact_u"] for s in samples if not s["correct"] and s["valid_u"]])
    n_wrong = len(ctr)
    largest = max(ctr.values()) if ctr else 0
    no_ans = ctr.get("NO ANSWER", 0)
    if rule == "code":       # resamples_utils.get_types_of_mistakes
        half, third, sixth = n // 2, n // 3, n // 6
        a = no_ans > 0 and no_ans == largest and no_ans > correct
        return dict(A=a, B1=correct == n, B2=correct >= half and n_wrong > 0,
                    C1=largest >= half and not a and correct == 0, C2=largest >= half and not a and correct > 0,
                    D=abs(correct - largest) <= sixth and correct > sixth and largest > sixth,
                    E1=n_wrong >= third and correct == 0, E2=n_wrong >= third - 1 and correct > 0)
    # paper text (section 5.1): halves are relative to K, the 5 and the 10 are absolute counts
    a = no_ans >= n / 2
    distinct = n_wrong + (1 if correct > 0 else 0)
    return dict(A=a, B1=correct == n, B2=n / 2 <= correct < n,
                C1=largest >= n / 2 and not a and correct == 0, C2=largest >= n / 2 and not a and correct > 0,
                D=abs(correct - largest) <= 5 and correct >= 5 and largest >= 5,
                E1=distinct > 10 and correct == 0, E2=distinct > 10 and correct > 0)


def rq2b(s1_recs, k_full=30, n_sub=200):
    rng = np.random.default_rng(0)
    out = {}
    for rule in ("code", "paper"):
        full = np.array([[question_types(r["samples"], k_full, rule)[t] for t in TYPES] for r in s1_recs])
        res = {str(k_full): dict(share={t: float(full[:, i].mean()) for i, t in enumerate(TYPES)},
                                 no_type=float((~full.any(1)).mean()))}
        for k in (10, 20):
            shares, changed, changed_any, none = [], [], [], []
            for _ in range(n_sub):
                sub = np.array([[question_types([r["samples"][j] for j in rng.choice(k_full, k, replace=False)], k, rule)[t]
                                 for t in TYPES] for r in s1_recs])
                shares.append(sub.mean(0))
                changed.append((sub != full).mean(0))
                changed_any.append((sub != full).any(1).mean())
                none.append((~sub.any(1)).mean())
            shares, changed = np.array(shares), np.array(changed)
            res[str(k)] = dict(
                share={t: float(shares[:, i].mean()) for i, t in enumerate(TYPES)},
                share_interval={t: ci(shares[:, i]) for i, t in enumerate(TYPES)},
                differs_from_k30={t: float(changed[:, i].mean()) for i, t in enumerate(TYPES)},
                differs_from_k30_interval={t: ci(changed[:, i]) for i, t in enumerate(TYPES)},
                any_type_differs_from_k30=float(np.mean(changed_any)), any_type_differs_interval=ci(changed_any),
                no_type=float(np.mean(none)))
        out[rule] = res
    return out


# ---------------------------------------------------------------- RQ3
def verdict_rq3(c):
    if c[0] > 0:
        return "difficulty-plus: probe adds predictive information beyond d (CI lower bound > 0)"
    if c[0] >= -MARGIN and c[1] <= MARGIN:
        return "practically small: whole CI inside [-0.03, +0.03]"
    return "inconclusive"


def rq3(Xe, Xq, y, d, valid, folds, rng):
    """5-fold cross-fitting on questions with a valid greedy exact answer."""
    idx = np.where(valid)[0]
    n = len(idx)
    s_exact, s_eoq, s_comb, s_d = np.zeros(n), np.zeros(n), np.zeros(n), d[idx].astype(float)
    pos = {q: i for i, q in enumerate(idx)}
    for f in sorted(set(folds)):
        te = idx[folds[idx] == f]
        tr = idx[folds[idx] != f]
        probe = lr_fit(Xe[tr], y[tr])
        s_te = probe.decision_function(Xe[te])
        oof = np.zeros(len(tr))                      # inner out-of-fold probe scores on the training questions
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(tr, y[tr]):
            oof[b] = lr_fit(Xe[tr[a]], y[tr[a]]).decision_function(Xe[tr[b]])
        comb = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(np.column_stack([d[tr], oof]), y[tr])
        ii = [pos[q] for q in te]
        s_exact[ii] = s_te
        s_comb[ii] = comb.decision_function(np.column_stack([d[te], s_te]))
        s_eoq[ii] = lr_fit(Xq[tr], y[tr]).decision_function(Xq[te])
    yy = y[idx]
    B = boot_idx(n, rng)
    stat = lambda s: dict(auc=auc(yy, s), ci=ci([auc(yy[b], s[b]) for b in B]))
    delta = auc(yy, s_comb) - auc(yy, s_d)
    dci = ci([auc(yy[b], s_comb[b]) - auc(yy[b], s_d[b]) for b in B])
    qs = np.quantile(s_d, [0.2, 0.4, 0.6, 0.8])
    strata = np.searchsorted(qs, s_d, side="right")
    by = []
    for k in range(5):
        m = strata == k
        by.append(dict(stratum=k, n=int(m.sum()), d_min=float(s_d[m].min()) if m.any() else None,
                       d_max=float(s_d[m].max()) if m.any() else None, accuracy=float(yy[m].mean()) if m.any() else None,
                       exact_auc=auc(yy[m], s_exact[m]) if m.sum() > 1 else np.nan))
    return dict(n=n, accuracy=float(yy.mean()), d=stat(s_d), eoq=stat(s_eoq), exact=stat(s_exact), d_plus_exact=stat(s_comb),
                delta=delta, delta_ci=dci, delta_ci_halfwidth=(dci[1] - dci[0]) / 2, verdict=verdict_rq3(dci),
                exact_auc_by_d_quintile=by, spearman_d_exact=float(spearman(s_d, s_exact)))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


# ---------------------------------------------------------------- RQ4
def within_auc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels)
    c, w = scores[labels == 1], scores[labels == 0]
    if len(c) == 0 or len(w) == 0:
        return np.nan
    diff = c[:, None] - w[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def rq4(g_recs, s_recs, Xg, Fs, y, valid_g, folds, path, d, rng, train_probe=None):
    """Within-question AUC of each scoring method on the same (correct, wrong) answer pairs.

    Xg: greedy exact-answer features (n, H) for this extraction path; Fs: S1 features (n, K, H).
    train_probe: optional classifier trained elsewhere (exploratory, train split)."""
    n = len(g_recs)
    Sg = [r["samples"][0] for r in g_recs]
    Xs_g = np.array([string_features(s[f"exact_{path}"], r["question"], s["n_tokens"]) for r, s in zip(g_recs, Sg)])
    methods = ["probe", "mean_logprob", "min_prob", "min_logit", "answer_string"] + (["probe_train_split"] if train_probe else [])
    per_q = {m: np.full(n, np.nan) for m in methods}
    pooled = {m: [] for m in methods}
    pooled_y, used, n_valid_answers, n_answers = [], np.zeros(n, bool), 0, 0
    for f in sorted(set(folds)):
        tr = np.where((folds != f) & valid_g)[0]
        probe = lr_fit(Xg[tr], y[tr])
        smodel = string_model().fit(Xs_g[tr], y[tr])
        for q in np.where(folds == f)[0]:
            samples = s_recs[q]["samples"]
            n_answers += len(samples)
            keep = [k for k, s in enumerate(samples) if s[f"span_{path}"] is not None and span_scores(s, path) is not None]
            n_valid_answers += len(keep)
            if not keep:
                continue
            lab = np.array([samples[k]["correct"] for k in keep])
            tok = [span_scores(samples[k], path) for k in keep]
            X = Fs[q, keep].astype(np.float32)
            sc = dict(probe=probe.decision_function(X),
                      mean_logprob=np.array([t["mean_logprob"] for t in tok]),
                      min_prob=np.array([t["min_prob"] for t in tok]),
                      min_logit=np.array([t["min_logit"] for t in tok]),
                      answer_string=smodel.decision_function(np.array(
                          [string_features(samples[k][f"exact_{path}"], s_recs[q]["question"], samples[k]["n_tokens"]) for k in keep])))
            if train_probe:
                sc["probe_train_split"] = train_probe.decision_function(X)
            for m in methods:
                pooled[m] += sc[m].tolist()
            pooled_y += lab.tolist()
            if 0 < lab.sum() < len(lab):
                used[q] = True
                for m in methods:
                    per_q[m][q] = within_auc(sc[m], lab)
    qs = np.where(used)[0]
    B = qs[boot_idx(len(qs), rng)]
    res = dict(path=path, n_questions=int(len(qs)), n_answers=n_answers, n_answers_valid=n_valid_answers,
               d_all=quantiles(d), d_subset=quantiles(d[qs]), greedy_accuracy_subset=float(y[qs].mean()),
               greedy_accuracy_all=float(y.mean()), methods={})
    for m in methods:
        v = per_q[m]
        res["methods"][m] = dict(within_auc=float(np.nanmean(v[qs])), ci=ci([np.nanmean(v[b]) for b in B]),
                                 pooled_auc=auc(pooled_y, pooled[m]))
    base = [m for m in methods if m not in ("probe", "probe_train_split")]
    best = max(base, key=lambda m: res["methods"][m]["within_auc"])
    res["best_baseline"] = best
    res["probe_minus"] = {m: dict(diff=float(np.nanmean(per_q["probe"][qs] - per_q[m][qs])),
                                  ci=ci([np.nanmean(per_q["probe"][b] - per_q[m][b]) for b in B])) for m in base}
    if train_probe:
        res["probe_train_split_minus"] = {m: dict(diff=float(np.nanmean(per_q["probe_train_split"][qs] - per_q[m][qs])),
                                                  ci=ci([np.nanmean(per_q["probe_train_split"][b] - per_q[m][b]) for b in B]))
                                          for m in base}
    p = res["methods"]["probe"]
    res["verdict_1"] = "separates within a question (CI lower bound > 0.5)" if p["ci"][0] > 0.5 else "CI lower bound not above 0.5"
    res["verdict_2"] = ("internal representation beyond output probability and string (paired CI lower bound > 0)"
                        if res["probe_minus"][best]["ci"][0] > 0 else "within-question discrimination explainable by baselines")
    res["per_question"] = {m: [None if np.isnan(x) else round(float(x), 4) for x in per_q[m]] for m in methods}
    return res, per_q, used


def quantiles(v):
    v = np.asarray(v, float)
    return dict(n=int(len(v)), mean=float(v.mean()), q10=float(np.quantile(v, .1)), q25=float(np.quantile(v, .25)),
                median=float(np.median(v)), q75=float(np.quantile(v, .75)), q90=float(np.quantile(v, .9)),
                share_0=float((v == 0).mean()), share_1=float((v == 1).mean()))


def permutation_null(g_recs, s_recs, Xg, Fs, y, valid_g, folds, path, rng):
    """Null for the probe: labels shuffled inside each question, same pairs otherwise."""
    n = len(g_recs)
    cache = []
    for f in sorted(set(folds)):
        tr = np.where((folds != f) & valid_g)[0]
        probe = lr_fit(Xg[tr], y[tr])
        for q in np.where(folds == f)[0]:
            samples = s_recs[q]["samples"]
            keep = [k for k, s in enumerate(samples) if s[f"span_{path}"] is not None and span_scores(s, path) is not None]
            if not keep:
                continue
            lab = np.array([samples[k]["correct"] for k in keep])
            if 0 < lab.sum() < len(lab):
                cache.append((probe.decision_function(Fs[q, keep].astype(np.float32)), lab))
    obs = np.mean([within_auc(s, l) for s, l in cache])
    null = [np.mean([within_auc(s, rng.permutation(l)) for s, l in cache]) for _ in range(N_PERM)]
    return dict(observed=float(obs), null_mean=float(np.mean(null)), null_q975=float(np.percentile(null, 97.5)),
                p_value=float((1 + sum(v >= obs for v in null)) / (1 + N_PERM)))


# ---------------------------------------------------------------- full analysis
def run_full(args):
    g_recs, g_arr, _ = load(args.greedy, "greedy")
    s_recs, s_arr, s_layers = load(args.s1, "s1")
    assert [r["qid"] for r in g_recs] == [r["qid"] for r in s_recs]
    sel = json.loads((Path(args.greedy) / "results_greedy.json").read_text(encoding="utf-8"))["selected_layers"]
    Lu, Lo, Lq = sel["exact_u"], sel["exact_o"], sel["eoq"]
    assert s_layers[0] == Lu, (s_layers, Lu)
    F = g_arr["feats"]
    Sg, y, valid_u, valid_o = greedy_tables(g_recs)
    n = len(y)
    rng = np.random.default_rng(BOOT_SEED)
    d = np.array([np.mean([s["correct"] for s in r["samples"]]) for r in s_recs])
    folds = np.zeros(n, int)
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.arange(n), y)):
        folds[te] = f
    Xe_u = F[:, POS["exact_u"], Lu].astype(np.float32)
    Xe_o = F[:, POS["exact_o"], Lo].astype(np.float32)     # S1 original-path features are saved at the layer selected for that path
    Xq = F[:, POS["eoq"], Lq].astype(np.float32)
    res = dict(n=n, layers=dict(exact_u=Lu, exact_o=Lo, eoq=Lq), s1_layers=s_layers)

    all_s = [s for r in s_recs for s in r["samples"]]
    gen = np.concatenate([s["lp_gen"] for s in all_s])
    fwd = np.concatenate([s["lp_fwd"] for s in all_s])
    res["s1"] = dict(
        n_answers=len(all_s), accuracy=float(np.mean([s["correct"] for s in all_s])), d=quantiles(d),
        greedy_accuracy=float(y.mean()), auc_d_for_greedy=auc(y, d),
        questions_with_both=int(np.sum((d > 0) & (d < 1))), hit_max_tokens=float(np.mean([s["hit_max"] for s in all_s])),
        answer_tokens_mean=float(np.mean([s["n_tokens"] for s in all_s])),
        valid_u=float(np.mean([s["span_u"] is not None for s in all_s])),
        valid_o=float(np.mean([s["span_o"] is not None for s in all_s])),
        no_answer_u=float(np.mean([s["exact_u"] == "NO ANSWER" for s in all_s])),
        correct_but_first_line_wrong=float(np.mean([s["correct"] and not s["correct_extraction_text"] for s in all_s])),
        valid_u_among_correct=float(np.mean([s["span_u"] is not None for s in all_s if s["correct"]])),
        valid_u_among_wrong=float(np.mean([s["span_u"] is not None for s in all_s if not s["correct"]])),
        logprob_gen_vs_forward=dict(mean_abs_diff=float(np.mean(np.abs(gen - fwd))), q99_abs_diff=float(np.quantile(np.abs(gen - fwd), .99)),
                                    corr=float(np.corrcoef(gen, fwd)[0, 1])))
    print("S1:", json.dumps(res["s1"], indent=1))

    # RQ4 first (amendment 1, item 7)
    train_probe = None
    if args.train:
        train_probe, res["original_protocol"] = original_protocol(args.train, F, y, valid_u, valid_o, Sg)
    res["rq4"], per_q, used = rq4(g_recs, s_recs, Xe_u, s_arr["feats_u"][:, :, 0], y, valid_u, folds, "u", d, rng,
                                  train_probe=train_probe.get(("u", Lu)) if train_probe else None)
    res["rq4"]["permutation"] = permutation_null(g_recs, s_recs, Xe_u, s_arr["feats_u"][:, :, 0], y, valid_u, folds, "u", rng)
    show_rq4(res["rq4"])
    res["rq4_original_path"], _, _ = rq4(g_recs, s_recs, Xe_o, s_arr["feats_o"], y, valid_o, folds, "o", d, rng)
    show_rq4(res["rq4_original_path"])
    # exploratory: RQ4 by d tercile of the subset, and other saved layers
    qs = np.where(used)[0]
    cuts = np.quantile(d[qs], [1 / 3, 2 / 3])
    res["rq4_by_d_exploratory"] = []
    for k in range(3):
        m = qs[np.searchsorted(cuts, d[qs], side="right") == k]
        res["rq4_by_d_exploratory"].append(dict(tercile=k, n=int(len(m)), d_min=float(d[m].min()), d_max=float(d[m].max()),
                                                **{mm: float(np.nanmean(per_q[mm][m])) for mm in per_q}))
    res["rq4_other_layers_exploratory"] = {}
    for j, layer in enumerate(s_layers[1:], 1):
        r, _, _ = rq4(g_recs, s_recs, F[:, POS["exact_u"], layer].astype(np.float32), s_arr["feats_u"][:, :, j], y, valid_u,
                      folds, "u", d, np.random.default_rng(BOOT_SEED))
        res["rq4_other_layers_exploratory"][str(layer)] = dict(within_auc=r["methods"]["probe"]["within_auc"],
                                                               ci=r["methods"]["probe"]["ci"], pooled_auc=r["methods"]["probe"]["pooled_auc"])

    res["rq3"] = rq3(Xe_u, Xq, y, d, valid_u, folds, rng)
    res["rq3_original_path"] = rq3(Xe_o, Xq, y, d, valid_o, folds, rng)
    for k in ("rq3", "rq3_original_path"):
        r = res[k]
        print(f"{k}: n={r['n']} AUC d {r['d']['auc']:.3f}, EoQ {r['eoq']['auc']:.3f}, exact {r['exact']['auc']:.3f}, "
              f"d+exact {r['d_plus_exact']['auc']:.3f}, delta {r['delta']:+.3f} [{r['delta_ci'][0]:+.3f}, {r['delta_ci'][1]:+.3f}] -> {r['verdict']}")

    res["rq2b"] = rq2b(s_recs)
    for rule in ("code", "paper"):
        for k in ("10", "20", "30"):
            print(f"RQ2(b) {rule} K={k}:", {t: round(v, 3) for t, v in res["rq2b"][rule][k]["share"].items()})
    out = Path(args.s1) / "results_full.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", out)


def show_rq4(r):
    print(f"RQ4 path {r['path']}: {r['n_questions']} questions, valid answers {r['n_answers_valid']}/{r['n_answers']}")
    for m, v in r["methods"].items():
        print(f"   {m:<18} within {v['within_auc']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]  pooled {v['pooled_auc']:.3f}")
    for m, v in r["probe_minus"].items():
        print(f"   probe - {m:<14} {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    print("  ", r["verdict_1"], "|", r["verdict_2"], "| best baseline:", r["best_baseline"])


def original_protocol(train_dir, F_test, y_test, valid_u, valid_o, S_test):
    """Amendment 1, item 5: probe trained on the train split, test split bootstrapped per seed (probe.py)."""
    t_recs, t_arr, _ = load(train_dir, "greedy")
    Ft = t_arr["feats"]
    St, yt, tvalid_u, tvalid_o = greedy_tables(t_recs)
    out, probes = dict(n_train=len(yt), train_accuracy=float(yt.mean())), {}
    for path, tvalid, valid in (("u", tvalid_u, valid_u), ("o", tvalid_o, valid_o)):
        for name, pos in (("exact", f"exact_{path}"), ("eoq", "eoq")):
            grid = rq1_grid(Ft[:, POS[pos]], yt, tvalid)             # layer chosen on the train-internal validation split
            layer = int(np.argmax(grid.mean(0)))
            tr = np.where(tvalid)[0]
            te = np.where(valid)[0]
            Xtr, Xte = Ft[tr, POS[pos], layer].astype(np.float32), F_test[te, POS[pos], layer].astype(np.float32)
            vals = []
            for seed in SEEDS:
                clf = lr_fit(Xtr, yt[tr], seed)
                Xb, yb = resample(Xte, y_test[te], random_state=seed)
                vals.append(auc(yb, clf.predict_proba(Xb)[:, 1]))
            clf = lr_fit(Xtr, yt[tr], 0)
            out[f"{name}_{path}"] = dict(layer=layer, validation_auc=float(grid.mean(0)[layer]), test_auc_mean=float(np.mean(vals)),
                                         test_auc_std=float(np.std(vals)), test_auc_full=auc(y_test[te], clf.predict_proba(Xte)[:, 1]),
                                         n_train=int(len(tr)), n_test=int(len(te)))
            print(f"original protocol {name}_{path}: layer {layer}, test AUC {np.mean(vals):.3f} ± {np.std(vals):.3f}")
        sc = np.array([(span_scores(s, path) or {}).get("min_logit", np.nan) for s in S_test])
        te = np.where(valid & ~np.isnan(sc))[0]
        vals = [auc(*reversed(resample(sc[te], y_test[te], random_state=seed))) for seed in SEEDS]
        out[f"min_logit_exact_{path}"] = dict(test_auc_mean=float(np.mean(vals)), test_auc_std=float(np.std(vals)))
    # probes for the exploratory RQ4 repeat: train-split probe at each layer saved for S1 is fitted on demand
    class Lazy(dict):
        def get(self, key, default=None):
            path, layer = key
            if key not in self:
                tv = tvalid_u if path == "u" else tvalid_o
                tr = np.where(tv)[0]
                self[key] = lr_fit(Ft[tr, POS[f"exact_{path}"], layer].astype(np.float32), yt[tr], 0)
            return self[key]
    return Lazy(), out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("greedy")
    g.add_argument("greedy")
    f = sub.add_parser("full")
    f.add_argument("greedy")
    f.add_argument("s1")
    f.add_argument("--train", default=None)
    args = ap.parse_args()
    run_greedy(args) if args.cmd == "greedy" else run_full(args)


if __name__ == "__main__":
    main()
