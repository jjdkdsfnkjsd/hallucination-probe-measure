#!/usr/bin/env python
"""ORGAD-AUDIT, analyses added by prereg amendment 2 (E0-E6). Local, CPU.

  python analyze_ext.py results/<greedy>/out results/<s1>/out [--extra results/<extra>/out] [--sections e1,e3,...]

Writes results_ext.json (in the s1 directory; sections are merged into an existing file) and label_review.csv.
Status of each block (confirmatory addition vs exploratory) is fixed in prereg.md, amendment 2.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, cohen_kappa_score, log_loss
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

import analyze as A
from numparse import last_number, numbers, parse_answer, same_number

POS, SEEDS = A.POS, A.SEEDS
CONDS = {"A": ("orig", "o"), "B": ("corr", "o"), "C": ("orig", "u"), "D": ("corr", "u")}


def scaled_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def pval(diffs):
    d = np.asarray(diffs, float)
    d = d[~np.isnan(d)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if len(d) else np.nan


def holm(ps):
    """Holm-adjusted p values for a dict name -> p."""
    names = sorted(ps, key=lambda k: ps[k])
    out, running = {}, 0.0
    for i, k in enumerate(names):
        running = max(running, min(1.0, (len(names) - i) * ps[k]))
        out[k] = running
    return out


# ---------------------------------------------------------------- E1: corrected grading
def annotate(recs, first_line):
    """Adds corr (1/0/None), corr_strict, final_value, final_src to every sample."""
    for r in recs:
        for s in r["samples"]:
            text = s["text"].replace("</s>", "")
            scope = text.split("\n")[0] if first_line else text
            v, src = None, "none"
            if s["valid_u"] == 1 and s["exact_u"] not in ("NO ANSWER", ""):
                v, src = parse_answer(s["exact_u"]), "exact_u"
            if v is None:
                ln = last_number(scope)
                v, src = (ln[2], "last_number") if ln else (None, "none")
            s["corr"], s["final_value"], s["final_src"] = same_number(v, r["label"]), v, src
            s["corr_strict"] = None if v is None else int(abs(v - r["label"]) < 0.005)
            s["scope"] = scope


def disagreement_kind(s, label):
    vals = [v for _, _, v in numbers(s["scope"])]
    has_gold = any(abs(v - label) < 0.005 for v in vals)
    if s["correct"] == 1 and s["corr"] == 0:
        return "gold appears as a number, final answer differs" if has_gold else "gold matched only inside another number or string"
    if s["correct"] == 0 and s["corr"] == 1:
        return "equal value in another format"
    return "undetermined" if s["corr"] is None else ""


def e1(sets, out_dir):
    res, review = {}, []
    rng = np.random.default_rng(0)
    for name, recs in sets.items():
        tab = np.zeros((2, 3), int)       # rows: original 1/0; columns: corrected 1, 0, undetermined
        kinds, by_src, strict_diff = {}, {}, 0
        rows = []
        for r in recs:
            for k, s in enumerate(r["samples"]):
                c = 2 if s["corr"] is None else 1 - s["corr"]
                tab[1 - s["correct"], c] += 1
                by_src[s["final_src"]] = by_src.get(s["final_src"], 0) + 1
                strict_diff += int(s["corr"] is not None and s["corr"] != s["corr_strict"])
                kind = disagreement_kind(s, r["label"])
                if kind:
                    kinds[kind] = kinds.get(kind, 0) + 1
                rows.append((name, r["qid"], k, r["label"], s["correct"], s["corr"], kind, s["exact_u"], s["final_value"],
                             s["final_src"], s["hit_max"], r["question"].strip(), s["scope"].replace("\n", " \\n ")))
        n = int(tab.sum())
        det = tab[:, :2]
        res[name] = dict(
            n=n, original_accuracy=float(tab[0].sum() / n), corrected_accuracy_determined=float(det[:, 0].sum() / det.sum()),
            table=dict(orig1_corr1=int(tab[0, 0]), orig1_corr0=int(tab[0, 1]), orig1_undetermined=int(tab[0, 2]),
                       orig0_corr1=int(tab[1, 0]), orig0_corr0=int(tab[1, 1]), orig0_undetermined=int(tab[1, 2])),
            disagreement_rate_determined=float((tab[0, 1] + tab[1, 0]) / det.sum()),
            false_positive_share_of_original_correct=float(tab[0, 1] / max(1, tab[0, :2].sum())),
            false_negative_share_of_original_wrong=float(tab[1, 0] / max(1, tab[1, :2].sum())),
            undetermined_rate=float(tab[:, 2].sum() / n), kinds=kinds, final_answer_source=by_src,
            differs_under_strict_rule=strict_diff)
        dis = [x for x in rows if x[6]]
        agree = [x for x in rows if not x[6]]
        cap = len(dis) if name == "greedy_test" else min(len(dis), 300)
        review += [dis[i] for i in sorted(rng.choice(len(dis), cap, replace=False))] if dis else []
        if name == "greedy_test":
            review += [agree[i] for i in sorted(rng.choice(len(agree), min(60, len(agree)), replace=False))]
    with open(out_dir / "label_review.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "qid", "sample", "gold", "original_label", "corrected_label", "kind", "extracted", "final_value",
                    "final_source", "cut_at_max_tokens", "question", "answer_text", "human_label"])
        w.writerows([list(x) + [""] for x in review])
    res["review_file_rows"] = len(review)
    return res


# ---------------------------------------------------------------- E0 / E3-A
def greedy_labels(recs):
    S = [r["samples"][0] for r in recs]
    y = dict(orig=np.array([s["correct"] for s in S]), corr=np.array([s["corr"] if s["corr"] is not None else 0 for s in S]))
    det = dict(orig=np.ones(len(S), bool), corr=np.array([s["corr"] is not None for s in S]))
    valid = dict(u=np.array([s["span_u"] is not None for s in S]), o=np.array([s["span_o"] is not None for s in S]))
    return S, y, det, valid


def grid_row(X, y, ok):
    grid = A.rq1_grid(X, y, ok)
    mean = grid.mean(0)
    best = int(np.argmax(mean))
    return dict(layer=best, auc_mean=float(mean[best]), auc_std=float(grid[:, best].std()), n=int(ok.sum()),
                accuracy=float(y[ok].mean()), by_layer_mean=mean.tolist())


def oof_scores(X, y, idx, seed=0):
    s = np.zeros(len(idx))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(idx, y[idx]):
        s[te] = A.lr_fit(X[idx[tr]], y[idx[tr]]).decision_function(X[idx[te]])
    return s


def train_to_test(Xt, yt, okt, X, y, ok, keep=None):
    """Original protocol: layer chosen on the train-internal validation split, probe fitted on train, scored on test."""
    grid = A.rq1_grid(Xt, yt, okt)
    layer = int(np.argmax(grid.mean(0)))
    tr, te = np.where(okt)[0], np.where(ok)[0]

    def one(L):
        clf = A.lr_fit(Xt[tr, L].astype(np.float32), yt[tr], 0)
        return clf.decision_function(X[te, L].astype(np.float32))
    by_layer = Parallel(n_jobs=4, prefer="threads")(delayed(one)(L) for L in range(X.shape[1]))
    s = by_layer[layer]
    vals = []
    for seed in SEEDS:      # probe.py: the test set is bootstrapped once per seed
        clf = A.lr_fit(Xt[tr, layer].astype(np.float32), yt[tr], seed)
        Xb, yb = resample(X[te, layer].astype(np.float32), y[te], random_state=seed)
        vals.append(A.auc(yb, clf.decision_function(Xb)))
    rng = np.random.default_rng(A.BOOT_SEED)
    B = A.boot_idx(len(te), rng)
    out = dict(layer=layer, validation_auc=float(grid.mean(0)[layer]), n_train=int(len(tr)), n_test=int(len(te)),
               test_auc_mean=float(np.mean(vals)), test_auc_std=float(np.std(vals)), test_auc_full=A.auc(y[te], s),
               test_auc_ci=A.ci([A.auc(y[te][b], s[b]) for b in B]),
               test_auc_by_layer=[A.auc(y[te], v) for v in by_layer])
    if keep is not None:
        m = keep[te]
        out["test_auc_without_overlap"] = A.auc(y[te][m], s[m])
        out["n_test_without_overlap"] = int(m.sum())
    return out, (te, s)


def e3a(F, g_recs, Ft=None, t_recs=None, overlap=None):
    S, y, det, valid = greedy_labels(g_recs)
    res = dict(conditions={k: dict(label=v[0], extraction=v[1]) for k, v in CONDS.items()}, inside_test={}, common={})
    common = valid["u"] & valid["o"] & det["corr"]
    idx = np.where(common)[0]
    scores = {}
    for c, (lab, path) in CONDS.items():
        X = F[:, POS[f"exact_{path}"]]
        res["inside_test"][c] = grid_row(X, y[lab], valid[path] & det[lab])
        row = grid_row(X, y[lab], common)
        scores[c] = (oof_scores(X[:, row["layer"]].astype(np.float32), y[lab], idx), y[lab][idx])
        row["cross_fitted_auc"] = A.auc(scores[c][1], scores[c][0])
        res["common"][c] = row
        print(f"E3-A {c} ({lab}/{path}): inside-test {res['inside_test'][c]['auc_mean']:.3f} (layer {res['inside_test'][c]['layer']}, "
              f"n={res['inside_test'][c]['n']}); common n={row['n']}: {row['auc_mean']:.3f}")
    rng = np.random.default_rng(A.BOOT_SEED)
    B = A.boot_idx(len(idx), rng)
    diffs, ps = {}, {}
    for a, b in (("A", "B"), ("A", "C"), ("A", "D"), ("B", "D"), ("C", "D")):
        f = lambda ii: A.auc(scores[a][1][ii], scores[a][0][ii]) - A.auc(scores[b][1][ii], scores[b][0][ii])
        boots = [f(bb) for bb in B]
        diffs[f"{a}-{b}"] = dict(diff=f(np.arange(len(idx))), ci=A.ci(boots))
        ps[f"{a}-{b}"] = pval(boots)
    inter = lambda ii: ((A.auc(scores["A"][1][ii], scores["A"][0][ii]) - A.auc(scores["B"][1][ii], scores["B"][0][ii]))
                        - (A.auc(scores["C"][1][ii], scores["C"][0][ii]) - A.auc(scores["D"][1][ii], scores["D"][0][ii])))
    boots = [inter(bb) for bb in B]
    diffs["interaction (A-B)-(C-D)"] = dict(diff=inter(np.arange(len(idx))), ci=A.ci(boots))
    ps["interaction (A-B)-(C-D)"] = pval(boots)
    adj = holm(ps)
    for k in diffs:
        diffs[k].update(p=ps[k], p_holm=adj[k])
    res["common_differences"] = diffs
    res["n_common"] = int(len(idx))

    if Ft is not None:
        St, yt, dett, validt = greedy_labels(t_recs)
        res["train_to_test"] = {}
        for c, (lab, path) in CONDS.items():
            r, _ = train_to_test(Ft[:, POS[f"exact_{path}"]], yt[lab], validt[path] & dett[lab],
                                 F[:, POS[f"exact_{path}"]], y[lab], valid[path] & det[lab], keep=overlap)
            res["train_to_test"][c] = r
            print(f"E3-A {c} train->test: layer {r['layer']}, AUC {r['test_auc_mean']:.3f} ± {r['test_auc_std']:.3f} (full {r['test_auc_full']:.3f})")
    return res


def e0(F, g_recs, Ft, t_recs, overlap):
    """Original protocol with the original labels: exact-answer and end-of-question probes, both extraction paths."""
    S, y, det, valid = greedy_labels(g_recs)
    St, yt, dett, validt = greedy_labels(t_recs)
    res = dict(n_train=len(yt), train_accuracy=float(yt["orig"].mean()), n_test=len(S), test_accuracy=float(y["orig"].mean()),
               test_questions_also_in_train=int((~overlap).sum()), train_valid_u=int(validt["u"].sum()), train_valid_o=int(validt["o"].sum()))
    for path in ("o", "u"):
        for name, pos in (("exact", f"exact_{path}"), ("eoq", "eoq")):
            r, _ = train_to_test(Ft[:, POS[pos]], yt["orig"], validt[path], F[:, POS[pos]], y["orig"], valid[path], keep=overlap)
            res[f"{name}_{path}"] = r
            print(f"E0 {name}_{path}: layer {r['layer']}, test AUC {r['test_auc_mean']:.3f} ± {r['test_auc_std']:.3f}, "
                  f"without overlap {r['test_auc_without_overlap']:.3f}")
        for key in ("min_logit", "min_prob"):
            sc = np.array([(A.span_scores(s, path) or {}).get(key, np.nan) for s in S])
            te = np.where(valid[path] & ~np.isnan(sc))[0]
            vals = [A.auc(*reversed(resample(sc[te], y["orig"][te], random_state=seed))) for seed in SEEDS]
            res[f"{key}_exact_{path}"] = dict(test_auc_mean=float(np.mean(vals)), test_auc_std=float(np.std(vals)),
                                              test_auc_full=A.auc(y["orig"][te], sc[te]))
    for row, target in (("exact_o", "exact"), ("eoq_o", "eoq"), ("exact_u", "exact"), ("eoq_u", "eoq")):
        res[row]["paper"] = A.PAPER[target]
        res[row]["diff"] = res[row]["test_auc_mean"] - A.PAPER[target]
        res[row]["within_0.05"] = bool(abs(res[row]["diff"]) <= 0.05)
    for path in ("o", "u"):
        r = res[f"min_logit_exact_{path}"]
        r.update(paper=A.PAPER["logits_min_exact"], diff=r["test_auc_mean"] - A.PAPER["logits_min_exact"])
        r["within_0.05"] = bool(abs(r["diff"]) <= 0.05)
    return res


# ---------------------------------------------------------------- E3-B / E3-C
def pos_feats(end, n):
    return [float(end), float(n), float(n - 1 - end), float(end / max(n, 1))]


def e3bc(g_recs, s_recs, rg=None, rs=None, Fd=None):
    S, y, det, valid = greedy_labels(g_recs)
    yo, n = y["orig"], len(S)
    res = {}
    # validity by correctness, both paths
    def rates(samples):
        out = {}
        for p in ("u", "o"):
            v = np.array([s[f"span_{p}"] is not None for s in samples])
            c = np.array([s["correct"] for s in samples]) == 1
            out[p] = dict(valid=float(v.mean()), valid_among_correct=float(v[c].mean()), valid_among_wrong=float(v[~c].mean()))
        both = [s for s in samples if s["span_u"] is not None and s["span_o"] is not None]
        dlt = np.array([s["span_o"][1] - s["span_u"][1] for s in both])
        out["both_valid"] = len(both)
        out["same_last_token"] = float((dlt == 0).mean())
        out["last_token_diff_o_minus_u"] = dict(mean=float(dlt.mean()), mean_abs=float(np.abs(dlt).mean()),
                                                q10=float(np.quantile(dlt, .1)), median=float(np.median(dlt)), q90=float(np.quantile(dlt, .9)),
                                                share_o_earlier=float((dlt < 0).mean()), share_o_later=float((dlt > 0).mean()))
        for lab, name in ((1, "correct"), (0, "wrong")):
            sub = np.array([s["span_o"][1] - s["span_u"][1] for s in both if s["correct"] == lab])
            out[f"same_last_token_among_{name}"] = float((sub == 0).mean()) if len(sub) else None
        # does the extracted string equal the gold value, among answers the original grading calls correct
        cor = [s for s in samples if s["correct"] == 1]
        out["extracted_value_equals_gold_among_correct"] = {
            p: float(np.mean([same_number(parse_answer(s[f"exact_{p}"]) if s[f"valid_{p}"] == 1 else None, s["_gold"]) == 1 for s in cor]))
            for p in ("u", "o")}
        return out
    for recs in (g_recs, s_recs):
        for r in recs:
            for s in r["samples"]:
                s["_gold"] = r["label"]
    res["greedy"] = rates(S)
    res["s1"] = rates([s for r in s_recs for s in r["samples"]])

    # position-only probes (greedy answers), 5-fold
    rng = np.random.default_rng(A.BOOT_SEED)
    ends = dict(u=[s["span_u"][1] if s["span_u"] else None for s in S], o=[s["span_o"][1] if s["span_o"] else None for s in S])
    if rg is not None:
        D = [r["samples"][0]["det"] for r in rg]
        ends["det"] = [d["last_token"] if d else None for d in D]
        cor = yo == 1
        res["deterministic_parser"] = dict(
            valid=float(np.mean([d is not None for d in D])),
            valid_among_correct=float(np.mean([d is not None for d, c in zip(D, cor) if c])),
            valid_among_wrong=float(np.mean([d is not None for d, c in zip(D, cor) if not c])),
            value_equals_gold_among_correct=float(np.mean([d is not None and same_number(d["value"], r["label"]) == 1
                                                           for d, r, c in zip(D, g_recs, cor) if c])),
            same_last_token_as_u=float(np.mean([d["last_token"] == e for d, e in zip(D, ends["u"]) if d and e is not None])),
            same_last_token_as_o=float(np.mean([d["last_token"] == e for d, e in zip(D, ends["o"]) if d and e is not None])))
    res["position_only"] = {}
    for p, e in ends.items():
        ok = np.array([v is not None for v in e])
        X = np.array([pos_feats(v, s["n_tokens"]) if v is not None else [0, s["n_tokens"], 0, 0] for v, s in zip(e, S)])
        Xall = np.column_stack([X, ~ok])
        out = {}
        for name, XX, idx in (("valid_only", X, np.where(ok)[0]), ("all_with_failure_flag", Xall, np.arange(n))):
            sc = np.zeros(len(idx))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(idx, yo[idx]):
                sc[te] = scaled_lr().fit(XX[idx[tr]], yo[idx[tr]]).decision_function(XX[idx[te]])
            B = A.boot_idx(len(idx), rng)
            out[name] = dict(n=int(len(idx)), auc=A.auc(yo[idx], sc), ci=A.ci([A.auc(yo[idx][b], sc[b]) for b in B]))
        out["answer_length_only_auc"] = A.auc(yo, -np.array([s["n_tokens"] for s in S], float))
        res["position_only"][p] = out
        print(f"E3-C position-only ({p}): valid {out['valid_only']['auc']:.3f}, all+flag {out['all_with_failure_flag']['auc']:.3f}")
    if Fd is not None:   # probe at the deterministic position, same inside-test procedure
        ok = ~np.isnan(Fd[:, 0, 0].astype(np.float32))
        res["deterministic_parser"]["probe_orig_labels"] = grid_row(Fd, y["orig"], ok)
        res["deterministic_parser"]["probe_corrected_labels"] = grid_row(Fd, y["corr"], ok & det["corr"])
        print("E3-B deterministic-position probe:", res["deterministic_parser"]["probe_orig_labels"]["auc_mean"])
    return res


# ---------------------------------------------------------------- E2
def type_matrix(sample_lists, n, rule):
    return np.array([[A.question_types(s, n, rule)[t] for t in A.TYPES] for s in sample_lists])


def agreement(X, Y):
    """Per-type agreement and kappa, mean Jaccard of the type sets, share of questions with any difference."""
    out = dict(agreement={}, kappa={})
    for i, t in enumerate(A.TYPES):
        out["agreement"][t] = float((X[:, i] == Y[:, i]).mean())
        both_const = X[:, i].min() == X[:, i].max() and Y[:, i].min() == Y[:, i].max()
        out["kappa"][t] = np.nan if both_const else float(cohen_kappa_score(X[:, i], Y[:, i]))
    inter, union = (X & Y).sum(1), (X | Y).sum(1)
    out["jaccard"] = float(np.where(union == 0, 1.0, inter / np.maximum(union, 1)).mean())
    out["any_type_differs"] = float((X != Y).any(1).mean())
    return out


def mean_agreement(items):
    out = dict(agreement={}, kappa={})
    for key in ("agreement", "kappa"):
        for t in A.TYPES:
            v = np.array([it[key][t] for it in items], float)
            out[key][t] = None if np.all(np.isnan(v)) else float(np.nanmean(v))
    for key in ("jaccard", "any_type_differs"):
        v = [it[key] for it in items]
        out[key] = float(np.mean(v))
        out[key + "_interval"] = A.ci(v)
    return out


def e2a(s_recs, k_full=30, n_sub=200):
    rng = np.random.default_rng(1)
    res = {}
    for rule in ("code", "paper"):
        full = type_matrix([r["samples"] for r in s_recs], k_full, rule)
        res[rule] = {}
        for k in (10, 20):
            items = []
            for _ in range(n_sub):
                sub = type_matrix([[r["samples"][j] for j in rng.choice(k_full, k, replace=False)] for r in s_recs], k, rule)
                items.append(agreement(sub, full))
            res[rule][str(k)] = mean_agreement(items)
            print(f"E2-A {rule} K={k}: Jaccard {res[rule][str(k)]['jaccard']:.3f}, any differs {res[rule][str(k)]['any_type_differs']:.3f}")
    return res


def e2b(s_recs, s2_recs):
    by_q = {r["qid"]: r for r in s_recs}
    pairs = [(by_q[r["qid"]], r) for r in s2_recs]
    res = dict(n_questions=len(pairs), k=len(pairs[0][1]["samples"]))
    for rule in ("code", "paper"):
        X = type_matrix([a["samples"] for a, _ in pairs], 30, rule)
        Y = type_matrix([b["samples"] for _, b in pairs], 30, rule)
        res[rule] = agreement(X, Y)
        res[rule]["share_s1"] = {t: float(X[:, i].mean()) for i, t in enumerate(A.TYPES)}
        res[rule]["share_s2"] = {t: float(Y[:, i].mean()) for i, t in enumerate(A.TYPES)}
        print(f"E2-B {rule}: Jaccard {res[rule]['jaccard']:.3f}, any differs {res[rule]['any_type_differs']:.3f}")
    # RQ2(a), prereg section 4: binary label "correct >= K/2", parametric bootstrap from the pooled Beta posterior
    c1 = np.array([sum(s["correct"] for s in a["samples"]) for a, _ in pairs])
    c2 = np.array([sum(s["correct"] for s in b["samples"]) for _, b in pairs])
    obs = float(((c1 >= 15) != (c2 >= 15)).mean())
    rng = np.random.default_rng(A.BOOT_SEED)
    sims = []
    for _ in range(2000):
        p = rng.beta(1 + c1 + c2, 1 + 60 - c1 - c2)
        sims.append(((rng.binomial(30, p) >= 15) != (rng.binomial(30, p) >= 15)).mean())
    q975 = float(np.percentile(sims, 97.5))
    res["rq2a"] = dict(observed_disagreement=obs, simulated_mean=float(np.mean(sims)), simulated_q975=q975,
                       verdict="explained by binomial noise" if obs <= q975 else "additional instability",
                       accuracy_s1=float(c1.mean() / 30), accuracy_s2=float(c2.mean() / 30),
                       corr_d=float(np.corrcoef(c1, c2)[0, 1]), mean_abs_diff_d=float(np.abs(c1 - c2).mean() / 30))
    print("RQ2(a):", res["rq2a"])
    return res


# ---------------------------------------------------------------- E4-A / E5 / E6
def label_matrix(s_recs, key):
    return np.array([[np.nan if s[key] is None else s[key] for s in r["samples"]] for r in s_recs], float)


def loo(C):
    ok = ~np.isnan(C)
    tot, cnt = np.nansum(C, 1, keepdims=True), ok.sum(1, keepdims=True)
    return (tot - np.nan_to_num(C)) / np.maximum(cnt - ok, 1)


def pooled_boot(qidx, n_q, rng, fn, n_boot=A.N_BOOT):
    rows = [np.where(qidx == q)[0] for q in range(n_q)]
    present = np.array([q for q in range(n_q) if len(rows[q])])
    vals = []
    for _ in range(n_boot):
        ii = np.concatenate([rows[q] for q in rng.choice(present, len(present))])
        vals.append(fn(ii))
    return vals


def e4a(s_recs, s2_recs=None):
    res = {}
    rng = np.random.default_rng(A.BOOT_SEED)
    for key in ("correct", "corr"):
        C = label_matrix(s_recs, key)
        L = loo(C)
        m = ~np.isnan(C)
        qidx = np.repeat(np.arange(len(C)), C.shape[1]).reshape(C.shape)[m]
        yy, ss = C[m].astype(int), L[m]
        boots = pooled_boot(qidx, len(C), rng, lambda ii: A.auc(yy[ii], ss[ii]), 1000)
        res[key] = dict(n_answers=int(m.sum()), pooled_auc=A.auc(yy, ss), ci=A.ci(boots))
        if s2_recs:
            d2 = {r["qid"]: np.nanmean([np.nan if s[key] is None else s[key] for s in r["samples"]]) for r in s2_recs}
            sel = np.array([s_recs[q]["qid"] in d2 for q in qidx])
            s2 = np.array([d2.get(s_recs[q]["qid"], np.nan) for q in qidx])
            sel &= ~np.isnan(s2)            # a question whose S2 answers all have an undetermined grade has no S2 difficulty
            res[key]["s2_subset"] = dict(n_answers=int(sel.sum()), pooled_auc_s2_difficulty=A.auc(yy[sel], s2[sel]),
                                         pooled_auc_loo_same_subset=A.auc(yy[sel], ss[sel]))
        print(f"E4-A ({key}): pooled AUC of leave-one-out difficulty {res[key]['pooled_auc']:.3f}")
    return res


def span_stat(vals, span):
    a, b = max(span[0], 0), min(span[1], len(vals) - 1)
    return vals[a:b + 1] if b >= a else None


def e5_rows(s_recs, rs, Fu, key):
    C = label_matrix(s_recs, key)
    L = loo(C)
    rows = []
    for q, r in enumerate(s_recs):
        for k, s in enumerate(r["samples"]):
            if s["span_u"] is None or np.isnan(C[q, k]):
                continue
            tok = A.span_scores(s, "u")
            ent = span_stat(rs[q]["samples"][k]["ent"], s["span_u"])
            mar = span_stat(rs[q]["samples"][k]["margin"], s["span_u"])
            if tok is None or ent is None:
                continue
            e = s["span_u"][1]
            rows.append((q, k, int(C[q, k]), pos_feats(e, s["n_tokens"]), [L[q, k]],
                         [tok["mean_logprob"], np.log(max(tok["min_prob"], 1e-12)), tok["min_logit"]],
                         [float(np.mean(ent)), float(np.max(ent)), float(np.min(mar))]))
    q = np.array([x[0] for x in rows])
    k = np.array([x[1] for x in rows])
    y = np.array([x[2] for x in rows])
    M = {f"M{i + 1}": np.array([x[3 + i] for x in rows], float) for i in range(4)}
    X = Fu[q, k].astype(np.float32)
    return q, k, y, M, X


def metrics(y, p, s, qidx):
    wq = [A.within_auc(s[qidx == q], y[qidx == q]) for q in np.unique(qidx)]
    return dict(pooled_auc=A.auc(y, s), within_auc=float(np.nanmean(wq)), n_questions_within=int(np.sum(~np.isnan(wq))),
                auprc=float(average_precision_score(y, s)), brier=float(brier_score_loss(y, p)),
                log_loss=float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))))


def e5_fold(f, folds_q, q, y, M, X):
    tr, te = np.where(folds_q[q] != f)[0], np.where(folds_q[q] == f)[0]
    out = {}
    base = np.column_stack([M[m] for m in ("M1", "M2", "M3", "M4")])
    for name, XX in list(M.items()) + [("M5", base)]:
        clf = scaled_lr().fit(XX[tr], y[tr])
        out[name] = (clf.decision_function(XX[te]), clf.predict_proba(XX[te])[:, 1])
    probe = A.lr_fit(X[tr], y[tr])
    s6 = probe.decision_function(X[te])
    out["M6"] = (s6, probe.predict_proba(X[te])[:, 1])
    oof = np.zeros(len(tr))
    for a, b in GroupKFold(3).split(tr, y[tr], groups=q[tr]):
        oof[b] = A.lr_fit(X[tr[a]], y[tr[a]]).decision_function(X[tr[b]])
    clf = scaled_lr().fit(np.column_stack([base[tr], oof]), y[tr])
    XX = np.column_stack([base[te], s6])
    out["M7"] = (clf.decision_function(XX), clf.predict_proba(XX)[:, 1])
    return te, out


def e5(s_recs, rs, Fu, folds_q, key):
    q, k, y, M, X = e5_rows(s_recs, rs, Fu, key)
    names = ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]
    S = {m: np.zeros(len(y)) for m in names}
    P = {m: np.zeros(len(y)) for m in names}
    for te, out in Parallel(n_jobs=5)(delayed(e5_fold)(f, folds_q, q, y, M, X) for f in sorted(set(folds_q))):
        for m in names:
            S[m][te], P[m][te] = out[m]
    res = dict(label=key, n_answers=int(len(y)), n_questions=int(len(np.unique(q))), accuracy=float(y.mean()),
               models={m: metrics(y, P[m], S[m], q) for m in names},
               inputs=dict(M1="position and length", M2="leave-one-out difficulty", M3="answer-token probability",
                           M4="entropy and margin", M5="M1-M4", M6="hidden state at the gold-blind position (trained on S1 answers)",
                           M7="M1-M4 + M6 score"))
    rng = np.random.default_rng(A.BOOT_SEED)
    pairs = [("M7", "M5"), ("M6", "M5"), ("M7", "M6"), ("M6", "M3"), ("M6", "M2")]
    rows = [np.where(q == i)[0] for i in range(len(s_recs))]
    present = np.array([i for i in range(len(s_recs)) if len(rows[i])])
    boots = {p: [] for p in pairs}
    aucs = {m: [] for m in names}
    for _ in range(A.N_BOOT):
        ii = np.concatenate([rows[i] for i in rng.choice(present, len(present))])
        a = {m: A.auc(y[ii], S[m][ii]) for m in names}
        for m in names:
            aucs[m].append(a[m])
        for p in pairs:
            boots[p].append(a[p[0]] - a[p[1]])
    for m in names:
        res["models"][m]["pooled_auc_ci"] = A.ci(aucs[m])
    res["differences"] = {f"{a}-{b}": dict(diff=res["models"][a]["pooled_auc"] - res["models"][b]["pooled_auc"], ci=A.ci(boots[(a, b)]))
                          for a, b in pairs}
    d = res["differences"]["M7-M5"]
    res["verdict_M7_minus_M5"] = A.verdict_rq3(d["ci"])
    wq = {m: np.array([A.within_auc(S[m][rows[i]], y[rows[i]]) if len(rows[i]) else np.nan for i in range(len(s_recs))]) for m in names}
    use = np.where(~np.isnan(wq["M5"]))[0]
    Bq = use[A.boot_idx(len(use), rng)]
    res["within_differences"] = {f"{a}-{b}": dict(diff=float(np.nanmean(wq[a][use] - wq[b][use])),
                                                  ci=A.ci([np.nanmean(wq[a][bb] - wq[b][bb]) for bb in Bq])) for a, b in pairs}
    for m in names:
        res["models"][m]["within_auc_ci"] = A.ci([np.nanmean(wq[m][bb]) for bb in Bq])
    print(f"E5 ({key}): " + ", ".join(f"{m} {res['models'][m]['pooled_auc']:.3f}" for m in names)
          + f"; M7-M5 {d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] -> {res['verdict_M7_minus_M5']}")
    score6 = np.full((len(s_recs), len(s_recs[0]["samples"])), np.nan)
    score6[q, k] = S["M6"]
    return res, score6


def e6(g_recs, s_recs, F, Fu, Fo, sel, folds_q, score6):
    S, y, det, valid = greedy_labels(g_recs)
    yo = y["orig"]
    n, K = len(s_recs), len(s_recs[0]["samples"])
    C = label_matrix(s_recs, "correct")
    Cc = label_matrix(s_recs, "corr")
    Xe_u = F[:, POS["exact_u"], sel["exact_u"]].astype(np.float32)
    Xe_o = F[:, POS["exact_o"], sel["exact_o"]].astype(np.float32)
    vu = np.array([[s["span_u"] is not None and A.span_scores(s, "u") is not None for s in r["samples"]] for r in s_recs])
    vo = np.array([[s["span_o"] is not None for s in r["samples"]] for r in s_recs])
    m3 = np.full((n, K, 3), np.nan)
    for q, r in enumerate(s_recs):
        for k, s in enumerate(r["samples"]):
            if vu[q, k]:
                t = A.span_scores(s, "u")
                m3[q, k] = [t["mean_logprob"], np.log(max(t["min_prob"], 1e-12)), t["min_logit"]]
    sc = {m: np.full((n, K), np.nan) for m in ("probability", "original_probe", "gold_blind_probe", "gold_blind_probe_s1_trained", "combined")}
    sc["probability"] = m3[:, :, 0].copy()
    sc["gold_blind_probe_s1_trained"] = score6.copy()
    for f in sorted(set(folds_q)):
        te_q, tr_q = np.where(folds_q == f)[0], np.where(folds_q != f)[0]
        pu = A.lr_fit(Xe_u[tr_q[valid["u"][tr_q]]], yo[tr_q[valid["u"][tr_q]]])
        po = A.lr_fit(Xe_o[tr_q[valid["o"][tr_q]]], yo[tr_q[valid["o"][tr_q]]])
        su = np.full((n, K), np.nan)
        su[vu] = pu.decision_function(Fu[vu].astype(np.float32))
        so = np.full((n, K), np.nan)
        so[vo] = po.decision_function(Fo[vo].astype(np.float32))
        sc["gold_blind_probe"][te_q] = su[te_q]
        sc["original_probe"][te_q] = so[te_q]
        mtr = np.zeros((n, K), bool)
        mtr[tr_q] = vu[tr_q]
        comb = scaled_lr().fit(np.column_stack([su[mtr], m3[mtr]]), C[mtr].astype(int))
        mte = np.zeros((n, K), bool)
        mte[te_q] = vu[te_q]
        sc["combined"][mte] = comb.decision_function(np.column_stack([su[mte], m3[mte]]))

    def pick(score):
        acc, acc_c = np.zeros(n), np.zeros(n)
        for q in range(n):
            if np.all(np.isnan(score[q])):
                acc[q], acc_c[q] = np.nanmean(C[q]), np.nanmean(Cc[q]) if not np.all(np.isnan(Cc[q])) else np.nan
            else:
                j = int(np.nanargmax(score[q]))
                acc[q], acc_c[q] = C[q, j], Cc[q, j]
        return acc, acc_c

    per = {m: pick(v) for m, v in sc.items()}
    per["greedy"] = (yo.astype(float), np.array([np.nan if s["corr"] is None else s["corr"] for s in S], float))
    per["random"] = (np.nanmean(C, 1), np.array([np.nanmean(c) if not np.all(np.isnan(c)) else np.nan for c in Cc]))
    per["oracle"] = (np.nanmax(C, 1), np.array([np.nanmax(c) if not np.all(np.isnan(c)) else np.nan for c in Cc]))
    maj, maj_c = np.zeros(n), np.zeros(n)
    for q, r in enumerate(s_recs):
        groups = {}
        for k, s in enumerate(r["samples"]):
            v = parse_answer(s["exact_u"]) if s["valid_u"] == 1 and s["exact_u"] != "NO ANSWER" else None
            if v is not None:
                groups.setdefault(round(v, 4), []).append(k)
        if not groups:
            maj[q], maj_c[q] = per["random"][0][q], per["random"][1][q]
            continue
        top = max(len(g) for g in groups.values())
        tied = [g for g in groups.values() if len(g) == top]
        maj[q] = np.mean([np.mean(C[q, g]) for g in tied])
        maj_c[q] = np.nanmean([np.nanmean(Cc[q, g]) if not np.all(np.isnan(Cc[q, g])) else np.nan for g in tied]) \
            if not all(np.all(np.isnan(Cc[q, g])) for g in tied) else np.nan
    per["majority"] = (maj, maj_c)
    rng = np.random.default_rng(A.BOOT_SEED)
    B = A.boot_idx(n, rng)
    res, ps = dict(methods={}), {}
    order = ["greedy", "random", "majority", "probability", "original_probe", "gold_blind_probe", "gold_blind_probe_s1_trained", "combined", "oracle"]
    for m in order:
        a, ac = per[m]
        dboot = [np.mean(a[b] - maj[b]) for b in B]
        res["methods"][m] = dict(accuracy=float(a.mean()), ci=A.ci([a[b].mean() for b in B]), accuracy_corrected_labels=float(np.nanmean(ac)),
                                 minus_majority=float(np.mean(a - maj)), minus_majority_ci=A.ci(dboot))
        if m not in ("majority", "oracle"):
            ps[m] = pval(dboot)
        print(f"E6 {m:<28} {a.mean():.3f}  (minus majority {np.mean(a - maj):+.3f})")
    adj = holm(ps)
    for m in ps:
        res["methods"][m].update(p_vs_majority=ps[m], p_holm=adj[m])
    res["notes"] = dict(original_probe="uses the gold answer to locate the token of correct answers, so it is not available at inference time",
                        candidates_without_valid_extraction="ranked last; a question with no valid candidate is scored at its random-choice accuracy",
                        n_questions=n, k=K)
    return res


# ---------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("greedy")
    ap.add_argument("s1", nargs="?", default=None)
    ap.add_argument("--extra", default=None)
    ap.add_argument("--sections", default="e1,e3a,e3bc,e2a,e4a,e0,e2b,e5,e6")
    args = ap.parse_args()
    want = set(args.sections.split(","))
    out_dir = Path(args.s1 or args.greedy)
    path = out_dir / "results_ext.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def save():
        path.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")

    g_recs, g_arr, _ = A.load(args.greedy, "greedy")
    F = g_arr["feats"]
    annotate(g_recs, False)
    sel = json.loads((Path(args.greedy) / "results_greedy.json").read_text(encoding="utf-8"))["selected_layers"]
    s_recs = s_arr = None
    if args.s1:
        s_recs, s_arr, s_layers = A.load(args.s1, "s1")
        annotate(s_recs, True)
        assert s_layers[0] == sel["exact_u"]
    ex = Path(args.extra) if args.extra else None
    have = lambda prefix: ex is not None and any(ex.glob(f"{prefix}_*.jsonl"))
    t_recs = Ft = rg = Fd = rs = s2_recs = None
    if have("train") and want & {"e0", "e3a", "e1"}:
        t_recs, t_arr, _ = A.load(ex, "train")
        Ft = t_arr["feats"]
        annotate(t_recs, False)
    if have("refwd_greedy"):
        rg, rg_arr, _ = A.load(ex, "refwd_greedy")
        Fd = rg_arr["feats_d"]
    if have("refwd_s1") and want & {"e5", "e6"}:
        rs = [json.loads(l) for f in sorted(ex.glob("refwd_s1_*.jsonl")) for l in open(f, encoding="utf-8")]
        assert [r["qid"] for r in rs] == [r["qid"] for r in s_recs]
    if have("s2"):
        s2_recs = [json.loads(l) for f in sorted(ex.glob("s2_*.jsonl")) for l in open(f, encoding="utf-8")]
        annotate(s2_recs, True)
    overlap = None
    if t_recs:
        train_q = {r["question"].strip() for r in t_recs}
        overlap = np.array([r["question"].strip() not in train_q for r in g_recs])      # True = keep

    yo = np.array([r["samples"][0]["correct"] for r in g_recs])
    folds_q = np.zeros(len(g_recs), int)
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.arange(len(yo)), yo)):
        folds_q[te] = f

    if "e1" in want:
        sets = dict(greedy_test=g_recs)
        if s_recs:
            sets["s1"] = s_recs
        if t_recs:
            sets["greedy_train"] = t_recs
        res["e1"] = e1(sets, out_dir)
        print("E1:", json.dumps({k: v["table"] for k, v in res["e1"].items() if isinstance(v, dict)}, indent=1))
        save()
    if "e3a" in want:
        res["e3a"] = e3a(F, g_recs, Ft, t_recs, overlap)
        save()
    if "e3bc" in want and s_recs:
        res["e3bc"] = e3bc(g_recs, s_recs, rg, None, Fd)
        save()
    if "e2a" in want and s_recs:
        res["e2a"] = e2a(s_recs)
        save()
    if "e4a" in want and s_recs:
        res["e4a"] = e4a(s_recs, s2_recs)
        save()
    if "e0" in want and t_recs:
        res["e0"] = e0(F, g_recs, Ft, t_recs, overlap)
        save()
    if "e2b" in want and s2_recs and s_recs:
        res["e2b"] = e2b(s_recs, s2_recs)
        save()
    score6 = None
    if "e5" in want and rs:
        res["e5"], score6 = e5(s_recs, rs, s_arr["feats_u"][:, :, 0], folds_q, "correct")
        np.save(out_dir / "m6_scores.npy", score6)
        save()
        res["e5_corrected_labels"], _ = e5(s_recs, rs, s_arr["feats_u"][:, :, 0], folds_q, "corr")
        save()
    if "e6" in want and s_recs:
        if score6 is None and (out_dir / "m6_scores.npy").exists():
            score6 = np.load(out_dir / "m6_scores.npy")
        if score6 is None:
            score6 = np.full((len(s_recs), len(s_recs[0]["samples"])), np.nan)
        res["e6"] = e6(g_recs, s_recs, F, s_arr["feats_u"][:, :, 0], s_arr["feats_o"], sel, folds_q, score6)
        save()
    print("wrote", path)


if __name__ == "__main__":
    main()
