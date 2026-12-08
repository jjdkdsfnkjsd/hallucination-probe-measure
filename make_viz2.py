#!/usr/bin/env python
"""ORGAD-AUDIT, checks on the exploratory pictures (amendment 6 addendum, item 8). CPU only. Exploratory.

  python make_viz2.py results/<greedy>/out results/<s1>/out results/<extra>/out

Same representation and the same coordinates as make_viz.py (last token of the first line, layer 14).
Writes figures/fig_viz2_*.png, figures/viz2_manifest.json and figures/viz2_q36_q7_answers.csv.

1. the PCA and UMAP coordinates coloured by truncation rate, accuracy, entropy and number of distinct answers
2. vectors with truncation rate and answer length regressed out (regression fitted on the training folds only):
   PCA and cosine-similarity heatmap before and after
3. questions 36 and 7: every sampled answer with both gradings; the same projection coloured by each grading
4. do the small clusters inside a question follow the answer string? (pair AUC and adjusted Rand index)
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import StratifiedKFold

import analyze as A
import analyze_ext as AX
import analyze_x as X
import analyze_bpr as B
import analyze_s2 as S2
import analyze_u as U
import make_viz as MV

FIG = MV.FIG
TAG = "exploratory"
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#9A9A9A"


def cos_groups(Vc, g):
    """Mean cosine similarity inside each group and from the group to all other questions."""
    Un = Vc / (np.linalg.norm(Vc, axis=1, keepdims=True) + 1e-12)
    S = Un @ Un.T
    out = {}
    for nm in MV.COL:
        m = g == nm
        if m.sum() < 2:
            continue
        inside = S[np.ix_(m, m)][~np.eye(m.sum(), dtype=bool)].mean()
        out[nm] = dict(n=int(m.sum()), within=float(inside), to_others=float(S[np.ix_(m, ~m)].mean()), difference=float(inside - S[np.ix_(m, ~m)].mean()))
    return out, S


def heat(ax, S, gh, acc, title, lim):
    order_names = ["B1", "B2", "D", "C1/C2", "E1/E2", "A", "no type"]
    idx = np.concatenate([np.where(gh == nm)[0][np.argsort(-acc[gh == nm])] for nm in order_names])
    im = ax.imshow(S[np.ix_(idx, idx)], cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    pos, ticks, labels = 0, [], []
    for nm in order_names:
        k = int((gh == nm).sum())
        if k:
            ax.axhline(pos - 0.5, c="black", lw=0.5); ax.axvline(pos - 0.5, c="black", lw=0.5)
            ticks.append(pos + k / 2); labels.append(f"{nm} ({k})")
            pos += k
    ax.set_xticks(ticks); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7)
    ax.set_title(title, fontsize=9, loc="left")
    return im


def main():
    gdir, sdir, ex = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    g_recs, s_recs = X.load_recs(gdir, "greedy"), X.load_recs(sdir, "s1")
    AX.annotate(g_recs, False)
    AX.annotate(s_recs, True)
    n = len(s_recs)
    Gr, Sr = U.load_reps(ex, 1, 14, n)
    ok = ~np.isnan(Sr[:, :, 0].astype(np.float32))
    V = np.array([Sr[q][ok[q]].astype(np.float32).mean(0) if ok[q].any() else np.full(U.H, np.nan) for q in range(n)])
    has = ~np.isnan(V[:, 0]) & ~np.isnan(Gr[:, 0])
    T = B.type_matrix(s_recs, "code", "correct")
    gh = MV.groups_of(T)[has]
    mu = V[has].mean(0)
    Vc = V[has] - mu
    _, Sv, Vt = np.linalg.svd(Vc, full_matrices=False)
    evr = Sv ** 2 / (Sv ** 2).sum()
    P = Vc @ Vt[:2].T
    st = [S2.stats(r["samples"], "correct") for r in s_recs]
    var = {"truncation rate (share of the 30 answers cut at 100 tokens)": np.array([np.mean([s["hit_max"] for s in r["samples"]]) for r in s_recs])[has],
           "accuracy (share of the 30 answers graded correct, original grading)": np.array([s["accuracy"] for s in st])[has],
           "entropy of the answer distribution": np.array([s["entropy"] for s in st])[has],
           "number of distinct answers": np.array([s["n_distinct"] for s in st], float)[has]}
    length = np.array([np.mean([s["n_tokens"] for s in r["samples"]]) for r in s_recs])[has]
    man = dict(representation="last token of the first line, layer 14, MLP output; question vector = mean over its 30 sampled answers",
               label=TAG, n_questions=int(has.sum()), note="pictures and descriptive numbers only; no claim about the presence or absence of type clusters rests on them")

    # ---- 1. same coordinates, continuous colour
    import umap
    Gc = Gr[has] - mu
    emb = umap.UMAP(n_neighbors=20, min_dist=0.2, metric="cosine", random_state=0).fit_transform(np.vstack([Vc, Gc]))[:len(Vc)]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.6), dpi=150)
    man["coordinates_vs_variables"] = {}
    for j, (name, v) in enumerate(var.items()):
        for i, (C, cname) in enumerate(((P, "PCA"), (emb, "UMAP"))):
            ax = axes[i, j]
            o = np.argsort(v)
            sc = ax.scatter(C[o, 0], C[o, 1], c=v[o], cmap="viridis", s=13, edgecolors="white", linewidths=0.25)
            cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02); cb.ax.tick_params(labelsize=7)
            r1, r2 = spearmanr(C[:, 0], v)[0], spearmanr(C[:, 1], v)[0]
            ax.set_title(f"{cname}: {name}\nSpearman with axis 1 {r1:+.2f}, axis 2 {r2:+.2f}" + ("" if i == 0 else " (UMAP axes have no fixed meaning)"), fontsize=8, loc="left")
            MV.clean(ax)
            man["coordinates_vs_variables"].setdefault(name, {})[cname] = dict(spearman_axis1=float(r1), spearman_axis2=float(r2))
    # how much of each variable the leading components carry (in-sample, descriptive)
    for name, v in var.items():
        Z = np.column_stack([np.ones(len(P)), Vc @ Vt[:10].T])
        r2 = 1 - ((v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]) ** 2).sum() / ((v - v.mean()) ** 2).sum()
        man["coordinates_vs_variables"][name]["r2_from_first_10_pcs_in_sample"] = float(r2)
    fig.suptitle(f"Same coordinates as fig_viz_pca_types / fig_viz_umap_types, coloured by four question-level variables ({TAG}). "
                 f"PC1 {evr[0]:.1%}, PC2 {evr[1]:.1%} of variance", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "fig_viz2_continuous.png"); plt.close(fig)

    # ---- 2. regress out truncation rate and answer length, coefficients from the training folds only
    trunc = list(var.values())[0]
    acc = list(var.values())[1]
    yo = np.array([r["samples"][0]["correct"] for r in g_recs])
    folds = np.zeros(n, int)
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.arange(n), yo)):
        folds[te] = f
    fh = folds[has]
    Z = np.column_stack([np.ones(len(Vc)), trunc, length])
    Rv = np.zeros_like(Vc)
    for f in range(5):
        tr, te = fh != f, fh == f
        beta = np.linalg.lstsq(Z[tr], V[has][tr], rcond=None)[0]
        Rv[te] = V[has][te] - Z[te] @ beta
    Rc = Rv - Rv.mean(0)
    _, Sv2, Vt2 = np.linalg.svd(Rc, full_matrices=False)
    evr2 = Sv2 ** 2 / (Sv2 ** 2).sum()
    P2 = Rc @ Vt2[:2].T
    before, S_b = cos_groups(Vc, gh)
    after, S_a = cos_groups(Rc, gh)
    typed = (gh != "no type").astype(int)
    man["residualised"] = dict(
        covariates=["truncation rate", "mean answer length in tokens"], fit="ordinary least squares per dimension, coefficients from the four training folds, residual taken on the held-out fold",
        caveat="truncation and length are themselves behaviour of the model on the question and correlate with accuracy and type; removing them can remove "
               "behaviour-related information too, so a structure that disappears is not shown to be an artefact, and a linear fit leaves non-linear dependence in place",
        explained_variance_before=[float(e) for e in evr[:2]], explained_variance_after=[float(e) for e in evr2[:2]],
        variance_removed_share=float(1 - (Rc ** 2).sum() / (Vc ** 2).sum()),
        pc1_spearman_before={k: float(spearmanr(P[:, 0], v)[0]) for k, v in var.items()},
        pc1_spearman_after={k: float(spearmanr(P2[:, 0], v)[0]) for k, v in var.items()},
        pc2_spearman_after={k: float(spearmanr(P2[:, 1], v)[0]) for k, v in var.items()},
        auc_typed_vs_no_type_by_pc1=dict(before=float(max(A.auc(typed, P[:, 0]), A.auc(typed, -P[:, 0]))), after=float(max(A.auc(typed, P2[:, 0]), A.auc(typed, -P2[:, 0])))),
        cosine_within_minus_to_others=dict(before=before, after=after))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    MV.scatter_types(axes[0], P, gh, f"Before: PCA of question vectors ({TAG})\nPC1 {evr[0]:.1%}, PC2 {evr[1]:.1%}")
    axes[0].legend(frameon=False, fontsize=7.5)
    MV.scatter_types(axes[1], P2, gh, f"After regressing out truncation rate and answer length (training-fold coefficients)\nPC1 {evr2[0]:.1%}, PC2 {evr2[1]:.1%}; "
                                      f"{man['residualised']['variance_removed_share']:.1%} of the variance removed")
    fig.text(0.01, 0.005, "Residualising can also remove behaviour-related information: truncation and length are part of how the model answers.", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(FIG / "fig_viz2_residual_pca.png"); plt.close(fig)
    lim = float(np.percentile(np.abs(S_b[~np.eye(len(S_b), dtype=bool)]), 99))
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8), dpi=150)
    heat(axes[0], S_b, gh, acc, f"Before: cosine similarity between question vectors ({TAG})", lim)
    im = heat(axes[1], S_a, gh, acc, "After regressing out truncation rate and answer length (same colour scale)", lim)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02); cb.set_label("cosine similarity", fontsize=8); cb.ax.tick_params(labelsize=7)
    fig.savefig(FIG / "fig_viz2_residual_heatmap.png", bbox_inches="tight"); plt.close(fig)

    # ---- 3. questions 36 and 7: every answer with both gradings, and the projection coloured by each grading
    rows, man["single_questions"] = [], {}
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=150)
    markers = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h"]
    for row, qid in enumerate((36, 7)):
        q = next(i for i, r in enumerate(s_recs) if r["qid"] == qid)
        r = s_recs[q]
        S = r["samples"]
        gold = r["label"]
        strs_all = [str(s["exact_u"]).strip() for s in S]
        flagged = 0
        for k, s in enumerate(S):
            val = AX.parse_answer(s["exact_u"]) if s["exact_u"] is not None else None
            differs = bool(s["correct"]) and (val is None or abs(val - gold) > 1e-6)
            flagged += differs
            rows.append(dict(qid=qid, sample=k, question=r["question"], gold=gold, original_label=int(s["correct"]),
                             corrected_label="undetermined" if s["corr"] is None else int(s["corr"]), extracted=s["exact_u"], extracted_value=val,
                             extraction_valid=int(bool(s["valid_u"])), cut_at_max_tokens=int(bool(s["hit_max"])),
                             graded_correct_but_extracted_value_differs_from_gold=int(differs), answer_text=s["text"]))
        cc = Counter((int(s["correct"]), "u" if s["corr"] is None else int(s["corr"])) for s in S)
        man["single_questions"][str(qid)] = dict(gold=gold, question=r["question"], original_correct=int(sum(s["correct"] for s in S)),
                                                 corrected_correct=int(sum(s["corr"] == 1 for s in S)), corrected_undetermined=int(sum(s["corr"] is None for s in S)),
                                                 original_by_corrected={f"orig{a}_corr{b}": c for (a, b), c in sorted(cc.items(), key=str)},
                                                 graded_correct_but_extracted_value_differs_from_gold=int(flagged))
        okq = ok[q]
        Aq = Sr[q][okq].astype(np.float32)
        c0 = Aq.mean(0)
        _, sv, vt = np.linalg.svd(Aq - c0, full_matrices=False)
        Pq = (Aq - c0) @ vt[:2].T
        Sq = [s for s, o in zip(S, okq) if o]
        strs = [str(s["exact_u"]).strip()[:18] for s in Sq]
        top = [k for k, _ in Counter(strs).most_common(len(markers) - 1)]
        for col, (key, title) in enumerate((("correct", "original grading (gold string occurs in the answer)"), ("corr", "corrected grading (final numeric answer equals gold)"))):
            ax = axes[row, col]
            for j, stg in enumerate(top + ["other"]):
                m = np.array([(x == stg) if stg != "other" else (x not in top) for x in strs])
                if not m.any():
                    continue
                cols = [GREY if s[key] is None else (BLUE if s[key] else ORANGE) for s, mm in zip(Sq, m) if mm]
                ax.scatter(Pq[m, 0], Pq[m, 1], marker=markers[j % len(markers)], s=42, c=cols, alpha=0.9, edgecolors="white", linewidths=0.4, label=f"{stg} ({int(m.sum())})")
            ev = sv[:2] ** 2 / (sv ** 2).sum()
            nc = sum(s[key] == 1 for s in Sq)
            ax.set_title(f"Question {qid}, gold {gold:g}: {title}\n{nc} of {len(Sq)} answers correct; same projection in both panels (PC1 {ev[0]:.0%}, PC2 {ev[1]:.0%})", fontsize=8.5, loc="left")
            if col == 1:
                ax.legend(frameon=False, fontsize=7, title="extracted answer string (count)", title_fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
            MV.clean(ax)
    fig.suptitle(f"Two questions, each answer coloured by the two gradings ({TAG}). Blue = correct, orange = wrong, grey = undetermined; marker = extracted string",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "fig_viz2_q36_q7_gradings.png"); plt.close(fig)
    with open(FIG / "viz2_q36_q7_answers.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # ---- 4. do clusters inside a question follow the answer string?
    def string_structure(rep_index, by):
        _, S_ = U.load_reps(ex, rep_index, 14, n) if rep_index != 1 else (None, Sr)
        aucs, aris, used = [], [], []
        for q in range(n):
            o = ~np.isnan(S_[q, :, 0].astype(np.float32))
            Sq = [s for s, oo in zip(s_recs[q]["samples"], o) if oo]
            if by == "string":
                lab = [str(s["exact_u"]).strip().lower() for s in Sq]
                keep = np.array([bool(s["valid_u"]) and s["exact_u"] != "NO ANSWER" for s in Sq])
            else:
                vals = [AX.parse_answer(s["exact_u"]) if s["valid_u"] == 1 and s["exact_u"] != "NO ANSWER" else None for s in Sq]
                lab = [None if v is None else round(v, 4) for v in vals]
                keep = np.array([v is not None for v in lab])
            if keep.sum() < 6:
                continue
            Aq = S_[q][o].astype(np.float32)[keep]
            lab = np.array([str(l) for l, k in zip(lab, keep) if k])
            cnt = Counter(lab)
            if len(cnt) < 2 or max(cnt.values()) < 2:
                continue
            Aq = Aq - Aq.mean(0)
            Un = Aq / (np.linalg.norm(Aq, axis=1, keepdims=True) + 1e-12)
            D = 1 - Un @ Un.T
            iu = np.triu_indices(len(lab), 1)
            same = (lab[:, None] == lab[None, :])[iu]
            if same.min() == same.max():
                continue
            aucs.append(A.auc(same.astype(int), -D[iu]))
            cl = AgglomerativeClustering(n_clusters=len(cnt), metric="precomputed", linkage="average").fit_predict(np.clip(D, 0, None))
            aris.append(adjusted_rand_score(lab, cl))
            used.append(q)
        rng = np.random.default_rng(A.BOOT_SEED)
        a, r_ = np.array(aucs), np.array(aris)
        bi = rng.integers(0, len(a), (2000, len(a)))
        return dict(n_questions=len(a), pair_auc_mean=float(a.mean()), pair_auc_ci=A.ci(a[bi].mean(1)), share_of_questions_with_pair_auc_above_half=float((a > 0.5).mean()),
                    adjusted_rand_mean=float(r_.mean()), adjusted_rand_ci=A.ci(r_[bi].mean(1)), adjusted_rand_median=float(np.median(r_)))
    man["clusters_vs_answer_string"] = dict(
        definition="inside a question (vectors centred on the question mean): pair AUC = probability that a pair of answers with the same label is closer in cosine "
                   "distance than a pair with different labels; adjusted Rand index of average-linkage clustering cut at the number of distinct labels. "
                   "Questions need at least 6 labelled answers, 2 distinct labels and one label held by 2 answers. Mean over questions, question bootstrap.",
        line_end_by_extracted_string=string_structure(1, "string"), line_end_by_parsed_value=string_structure(1, "value"),
        last_token_by_extracted_string=string_structure(0, "string"), last_token_by_parsed_value=string_structure(0, "value"))
    (FIG / "viz2_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: man[k] for k in ("coordinates_vs_variables", "single_questions", "clusters_vs_answer_string")}, indent=1, ensure_ascii=False))
    r = man["residualised"]
    print(json.dumps({k: r[k] for k in r if k not in ("caveat", "fit")}, indent=1))


if __name__ == "__main__":
    main()
