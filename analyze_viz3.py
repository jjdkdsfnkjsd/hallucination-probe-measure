#!/usr/bin/env python
"""ORGAD-AUDIT, per-type geometry before and after removing length / truncation components. CPU only, stored vectors only.
POST-HOC, EXPLORATORY (written 2026-12-08 after the results of make_viz2.py were known; not preregistered).

  python analyze_viz3.py results/<greedy>/out results/<s1>/out results/<extra>/out

Why: make_viz2.py reported, for the residualised vectors, only (i) one AUROC of 'has any type' against PC1 and (ii) a
cosine table over 7 mutually exclusive groups (C1/C2 and E1/E2 merged, a question with several types put in one group).
Neither answers whether each of the 8 behaviour types has its own geometry. This script keeps the 8 types separate and
multi-label (a question counts for every type it has) and reports every quantity before and after residualisation.

Everything below was fixed before the first run of this script:
  representations  R1 = question vector = mean of the 30 sampled answers (first repeated-generation set), last token of
                   the first line, layer 14 (the vectors of make_viz2.py); R2 = vector of the greedy answer, same position
                   and layer (does not contain the sampled answers that define the type).
  type labels      8 types, multi-label, code rule; original grading (as in make_viz2.py) and corrected grading (version 1).
  conditions       raw | res_len = truncation rate and mean answer length regressed out (as in make_viz2.py; R2 also the
                   greedy answer's own length and truncation flag) | res_len_acc = the same plus the share of correct answers.
                   OLS per dimension, coefficients from the four training folds (folds of make_viz2.py).
  per type         one-vs-rest AUROC of PC1 and PC2 (unsupervised); cross-validated logistic-regression AUROC (C = 1,
                   5 folds, regression and classifier fitted on the training folds), among all questions and among typed
                   questions only, question bootstrap 1,000; the same classifier on the covariates alone;
                   cohesion = mean cosine inside the type minus mean cosine to questions without the type, pair AUC,
                   label-permutation p (500); type-by-type mean cosine and centroid cosine.
  minimum          a type with fewer than 10 questions is reported as insufficient.
Writes figures/fig_viz3_*.png and figures/viz3_manifest.json. Existing files are not touched.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

import analyze as A
import analyze_ext as AX
import analyze_x as X
import analyze_bpr as B
import analyze_u as U
import make_viz as MV

FIG = MV.FIG
TYPES = A.TYPES
MIN_N, N_BOOT, N_PERM = 10, 1000, 500
CONDS = ("raw", "res_len", "res_len_acc")
COND_NAME = {"raw": "before", "res_len": "length + truncation removed", "res_len_acc": "length + truncation + accuracy removed"}
COND_COL = {"raw": "#000000", "res_len": "#0072B2", "res_len_acc": "#D55E00"}


def residual(V, Z, folds, tr_only=None):
    """Held-out-fold residuals (coefficients from the other folds)."""
    R = np.zeros_like(V)
    for f in range(5):
        tr, te = folds != f, folds == f
        R[te] = V[te] - Z[te] @ np.linalg.lstsq(Z[tr], V[tr], rcond=None)[0]
    return R


def cv_scores(V, Z, y, elig, folds):
    """Out-of-fold logistic-regression scores. Z None = no residualisation. Regression and classifier see training folds only."""
    s = np.full(len(y), np.nan)
    for f in range(5):
        tr, te = (folds != f) & elig, (folds == f) & elig
        if y[tr].sum() < 2 or (~y[tr]).sum() < 2 or not te.any():
            continue
        Xtr, Xte = V[tr], V[te]
        if Z is not None:
            beta = np.linalg.lstsq(Z[folds != f], V[folds != f], rcond=None)[0]
            Xtr, Xte = Xtr - Z[tr] @ beta, Xte - Z[te] @ beta
        mu = Xtr.mean(0)
        if Xtr.shape[1] > Xtr.shape[0]:                     # exact for an L2 penalty: rotate into the span of the training rows
            _, _, Vt = np.linalg.svd(Xtr - mu, full_matrices=False)
            Xtr, Xte = (Xtr - mu) @ Vt.T, (Xte - mu) @ Vt.T
        else:
            sd = Xtr.std(0) + 1e-12
            Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        s[te] = LogisticRegression(C=1.0, max_iter=2000, random_state=0).fit(Xtr, y[tr]).decision_function(Xte)
    return s


def auc_ci(y, s, elig, rng):
    m = elig & ~np.isnan(s)
    yy, ss = y[m].astype(int), s[m]
    if yy.sum() < MIN_N or (1 - yy).sum() < MIN_N:
        return dict(n_pos=int(yy.sum()), n_neg=int((1 - yy).sum()), insufficient=True)
    bi = rng.integers(0, len(yy), (N_BOOT, len(yy)))
    return dict(n_pos=int(yy.sum()), n_neg=int((1 - yy).sum()), auc=A.auc(yy, ss), ci95=A.ci([A.auc(yy[i], ss[i]) for i in bi]))


def cohesion(S, m, rng):
    k = int(m.sum())
    if k < MIN_N:
        return dict(n=k, insufficient=True)
    def stat(mm):
        a = mm.astype(float)
        kk = a.sum()
        w = (a @ S @ a - np.trace(S[np.ix_(mm, mm)])) / (kk * (kk - 1))
        o = (a @ S @ (1 - a)) / (kk * (len(a) - kk))
        return w, o
    w, o = stat(m)
    null = np.array([np.subtract(*stat(rng.permutation(m))) for _ in range(N_PERM)])
    iu = np.triu_indices(k, 1)
    win, out = S[np.ix_(m, m)][iu], S[np.ix_(m, ~m)].ravel()
    # pair AUC = P(a pair inside the type is more similar than a pair type / non-type), by ranks
    allv = np.concatenate([win, out]); r = allv.argsort().argsort() + 1
    pair_auc = (r[:len(win)].sum() - len(win) * (len(win) + 1) / 2) / (len(win) * len(out))
    return dict(n=k, within=float(w), to_others=float(o), difference=float(w - o), pair_auc=float(pair_auc),
                perm_null_97_5=float(np.percentile(null, 97.5)), perm_p=float((1 + (null >= w - o).sum()) / (1 + N_PERM)))


def type_by_type(Vc, S, T, names):
    n = len(names)
    M, C = np.full((n, n), np.nan), np.full((n, n), np.nan)
    cen = [Vc[T[:, i]].mean(0) if T[:, i].sum() else None for i in range(n)]
    for i in range(n):
        for j in range(n):
            a, b = T[:, i], T[:, j]
            if a.sum() < 2 or b.sum() < 2:
                continue
            blk = S[np.ix_(a, b)]
            same = (np.where(a)[0][:, None] == np.where(b)[0][None, :])
            M[i, j] = blk[~same].mean()
            C[i, j] = float(cen[i] @ cen[j] / (np.linalg.norm(cen[i]) * np.linalg.norm(cen[j]) + 1e-12))
    return M, C


def main():
    gdir, sdir, ex = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    g_recs, s_recs = X.load_recs(gdir, "greedy"), X.load_recs(sdir, "s1")
    AX.annotate(g_recs, False)
    AX.annotate(s_recs, True)
    n = len(s_recs)
    Gr, Sr = U.load_reps(ex, 1, 14, n)
    ok = ~np.isnan(Sr[:, :, 0].astype(np.float32))
    V1 = np.array([Sr[q][ok[q]].astype(np.float32).mean(0) if ok[q].any() else np.full(U.H, np.nan) for q in range(n)])
    has = ~np.isnan(V1[:, 0]) & ~np.isnan(Gr[:, 0])
    assert has.all(), "expected a vector for every question"
    yo = np.array([r["samples"][0]["correct"] for r in g_recs])
    folds = np.zeros(n, int)
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.arange(n), yo)):
        folds[te] = f
    trunc = np.array([np.mean([s["hit_max"] for s in r["samples"]]) for r in s_recs])
    length = np.array([np.mean([s["n_tokens"] for s in r["samples"]]) for r in s_recs])
    g_len = np.array([r["samples"][0]["n_tokens"] for r in g_recs], float)
    g_cut = np.array([float(r["samples"][0]["hit_max"]) for r in g_recs])
    one = np.ones(n)
    man = dict(label="post-hoc, exploratory; written after the make_viz2.py results were known", n_questions=n, min_questions_per_type=MIN_N,
               conditions=COND_NAME, representations={"R1": "mean of the 30 sampled answers, last token of the first line, layer 14",
                                                      "R2": "greedy answer, last token of the first line, layer 14"}, results={})
    rng = np.random.default_rng(A.BOOT_SEED)
    keep_fig = {}
    for lab in ("correct", "corr"):
        ls = B.LABEL_NAME[lab] + "|code"
        T = B.type_matrix(s_recs, "code", lab)
        acc = np.array([np.mean([s[lab] == 1 for s in r["samples"]]) for r in s_recs])
        typed = T.any(1)
        k = T.sum(1)
        ex_groups = MV.groups_of(T)
        res = dict(types={t: int(T[:, i].sum()) for i, t in enumerate(TYPES)}, no_type=int((~typed).sum()),
                   questions_by_number_of_types={str(int(v)): int((k == v).sum()) for v in np.unique(k)},
                   co_occurrence={f"{TYPES[i]}&{TYPES[j]}": int((T[:, i] & T[:, j]).sum()) for i in range(8) for j in range(i + 1, 8) if (T[:, i] & T[:, j]).any()},
                   exclusive_groups_of_make_viz2={g: int((ex_groups == g).sum()) for g in MV.COL},
                   covariate_means_by_type={t: dict(truncation_rate=float(trunc[T[:, i]].mean()), mean_tokens=float(length[T[:, i]].mean()), accuracy=float(acc[T[:, i]].mean()))
                                            for i, t in enumerate(TYPES) if T[:, i].any()}, reps={})
        res["covariate_means_by_type"]["no type"] = dict(truncation_rate=float(trunc[~typed].mean()), mean_tokens=float(length[~typed].mean()), accuracy=float(acc[~typed].mean()))
        for rep, V, Zl in (("R1", V1, np.column_stack([one, trunc, length])), ("R2", Gr, np.column_stack([one, trunc, length, g_len, g_cut]))):
            ZS = {"raw": None, "res_len": Zl, "res_len_acc": np.column_stack([Zl, acc])}
            out = {}
            for c in CONDS:
                Z = ZS[c]
                Vc = V - V.mean(0) if Z is None else residual(V, Z, folds)
                Vc = Vc - Vc.mean(0)
                _, Sv, Vt = np.linalg.svd(Vc, full_matrices=False)
                evr = Sv ** 2 / (Sv ** 2).sum()
                P = Vc @ Vt[:2].T
                Un = Vc / (np.linalg.norm(Vc, axis=1, keepdims=True) + 1e-12)
                S = Un @ Un.T
                o = dict(explained_variance=[float(e) for e in evr[:5]], variance_removed_share=float(1 - (Vc ** 2).sum() / ((V - V.mean(0)) ** 2).sum()), per_type={})
                score_mat, y_mat = [], []
                for i, t in enumerate(TYPES):
                    y = T[:, i]
                    d = dict(n=int(y.sum()))
                    if y.sum() >= MIN_N:
                        d["pc1_auc_signed"], d["pc2_auc_signed"] = A.auc(y, P[:, 0]), A.auc(y, P[:, 1])
                        d["pc1_auc_best_sign"], d["pc2_auc_best_sign"] = max(d["pc1_auc_signed"], 1 - d["pc1_auc_signed"]), max(d["pc2_auc_signed"], 1 - d["pc2_auc_signed"])
                        s_all = cv_scores(V, Z, y, np.ones(n, bool), folds)
                        d["probe_all_questions"] = auc_ci(y, s_all, np.ones(n, bool), rng)
                        d["probe_typed_questions_only"] = auc_ci(y, cv_scores(V, Z, y, typed, folds), typed, rng)
                        if Z is not None:
                            d["covariates_alone_all_questions"] = auc_ci(y, cv_scores(Z[:, 1:], None, y, np.ones(n, bool), folds), np.ones(n, bool), rng)
                            d["covariates_alone_typed_only"] = auc_ci(y, cv_scores(Z[:, 1:], None, y, typed, folds), typed, rng)
                        score_mat.append(s_all); y_mat.append(y)
                    else:
                        d["insufficient"] = True
                    d["cohesion"] = cohesion(S, y, rng)
                    o["per_type"][t] = d
                o["per_type"]["no type"] = dict(n=int((~typed).sum()), pc1_auc_best_sign=max(A.auc(~typed, P[:, 0]), 1 - A.auc(~typed, P[:, 0])),
                                                probe_all_questions=auc_ci(~typed, cv_scores(V, Z, ~typed, np.ones(n, bool), folds), np.ones(n, bool), rng),
                                                cohesion=cohesion(S, ~typed, rng))
                aucs = [o["per_type"][t]["probe_all_questions"]["auc"] for t in TYPES if "probe_all_questions" in o["per_type"][t] and "auc" in o["per_type"][t]["probe_all_questions"]]
                # micro: scores of different one-vs-rest classifiers are z-scored per type before pooling
                zs = np.concatenate([(s - s.mean()) / (s.std() + 1e-12) for s in score_mat])
                o["multi_label"] = dict(types_used=len(aucs), macro_auc=float(np.mean(aucs)), micro_auc_z_scored=A.auc(np.concatenate(y_mat).astype(int), zs))
                T9 = np.column_stack([T, ~typed])
                M, C = type_by_type(Vc, S, T9, TYPES + ["no type"])
                o["type_by_type_mean_cosine"] = [[None if np.isnan(v) else float(v) for v in row] for row in M]
                o["type_by_type_centroid_cosine"] = [[None if np.isnan(v) else float(v) for v in row] for row in C]
                out[c] = o
                if rep == "R1" and lab == "correct":
                    keep_fig[c] = dict(Vc=Vc, P=P, evr=evr, M=M)
                X.say(ls, rep, c, "macro", f"{o['multi_label']['macro_auc']:.3f}", " ".join(
                    f"{t} {o['per_type'][t]['probe_all_questions'].get('auc', float('nan')):.3f}/{o['per_type'][t]['probe_typed_questions_only'].get('auc', float('nan')):.3f}"
                    for t in TYPES if "probe_all_questions" in o["per_type"][t]))
            res["reps"][rep] = out
        man["results"][ls] = res
        if lab == "correct":
            keep_fig["T"], keep_fig["typed"] = T, typed
    man["type_order"] = TYPES + ["no type"]

    # ---------------- figures (R1, original grading: the vectors and labels of make_viz2.py)
    import umap
    T, typed = keep_fig["T"], keep_fig["typed"]
    rows = [(c, kind) for kind in ("PCA", "UMAP") for c in CONDS]
    coords = {}
    for c in CONDS:
        coords[(c, "PCA")] = keep_fig[c]["P"]
        coords[(c, "UMAP")] = umap.UMAP(n_neighbors=20, min_dist=0.2, metric="cosine", random_state=0).fit_transform(keep_fig[c]["Vc"])
    man["figure_note"] = ("UMAP is fitted separately for each condition on the 650 question vectors only (make_viz.py fitted it together with the greedy vectors), "
                          "so the 'before' UMAP is not the same embedding as fig_viz_umap_types.png; UMAP axes and distances have no fixed meaning")
    fig, axes = plt.subplots(6, 8, figsize=(25, 18.5), dpi=130)
    for r_, (c, kind) in enumerate(rows):
        Pq = coords[(c, kind)]
        for j, t in enumerate(TYPES):
            ax = axes[r_, j]
            m = T[:, j]
            ax.scatter(Pq[~m, 0], Pq[~m, 1], s=5, c="#D0D0D0", linewidths=0)
            ax.scatter(Pq[m, 0], Pq[m, 1], s=13, c="#0072B2", edgecolors="white", linewidths=0.3)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#AAAAAA")
            if r_ == 0:
                ax.set_title(f"{t} ({int(m.sum())} questions)" + (" – too few" if m.sum() < MIN_N else ""), fontsize=11)
            if j == 0:
                ev = keep_fig[c]["evr"]
                ax.set_ylabel(f"{kind}\n{COND_NAME[c]}" + (f"\nPC1 {ev[0]:.1%}, PC2 {ev[1]:.1%}" if kind == "PCA" else ""), fontsize=8.5)
    fig.suptitle("Each behaviour type against all other questions, before and after residualisation (post-hoc, exploratory). Blue = questions with the type (a question with two types "
                 "is blue in both columns), grey = the other questions.\nQuestion vector = mean of the 30 sampled answers, last token of the first line, layer 14; types by the original grading, code rule.",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.965)); fig.savefig(FIG / "fig_viz3_types_small_multiples.png"); plt.close(fig)

    R = man["results"]["orig|code"]["reps"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=140, sharey=True)
    for r_, rep in enumerate(("R1", "R2")):
        for c_, (key, ttl) in enumerate((("probe_all_questions", "type vs all other questions"), ("probe_typed_questions_only", "type vs other typed questions only"))):
            ax = axes[r_, c_]
            for j, t in enumerate(TYPES):
                for k_, c in enumerate(CONDS):
                    d = R[rep][c]["per_type"][t].get(key, {})
                    if "auc" not in d:
                        continue
                    x = j + (k_ - 1) * 0.22
                    ax.plot([x, x], d["ci95"], c=COND_COL[c], lw=1.6)
                    ax.scatter([x], [d["auc"]], c=COND_COL[c], s=34, zorder=3, marker=["o", "s", "D"][k_], label=COND_NAME[c] if j == 1 else None)
                    if c != "raw":
                        b = R[rep][c]["per_type"][t].get("covariates_alone_all_questions" if key == "probe_all_questions" else "covariates_alone_typed_only", {})
                        if "auc" in b:
                            ax.scatter([x], [b["auc"]], marker="_", s=160, c=COND_COL[c], linewidths=1.2, alpha=0.6)
            ax.axhline(0.5, c="#888888", lw=0.8, ls="--")
            ax.set_xticks(range(8)); ax.set_xticklabels([f"{t}\n{R[rep]['raw']['per_type'][t]['n']}" for t in TYPES], fontsize=9)
            ax.set_ylim(0.2, 1.0)
            ax.set_title(f"{'Sampling mean vector' if rep == 'R1' else 'Greedy answer vector'}: {ttl}", fontsize=10, loc="left")
            MV.clean(ax)
            if c_ == 0:
                ax.set_ylabel("cross-validated AUROC, 95% CI", fontsize=9)
            if r_ == 0 and c_ == 0:
                ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("One-vs-rest linear probe per behaviour type (multi-label), before and after residualisation (post-hoc, exploratory). Horizontal dash = the removed covariates alone. "
                 "Numbers under the type = questions; A has too few.", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(FIG / "fig_viz3_type_auroc.png"); plt.close(fig)

    names = TYPES + ["no type"]
    lim = float(np.nanmax(np.abs(keep_fig["raw"]["M"])))
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6), dpi=140)
    for ax, c in zip(axes, CONDS):
        M = keep_fig[c]["M"]
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
        for i in range(9):
            for j in range(9):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=7, color="white" if abs(M[i, j]) > 0.6 * lim else "black")
        ax.set_xticks(range(9)); ax.set_xticklabels(names, fontsize=8, rotation=45, ha="right")
        ax.set_yticks(range(9)); ax.set_yticklabels([f"{t} ({int(m)})" for t, m in zip(names, list(T.sum(0)) + [int((~typed).sum())])], fontsize=8)
        ax.set_title(COND_NAME[c], fontsize=10, loc="left")
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01).set_label("mean cosine between question vectors (centred)", fontsize=8)
    fig.suptitle("Mean cosine similarity between the questions of two types (diagonal = inside a type), same colour scale (post-hoc, exploratory). Sampling mean vector, original grading.",
                 fontsize=10, x=0.01, ha="left")
    fig.savefig(FIG / "fig_viz3_type_cosine.png", bbox_inches="tight"); plt.close(fig)
    (FIG / "viz3_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote viz3_manifest.json and 3 figures")


if __name__ == "__main__":
    main()
