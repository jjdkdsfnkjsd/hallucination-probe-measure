#!/usr/bin/env python
"""ORGAD-AUDIT exploratory pictures from the unified representations (amendment 5). Pictures only: no claim rests on them.

  python make_viz.py results/<greedy>/out results/<s1>/out results/<extra>/out

Representation: last token of the first line, layer 14 (every answer has one). Writes figures/fig_viz_*.png and
figures/viz_manifest.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analyze_ext as AX
import analyze_x as X
import analyze_bpr as B
import analyze_u as U

FIG = Path(__file__).parent / "figures"
# Okabe-Ito colours (distinguishable under the common colour-vision deficiencies); grey for "no type"
COL = {"no type": "#BBBBBB", "B1": "#0072B2", "B2": "#56B4E9", "C1/C2": "#D55E00", "D": "#009E73", "E1/E2": "#CC79A7", "A": "#000000"}
TAG = "exploratory"


def groups_of(T):
    g = np.array(["no type"] * len(T), dtype=object)
    for name, cols in (("B1", [1]), ("B2", [2]), ("D", [5]), ("C1/C2", [3, 4]), ("E1/E2", [6, 7]), ("A", [0])):
        g[T[:, cols].any(1)] = name                      # later entries win when a question has several types
    return g


def clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8)


def scatter_types(ax, P, g, title, Pg=None):
    for name, col in COL.items():
        m = g == name
        if m.any():
            ax.scatter(P[m, 0], P[m, 1], s=13, c=col, alpha=0.85, edgecolors="white", linewidths=0.3, label=f"{name} ({int(m.sum())})")
    if Pg is not None:
        for i in range(len(P)):
            ax.plot([P[i, 0], Pg[i, 0]], [P[i, 1], Pg[i, 1]], c=COL[g[i]], lw=0.4, alpha=0.5)
        ax.scatter(Pg[:, 0], Pg[:, 1], s=9, facecolors="none", edgecolors=[COL[x] for x in g], linewidths=0.6)
    ax.set_title(title, fontsize=9, loc="left")
    clean(ax)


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
    g = groups_of(T)
    FIG.mkdir(exist_ok=True)
    manifest = dict(representation="last token of the first line, layer 14, MLP output", types="original grading, code rule", n_questions=int(has.sum()), figures={})
    mu = V[has].mean(0)
    Vc, Gc = V[has] - mu, Gr[has] - mu
    gh = g[has]

    # 1. PCA of the question vectors, with the greedy vector of the same question
    Uu, Sv, Vt = np.linalg.svd(Vc, full_matrices=False)
    evr = (Sv ** 2 / (Sv ** 2).sum())[:2]
    P, Pg = Vc @ Vt[:2].T, Gc @ Vt[:2].T
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    scatter_types(axes[0], P, gh, f"Question vectors = mean of the 30 sampled answers ({TAG})\nPCA, PC1 {evr[0]:.1%}, PC2 {evr[1]:.1%} of variance")
    axes[0].legend(frameon=False, fontsize=7.5)
    scatter_types(axes[1], P, gh, "Same axes: filled = sampling mean, open = greedy answer of the same question,\nline joins the two", Pg)
    for ax in axes:
        ax.set_xlabel("PC1", fontsize=8); ax.set_ylabel("PC2", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_viz_pca_types.png"); plt.close(fig)
    manifest["figures"]["fig_viz_pca_types.png"] = dict(what="PCA of question-level sampling means by type; greedy vectors projected on the same axes",
                                                        explained_variance=[float(e) for e in evr])

    # what the first axis follows: answer format, not only type (reported in the manifest so the picture is not over-read)
    from scipy.stats import spearmanr
    fmt = dict(share_hit_token_limit=np.array([np.mean([s["hit_max"] for s in r["samples"]]) for r in s_recs])[has],
               mean_answer_tokens=np.array([np.mean([s["n_tokens"] for s in r["samples"]]) for r in s_recs])[has],
               share_valid_gold_blind_extraction=np.array([np.mean([B.has_vec(s) for s in r["samples"]]) for r in s_recs])[has],
               s1_accuracy=np.array([np.mean([s["correct"] for s in r["samples"]]) for r in s_recs])[has],
               has_a_type=(gh != "no type").astype(float))
    manifest["pc1_spearman"] = {k: float(spearmanr(P[:, 0], v)[0]) for k, v in fmt.items()}
    manifest["pc2_spearman"] = {k: float(spearmanr(P[:, 1], v)[0]) for k, v in fmt.items()}
    manifest["by_group"] = {nm: dict(n=int((gh == nm).sum()), **{k: float(v[gh == nm].mean()) for k, v in fmt.items() if k != "has_a_type"})
                            for nm in COL if (gh == nm).any()}
    print(json.dumps({k: manifest[k] for k in ("pc1_spearman", "pc2_spearman", "by_group")}, indent=1))

    # 2. UMAP (if installed) of the same vectors
    try:
        import umap
        emb = umap.UMAP(n_neighbors=20, min_dist=0.2, metric="cosine", random_state=0).fit_transform(np.vstack([Vc, Gc]))
        E, Eg = emb[:len(Vc)], emb[len(Vc):]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
        scatter_types(axes[0], E, gh, f"UMAP (cosine, n_neighbors 20, min_dist 0.2, seed 0) of sampling means ({TAG})\nfitted on sampling means and greedy vectors together")
        axes[0].legend(frameon=False, fontsize=7.5)
        scatter_types(axes[1], E, gh, "filled = sampling mean, open = greedy answer, line joins the two", Eg)
        fig.tight_layout(); fig.savefig(FIG / "fig_viz_umap_types.png"); plt.close(fig)
        manifest["figures"]["fig_viz_umap_types.png"] = dict(what="UMAP of the same vectors; distances and cluster sizes in UMAP are not interpretable quantitatively")
    except Exception as e:
        manifest["umap_error"] = repr(e)

    # 3. question-level heatmap: cosine similarity between question vectors, questions ordered by type then accuracy
    acc = np.array([np.mean([s["correct"] for s in r["samples"]]) for r in s_recs])[has]
    order_names = ["B1", "B2", "D", "C1/C2", "E1/E2", "A", "no type"]
    idx = np.concatenate([np.where(gh == nm)[0][np.argsort(-acc[gh == nm])] for nm in order_names])
    Un = Vc / (np.linalg.norm(Vc, axis=1, keepdims=True) + 1e-12)
    Sm = (Un @ Un.T)[np.ix_(idx, idx)]
    fig, ax = plt.subplots(figsize=(7.6, 6.6), dpi=150)
    lim = float(np.percentile(np.abs(Sm[~np.eye(len(Sm), dtype=bool)]), 99))
    im = ax.imshow(Sm, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    pos = 0
    ticks, labels = [], []
    for nm in order_names:
        k = int((gh == nm).sum())
        if k:
            ax.axhline(pos - 0.5, c="black", lw=0.5); ax.axvline(pos - 0.5, c="black", lw=0.5)
            ticks.append(pos + k / 2); labels.append(f"{nm} ({k})")
            pos += k
    ax.set_xticks(ticks); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7)
    ax.set_title(f"Cosine similarity between question vectors (centred), questions grouped by type,\nwithin a group ordered by S1 accuracy ({TAG})", fontsize=9, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=7); cb.set_label("cosine similarity", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_viz_heatmap_questions.png"); plt.close(fig)
    manifest["figures"]["fig_viz_heatmap_questions.png"] = dict(what="question-by-question cosine similarity, grouped by type", colour_limit=lim)

    # 4. single questions: the 30 sampled answers, marker by answer string, greedy and sampling mean marked
    C, E = T[:, 3] | T[:, 4], T[:, 6] | T[:, 7]
    rng = np.random.default_rng(0)
    picks = []
    for name, m in (("stubborn (C)", C & ~E), ("creative (E)", E & ~C), ("B2", T[:, 2] & ~C & ~E)):
        cand = np.where(m & has_full(has, n) & (ok.sum(1) >= 25))[0]
        picks += [(name, int(q)) for q in rng.choice(cand, min(2, len(cand)), replace=False)]
    markers = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5), dpi=150)
    shown = []
    for ax, (name, q) in zip(axes.T.ravel(), picks):
        S = [s for s, o in zip(s_recs[q]["samples"], ok[q]) if o]
        Aq = Sr[q][ok[q]].astype(np.float32)
        c0 = Aq.mean(0)
        _, sv, vt = np.linalg.svd(Aq - c0, full_matrices=False)
        Pq = (Aq - c0) @ vt[:2].T
        pg = (Gr[q] - c0) @ vt[:2].T
        strs = [str(s["exact_u"]).strip()[:14] for s in S]
        top = [k for k, _ in Counter(strs).most_common(len(markers) - 1)]
        for j, st in enumerate(top + ["other"]):
            m = np.array([(x == st) if st != "other" else (x not in top) for x in strs])
            if not m.any():
                continue
            cols = ["#0072B2" if s["correct"] else "#D55E00" for s, mm in zip(S, m) if mm]
            ax.scatter(Pq[m, 0], Pq[m, 1], marker=markers[j % len(markers)], s=34, c=cols, alpha=0.85, edgecolors="white", linewidths=0.4,
                       label=f"{st} ({int(m.sum())})")
        ax.scatter([0], [0], marker="+", s=160, c="black", linewidths=1.6, label="sampling mean")
        ax.scatter([pg[0]], [pg[1]], marker="*", s=190, facecolors="none", edgecolors="black", linewidths=1.2, label="greedy answer")
        ev = sv[:2] ** 2 / (sv ** 2).sum()
        ax.set_title(f"{name}, question {s_recs[q]['qid']}: gold {s_recs[q]['label']:g}, S1 accuracy {np.mean([s['correct'] for s in s_recs[q]['samples']]):.2f}\n"
                     f"PCA of its own answers (PC1 {ev[0]:.0%}, PC2 {ev[1]:.0%})", fontsize=8, loc="left")
        ax.legend(frameon=False, fontsize=6.5, title="extracted answer string (count)", title_fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        clean(ax)
        shown.append(dict(group=name, qid=int(s_recs[q]["qid"])))
    fig.suptitle(f"Sampled answers of single questions ({TAG}; each panel has its own axes, not comparable in scale). Blue = graded correct, orange = graded wrong", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "fig_viz_single_questions.png"); plt.close(fig)
    manifest["figures"]["fig_viz_single_questions.png"] = dict(what="30 sampled answers of six questions, marker = extracted answer string", questions=shown,
                                                               selection="2 per group drawn with numpy default_rng(0) among questions with at least 25 answers")
    (FIG / "viz_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("wrote", sorted(manifest["figures"]))


def has_full(has, n):
    return has


if __name__ == "__main__":
    main()
