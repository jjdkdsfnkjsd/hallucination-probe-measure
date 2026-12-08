#!/usr/bin/env python
"""Re-renders two figures of analyze_viz3.py from figures/viz3_manifest.json only (no vectors read, nothing recomputed).

  python render_viz3.py

Writes figures/fig_viz3_type_auroc_v2.png (the title of fig_viz3_type_auroc.png is cut at the right edge) and
figures/fig_viz3_type_cosine_v2.png (same content as fig_viz3_type_cosine.png; written to show that the stored numbers
reproduce the picture). The three figures written by analyze_viz3.py are not touched. The small-multiples figure cannot be
re-rendered from the manifest: the PCA and UMAP coordinates are not stored.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).parent / "figures"
TYPES = ["A", "B1", "B2", "C1", "C2", "D", "E1", "E2"]
CONDS = ("raw", "res_len", "res_len_acc")
COND_COL = {"raw": "#000000", "res_len": "#0072B2", "res_len_acc": "#D55E00"}


def clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8)


def main():
    man = json.loads((FIG / "viz3_manifest.json").read_text(encoding="utf-8"))
    name = man["conditions"]
    R = man["results"]["orig|code"]["reps"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.4), dpi=140, sharey=True)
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
                    ax.scatter([x], [d["auc"]], c=COND_COL[c], s=34, zorder=3, marker=["o", "s", "D"][k_], label=name[c] if j == 1 else None)
                    if c != "raw":
                        b = R[rep][c]["per_type"][t].get("covariates_alone_all_questions" if key == "probe_all_questions" else "covariates_alone_typed_only", {})
                        if "auc" in b:
                            ax.scatter([x], [b["auc"]], marker="_", s=160, c=COND_COL[c], linewidths=1.2, alpha=0.6)
            ax.axhline(0.5, c="#888888", lw=0.8, ls="--")
            ax.set_xticks(range(8)); ax.set_xticklabels([f"{t}\n{R[rep]['raw']['per_type'][t]['n']}" for t in TYPES], fontsize=9)
            ax.set_ylim(0.2, 1.0)
            ax.set_title(f"{'Sampling mean vector' if rep == 'R1' else 'Greedy answer vector'}: {ttl}", fontsize=10, loc="left")
            clean(ax)
            if c_ == 0:
                ax.set_ylabel("cross-validated AUROC, 95% CI", fontsize=9)
            if r_ == 0 and c_ == 0:
                ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("One-vs-rest linear probe per behaviour type (multi-label), before and after residualisation (post-hoc, exploratory; original grading).\n"
                 "Horizontal dash = the removed covariates alone. Numbers under the type = questions; A has too few. No correction for multiple comparisons.",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(FIG / "fig_viz3_type_auroc_v2.png"); plt.close(fig)

    names = man["type_order"]
    res = man["results"]["orig|code"]
    counts = [res["types"][t] for t in TYPES] + [res["no_type"]]
    Ms = {c: np.array([[np.nan if v is None else v for v in row] for row in R["R1"][c]["type_by_type_mean_cosine"]], float) for c in CONDS}
    lim = float(np.nanmax(np.abs(Ms["raw"])))
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6), dpi=140)
    for ax, c in zip(axes, CONDS):
        M = Ms[c]
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
        for i in range(9):
            for j in range(9):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=7, color="white" if abs(M[i, j]) > 0.6 * lim else "black")
        ax.set_xticks(range(9)); ax.set_xticklabels(names, fontsize=8, rotation=45, ha="right")
        ax.set_yticks(range(9)); ax.set_yticklabels([f"{t} ({m})" for t, m in zip(names, counts)], fontsize=8)
        ax.set_title(name[c], fontsize=10, loc="left")
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01).set_label("mean cosine between question vectors (centred)", fontsize=8)
    fig.suptitle("Mean cosine similarity between the questions of two types (diagonal = inside a type), same colour scale (post-hoc, exploratory). Sampling mean vector, original grading.",
                 fontsize=10, x=0.01, ha="left")
    fig.savefig(FIG / "fig_viz3_type_cosine_v2.png", bbox_inches="tight"); plt.close(fig)
    print("wrote fig_viz3_type_auroc_v2.png, fig_viz3_type_cosine_v2.png")


if __name__ == "__main__":
    main()
