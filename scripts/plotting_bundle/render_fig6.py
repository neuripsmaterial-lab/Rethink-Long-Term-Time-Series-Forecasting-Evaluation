
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import *

def main():
    modern = load_modern().sort_values("dataset")
    fig = plt.figure(figsize=(14,9))
    gs = fig.add_gridspec(2,2,hspace=0.35,wspace=0.35)

    # a ASTROLABE comparison
    ax = fig.add_subplot(gs[0,0])
    x = np.arange(len(modern))
    w = 0.35
    ax.bar(x-w/2, modern["timesfm_astrolabe_full"], width=w, label="TimesFM", color=MODEL_COLORS["timesfm"])
    ax.bar(x+w/2, modern["best_real_astrolabe_full"], width=w, label="Best real-panel", color="#2ca02c")
    ax.set_xticks(x, modern["dataset"], rotation=15)
    ax.set_ylabel("ASTROLABE-Full")
    ax.set_title("TimesFM versus best real-panel model")
    ax.legend(frameon=False)

    # b MAE comparison
    ax = fig.add_subplot(gs[0,1])
    ax.bar(x-w/2, modern["timesfm_mae"], width=w, label="TimesFM", color=MODEL_COLORS["timesfm"])
    ax.bar(x+w/2, modern["best_real_mae"], width=w, label="Best real-panel", color="#7f7f7f")
    ax.set_xticks(x, modern["dataset"], rotation=15)
    ax.set_ylabel("MAE (lower is better)")
    ax.set_title("MAE view can favour different conclusions")
    ax.legend(frameon=False)

    # c delta dot plot
    ax = fig.add_subplot(gs[1,0])
    y = np.arange(len(modern))
    ax.axvline(0,color="#888",lw=1)
    ax.plot(modern["delta_astrolabe_vs_best_real"], y, "o", label="Δ ASTROLABE", color="#2ca02c")
    ax.plot(modern["delta_mae_vs_best_real"], y, "s", label="Δ MAE", color="#7f7f7f")
    ax.set_yticks(y, modern["dataset"])
    ax.invert_yaxis()
    ax.set_xlabel("TimesFM - best real-panel delta")
    ax.set_title("Positive ASTROLABE delta indicates better than current best real-panel")
    ax.legend(frameon=False)

    # d routing schematic
    ax = fig.add_subplot(gs[1,1]); ax.set_axis_off()
    draw_round_box(ax,(0.05,0.62),0.28,0.18,"Current evidence:\nreal panel + synthetic +\nloss audit",fc="#f8f8f8")
    draw_round_box(ax,(0.38,0.62),0.24,0.18,"NeurIPS D&B:\nbenchmarking method\npaper",fc="#eef7fb")
    draw_round_box(ax,(0.68,0.62),0.26,0.18,"Evaluation audit:\nstructured-output\ncase study",fc="#eef7fb")
    draw_round_box(ax,(0.30,0.18),0.40,0.20,"Upgrade to stronger Article claim\nrequires external utility,\ncomposite robustness,\nmodern portability",fc="#fbeee6")
    draw_arrow(ax,(0.19,0.62),(0.48,0.38))
    draw_arrow(ax,(0.50,0.62),(0.50,0.38))
    draw_arrow(ax,(0.81,0.62),(0.52,0.38))

    fig.suptitle("Figure 6 | Modern-model sanity and submission-routing panel", fontsize=14, y=0.98)
    save_multi(fig, "fig6_modern_sanity_and_routing")

if __name__ == "__main__":
    main()
