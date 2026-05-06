
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import *

def main():
    norm = load_norm()
    fig = plt.figure(figsize=(14,9))
    gs = fig.add_gridspec(2,2,hspace=0.35,wspace=0.35)

    # a patchtst connected
    ax = fig.add_subplot(gs[0,0])
    patch = norm[norm["model"]=="patchtst"].copy()
    patch = patch.set_index("dataset").loc[clean_dataset_order(list(patch["dataset"]))]
    y = np.arange(len(patch))
    ax.plot(patch["astrolabe_full_train_frozen"], y, "o-", label="train_frozen")
    ax.plot(patch["astrolabe_full_oracle_global"], y, "s--", label="oracle_global")
    for i,(tf,og) in enumerate(zip(patch["astrolabe_full_train_frozen"], patch["astrolabe_full_oracle_global"])):
        ax.plot([tf,og],[i,i], color="#bbbbbb", lw=1)
    ax.set_yticks(y, patch.index)
    ax.invert_yaxis()
    ax.set_xlabel("ASTROLABE-Full")
    ax.set_title("PatchTST normalization sensitivity")
    ax.legend(frameon=False)

    # b astrolabe delta
    ax = fig.add_subplot(gs[0,1])
    tmp = norm.sort_values("astrolabe_full_delta")
    labels = [f"{d}/{m}" for d,m in tmp[["dataset","model"]].itertuples(index=False)]
    y = np.arange(len(tmp))
    colors = ["#2ca02c" if v>=0 else "#d62728" for v in tmp["astrolabe_full_delta"]]
    ax.barh(y, tmp["astrolabe_full_delta"], color=colors)
    ax.set_yticks(y, labels, fontsize=8)
    ax.axvline(0,color="#888888",lw=1)
    ax.set_xlabel("Δ ASTROLABE-Full (oracle_global - train_frozen)")
    ax.set_title("Dataset-model sensitivity under scaling regime")

    # c utility delta
    ax = fig.add_subplot(gs[1,0])
    tmp = norm.sort_values("proxy_utility_score_delta")
    labels = [f"{d}/{m}" for d,m in tmp[["dataset","model"]].itertuples(index=False)]
    y = np.arange(len(tmp))
    colors = ["#2ca02c" if v>=0 else "#d62728" for v in tmp["proxy_utility_score_delta"]]
    ax.barh(y, tmp["proxy_utility_score_delta"], color=colors)
    ax.set_yticks(y, labels, fontsize=8)
    ax.axvline(0,color="#888888",lw=1)
    ax.set_xlabel("Δ utility score (oracle_global - train_frozen)")
    ax.set_title("Utility deltas track the same preprocessing dependence")

    # d model-wise sensitivity summary
    ax = fig.add_subplot(gs[1,1])
    summ = norm.groupby("model")["abs_astrolabe_full_delta"].agg(["mean","std"]).sort_values("mean", ascending=False)
    x = np.arange(len(summ))
    ax.bar(x, summ["mean"], yerr=summ["std"].fillna(0), color=[MODEL_COLORS.get(m,"#666") for m in summ.index], capsize=3)
    ax.set_xticks(x, summ.index, rotation=20)
    ax.set_ylabel("Mean |Δ ASTROLABE-Full|")
    ax.set_title("Simple baselines and ridge are comparatively stable")

    fig.suptitle("Figure 4 | Preprocessing regime changes conclusions", fontsize=14, y=0.98)
    save_multi(fig, "fig4_preprocessing_regime")

if __name__ == "__main__":
    main()
