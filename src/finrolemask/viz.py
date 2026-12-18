from __future__ import annotations
import matplotlib.pyplot as plt
import numpy as np


def plot_learning_curve(df, mode="exact", metrics=("micro_f1", "macro_f1"), ax=None):
    d = df[df["mode"] == mode].sort_values("fraction")
    ax = ax or plt.subplots(figsize=(5.5, 3.8))[1]
    for m in metrics:
        ax.errorbar(d["fraction"] * 100, d[m], yerr=d[m + "_sd"], marker="o", capsize=3, label=m)
    ax.set_xscale("log"); ax.set_xticks(d["fraction"] * 100); ax.set_xticklabels([f"{x:.0f}%" for x in d["fraction"] * 100])
    ax.set_xlabel("gold data (documents)"); ax.set_ylabel("F1 (dev_eval)"); ax.set_title(f"B0 learning curve ({mode})")
    ax.grid(alpha=.3); ax.legend(); return ax


def plot_confusion(M, names, title="", ax=None, normalize=True):
    ax = ax or plt.subplots(figsize=(6.2, 5))[1]
    A = M / np.maximum(M.sum(1, keepdims=True), 1) if normalize else M
    im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right"); ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            if M[i, j]:
                ax.text(j, i, f"{A[i, j]:.2f}" if normalize else M[i, j], ha="center", va="center",
                        color="white" if A[i, j] > .5 else "black", fontsize=8)
    ax.set_xlabel("predicted (NONE = missed)"); ax.set_ylabel("gold (NONE = spurious)"); ax.set_title(title)
    return ax
