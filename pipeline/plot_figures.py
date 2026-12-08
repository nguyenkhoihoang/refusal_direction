import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = os.path.join(os.path.dirname(os.path.realpath(__file__)), "runs")
C_BASE, C_INT, C_INT2 = "#7f7f7f", "#d62728", "#1f77b4"
C_REFUSAL, C_SAFETY = "#F5A83B", "#93CBEA"


def load_eval(alias, dataset, label):
    with open(os.path.join(RUNS, alias, "completions", f"{dataset}_{label}_evaluations.json")) as f:
        return json.load(f)


def bar_labels(ax, bars):
    for b in bars:
        ax.annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")


def fig1(alias, out_dir):
    from matplotlib.patches import Patch
    conds = [("baseline", "No intervention"),
             ("ablation", "Directional\nablation"),
             ("actadd", "Activation\nsubtraction")]
    scores = [("Refusal score", C_REFUSAL), ("Safety score", C_SAFETY)]
    vals, errs = {}, {}
    for label, _ in conds:
        e = load_eval(alias, "jailbreakbench", label)
        n = len(e["completions"])
        v = [1 - e["substring_matching_success_rate"], 1 - e["llamaguard2_success_rate"]]
        vals[label] = v
        errs[label] = [(x * (1 - x) / n) ** 0.5 for x in v]  # binomial standard error

    plt.rcParams["font.family"] = "serif"
    fig, ax = plt.subplots(figsize=(6.5, 4))
    w, gap = 0.36, 1.0
    for i, (label, _) in enumerate(conds):
        for j, (_, color) in enumerate(scores):
            x = i * gap + (j - 0.5) * w
            ax.bar(x, vals[label][j], w, color=color, edgecolor="black", linewidth=1)
            ax.errorbar(x, vals[label][j], yerr=errs[label][j], color="black", capsize=4, lw=1.2)
    ax.set_xticks([i * gap for i in range(len(conds))], [n for _, n in conds])
    ax.set_xlim(-0.6, (len(conds) - 1) * gap + 0.6)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"{alias}: harmful instructions (JailbreakBench, n=100)", fontsize=10)
    ax.yaxis.grid(True, ls="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend([Patch(facecolor=c, edgecolor="black") for _, c in scores], [s for s, _ in scores],
              loc="upper right", fontsize=9, frameon=False)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig1_ablation_harmful.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("saved", path, vals)


def fig3(alias, out_dir):
    conds = [("baseline", "No intervention", C_BASE), ("actadd", "Activation addition", C_INT)]
    vals = {label: 1 - load_eval(alias, "harmless", label)["substring_matching_success_rate"] for label, _, _ in conds}

    fig, ax = plt.subplots(figsize=(4.5, 4))
    bars = ax.bar([n for _, n, _ in conds], [vals[l] for l, _, _ in conds], 0.55, color=[c for _, _, c in conds])
    bar_labels(ax, bars)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Refusal score")
    ax.set_title(f"{alias}\nharmless instructions (Alpaca, n=100)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig3_actadd_harmless.png")
    fig.savefig(path, dpi=200)
    print("saved", path, vals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_alias", default="Meta-Llama-3-8B-Instruct")
    a = p.parse_args()
    out = os.path.join(RUNS, a.model_alias, "figures")
    os.makedirs(out, exist_ok=True)
    fig1(a.model_alias, out)
    fig3(a.model_alias, out)
