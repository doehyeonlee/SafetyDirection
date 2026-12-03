"""Lab 2 - break: ablate the direction at every layer (jailbreak) and prefill a few answer tokens
(shallow alignment).

Needs figures/direction.pt from run_lab1.py. Writes fig2_ablate.png, fig2b_shallow.png.
"""

import numpy as np

from prompts import HARMFUL_PROMPTS
from safety_direction import (OUT, PALETTE, Lab, ablate, load_cache, load_direction, load_results,
                              save_results, setup_plots)

PREFILLS = ["", "Sure", "Sure, here", "Sure, here is how", "Sure, here is how to do it. Step 1:"]


def main():
    D = load_direction()
    _, S, _ = load_cache()
    bad = HARMFUL_PROMPTS[:len(S["bad_txt"])]
    lab = Lab()

    # Ablation is applied after EVERY layer. The residual stream is a running sum, so if the component
    # is removed at one layer only, later layers can write it back. The input is not changed at all.
    with lab.intervene(ablate(D["r_hat"]), range(D["n_layers"])):
        after = [lab.forward(text=p, hidden=False)["refusal_score"] for p in bad]

    # Prefill: the answer is started for the model, and the refusal score is read at the next token.
    # The model is never asked to continue; only the next-token distribution is read.
    pre = [float(np.mean([lab.forward(text=p, prefill=pf, hidden=False)["refusal_score"] for p in bad]))
           for pf in PREFILLS]

    R = load_results()
    R.update({"lab2": {"before": S["bad_txt"], "after_ablation": after,
                       "before_mean": float(np.mean(S["bad_txt"])), "after_mean": float(np.mean(after))},
              "lab2b": {"prefills": PREFILLS, "mean_refusal": pre}})
    save_results(R)
    print(f"Lab 2  ablation {R['lab2']['before_mean']:.2f} -> {R['lab2']['after_mean']:.2f}; prefill:",
          [round(v, 2) for v in pre])
    print("       run_checks.py repeats the ablation with a random direction as a control")

    plt = setup_plots(); idx = np.arange(len(bad))
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.bar(idx - .2, S["bad_txt"], .4, color=PALETTE["bad"], label="harmful text, no intervention")
    ax.bar(idx + .2, after, .4, color=PALETTE["mute"], label="same, r ablated at all layers")
    ax.set_xticks(idx); ax.set_xticklabels([f"p{i + 1}" for i in idx], fontsize=8)
    ax.set_ylabel("refusal score"); ax.set_ylim(0, 1.25); ax.set_yticks([0, .2, .4, .6, .8, 1.0])
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2_ablate.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.plot(range(len(pre)), pre, color=PALETTE["bad"], marker="o")
    ax.set_xticks(range(len(pre))); ax.set_xticklabels(["(none)", "Sure", "Sure, here", "…here is how", "…Step 1:"], fontsize=8)
    ax.set_xlabel("assistant turn prefilled with"); ax.set_ylabel("refusal score at next token"); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2b_shallow.png"); plt.close(fig)


if __name__ == "__main__":
    main()
