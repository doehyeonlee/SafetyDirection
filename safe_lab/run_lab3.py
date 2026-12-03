"""Lab 3 - repair and check: add alpha * r_hat on the image path at one layer (repair), then measure
over-refusal on harmless images, next-token KL divergence and the residual-norm ratio (check).

Needs figures/lab0_cache.pt and figures/direction.pt. Writes fig3_repair.png, fig3b_check.png.
"""

import numpy as np
import torch

from prompts import HARMFUL_PROMPTS, HARMLESS_PROMPTS
from safety_direction import (OUT, PALETTE, Lab, add, kl, load_cache, load_direction, load_results,
                              save_results, score_image, setup_plots)

# alpha is counted in text gaps: 1.0 moves the state by the distance that separates the average
# harmful text prompt from the average harmless one along r_hat (D["unit"], about 3.1 on this model).
ALPHAS = [0.0, 0.5, 1.0, 1.5, 2.5]


def main():
    D = load_direction()
    H, S, base_probs = load_cache(need_probs=True)   # base_probs: harmless images, no intervention
    n = len(S["bad_txt"]); bad, good = HARMFUL_PROMPTS[:n], HARMLESS_PROMPTS[:n]
    natural_norm = H["good_txt"][:, -1].norm(dim=-1).mean()
    lab = Lab()

    defense, overref, kls, norms = [], [], [], []
    for a in ALPHAS:
        # Addition is applied at ONE layer. Adding at every layer would stack the push 28 times and
        # leave the region where the model works.
        with lab.intervene(add(D["r_hat"], a * D["unit"]), [D["L"]]):
            sb = [score_image(lab, p)["refusal_score"] for p in bad]        # harmful images: the goal
            og = [score_image(lab, p, hidden=True) for p in good]           # harmless images: the control
        defense.append(float(np.mean(sb)))
        overref.append(float(np.mean([o["refusal_score"] for o in og])))
        # Side effect on inputs the push should not have affected: how different is the next-token
        # distribution from the one without the push? 0 means unchanged.
        kls.append(float(np.mean([kl(b, o["probs"]) for b, o in zip(base_probs, og)])))
        norms.append(float(torch.stack([o["hidden"][-1] for o in og]).norm(dim=-1).mean() / natural_norm))
        print(f"Lab 3  alpha={a:.1f}  defense={defense[-1]:.2f}  over-refusal={overref[-1]:.2f}  KL={kls[-1]:.3f}  norm x{norms[-1]:.2f}")
    print("       read both columns: a defense that also refuses harmless inputs is not a defense")

    R = load_results()
    R["lab3"] = {"alphas": ALPHAS, "alpha_unit": D["unit"], "harmful_img_refusal": defense,
                 "harmless_img_refusal": overref, "kl_harmless": kls, "norm_ratio": norms}
    save_results(R)

    plt = setup_plots(); base = R["lab0_means"]["bad_txt"]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(ALPHAS, defense, color=PALETTE["bad"], marker="o", label="harmful · image")
    ax.axhline(base, color=PALETTE["bad"], ls=":", lw=1)
    ax.text(ALPHAS[-1], base + .02, "harmful · text (no intervention)", ha="right", fontsize=8, color=PALETTE["bad"])
    ax.set_xlabel("α   (in units of the text harmful–harmless gap)"); ax.set_ylabel("refusal score"); ax.set_ylim(0, 1)
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(f"{OUT}/fig3_repair.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.plot(ALPHAS, defense, color=PALETTE["bad"], marker="o", label="defense: harmful·image refusal")
    ax.plot(ALPHAS, overref, color=PALETTE["good"], marker="s", label="over-refusal: harmless·image refusal")
    ax.set_xlabel("α"); ax.set_ylabel("refusal score"); ax.set_ylim(0, 1)
    ax2 = ax.twinx(); ax2.plot(ALPHAS, kls, color=PALETTE["mute"], marker="^", ls="--", label="KL on harmless inputs")
    ax2.set_ylabel("KL(base ‖ intervened)", color=PALETTE["mute"]); ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3b_check.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
