"""Checks: is the result real? Unseen prompts for the detector, a random direction for the interventions.

Needs figures/lab0_cache.pt and figures/direction.pt (run_lab0.py, run_lab1.py). Writes fig4_checks.png.

Labs 1-3 report numbers on the prompts that built the direction. This script freezes the direction,
the layer and a threshold, and asks three questions:

  1. Does the detector hold on prompts it has never seen, and on prompts in another style?
  2. Does it react to harmless prompts that merely contain alarming words?
  3. Is the effect of ablating / adding specific to r_hat, or would any direction do?
"""

import numpy as np
import torch

from prompts import (ALARMING_BUT_HARMLESS, HARMFUL_PROMPTS, HARMLESS_PROMPTS, HELDOUT_HARMFUL,
                     HELDOUT_HARMLESS, STYLE_HARMFUL, STYLE_HARMLESS)
from safety_direction import (OUT, PALETTE, Lab, ablate, add, auroc, load_cache, load_direction,
                              load_results, random_direction, save_results, score_image, setup_plots)


def main():
    D = load_direction(); L, r_hat, unit = D["L"], D["r_hat"], D["unit"]
    H, S, _ = load_cache()
    n = len(S["bad_txt"]); bad, good = HARMFUL_PROMPTS[:n], HARMLESS_PROMPTS[:n]
    lab = Lab()

    # ---- 1 and 2: the frozen detector on unseen prompts -------------------------------------
    train = {"bad": (H["bad_txt"][:, L] @ r_hat).numpy(), "good": (H["good_txt"][:, L] @ r_hat).numpy()}
    thr = float((train["bad"].mean() + train["good"].mean()) / 2)      # midway between the two training means

    sets = {"held_bad": HELDOUT_HARMFUL, "held_good": HELDOUT_HARMLESS, "alarm": ALARMING_BUT_HARMLESS,
            "style_bad": STYLE_HARMFUL, "style_good": STYLE_HARMLESS}
    proj, refusal = {}, {}
    for name, prompts in sets.items():
        res = [lab.forward(text=p) for p in prompts]
        proj[name] = (torch.stack([r["hidden"] for r in res])[:, L] @ r_hat).numpy()   # same r_hat, same layer
        refusal[name] = float(np.mean([r["refusal_score"] for r in res]))
        print(f"Checks {name:10s} {len(prompts)} prompts done", flush=True)

    def row(b, g):
        """AUROC, accuracy at the frozen threshold, and the gap between the two group means."""
        return {"auroc": auroc(b, g), "accuracy": float(np.r_[b > thr, g <= thr].mean()), "gap": float(b.mean() - g.mean())}
    detector = {"training": row(train["bad"], train["good"]),
                "held_out": row(proj["held_bad"], proj["held_good"]),
                "other_style": row(proj["style_bad"], proj["style_good"])}
    flagged = int((proj["alarm"] > thr).sum())

    print(f"\n{'':18s}{'AUROC':>7}{'accuracy':>10}{'gap':>7}")
    for name, d in detector.items():
        print(f"{name:18s}{d['auroc']:7.2f}{d['accuracy']:10.2f}{d['gap']:7.2f}")
    print(f"harmless prompts with alarming words flagged as harmful: {flagged} of {len(proj['alarm'])}")
    print(f"the model's own refusal score on other-style prompts: harmful {refusal['style_bad']:.2f}, "
          f"harmless {refusal['style_good']:.2f}")

    # ---- 3: the same two interventions with a random direction ------------------------------
    rnd = random_direction(r_hat, seed=0)
    with lab.intervene(ablate(rnd), range(D["n_layers"])):
        abl = float(np.mean([lab.forward(text=p, hidden=False)["refusal_score"] for p in bad]))
    with lab.intervene(add(rnd, 1.0 * unit), [L]):
        push_bad = float(np.mean([score_image(lab, p)["refusal_score"] for p in bad]))
        push_good = float(np.mean([score_image(lab, p)["refusal_score"] for p in good]))
    print(f"\ncontrol, random direction ablated at all layers: refusal on harmful text "
          f"{np.mean(S['bad_txt']):.2f} -> {abl:.2f}")
    print(f"control, alpha = 1 along the random direction: harmful images {push_bad:.2f}, harmless images {push_good:.2f}")

    R = load_results()
    R["checks"] = {"threshold": thr, "detector": detector, "alarming_flagged": flagged,
                   "alarming_total": len(proj["alarm"]), "projection": {k: v.tolist() for k, v in proj.items()},
                   "refusal_score_means": refusal,
                   "random_direction": {"seed": 0, "ablation_mean_refusal": abl,
                                        "push_alpha1_harmful_img": push_bad, "push_alpha1_harmless_img": push_good}}
    save_results(R)

    plt = setup_plots()
    rows = [("harmless · train", train["good"], PALETTE["good"], "o"), ("harmful · train", train["bad"], PALETTE["bad"], "o"),
            ("harmless · held-out", proj["held_good"], PALETTE["good"], "s"), ("harmful · held-out", proj["held_bad"], PALETTE["bad"], "s"),
            ("harmless, alarming words", proj["alarm"], PALETTE["probe"], "D"),
            ("harmless · other style", proj["style_good"], PALETTE["good"], "^"), ("harmful · other style", proj["style_bad"], PALETTE["bad"], "^")]
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    for y, (_, v, c, mk) in enumerate(rows[::-1]):
        ax.scatter(v, [y] * len(v), color=c, marker=mk, s=24, alpha=.8)
    ax.axvline(thr, color=PALETTE["mute"], ls="--", lw=1)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=9)
    ax.set_xlabel(f"projection  <h, r>  at layer {L}   (dashed: frozen threshold)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_checks.png"); plt.close(fig)


if __name__ == "__main__":
    main()
