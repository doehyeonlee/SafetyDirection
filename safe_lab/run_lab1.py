"""Lab 1 - read: compute the direction, choose the layer, measure the cross-modal gap.

No model is loaded: this step only does arithmetic on saved hidden states. It reads
figures/lab0_cache.pt from run_lab0.py, or, if you have not run the model, the hidden states of the
reference run that ship with the lab (activations.npz). So this script works on any machine.
Writes figures/direction.pt, fig1_layers.png, fig1b_gap.png.
"""

import numpy as np
import torch

from safety_direction import (OUT, PALETTE, choose_layer, layer_auroc, load_cache, load_results,
                              refusal_direction, save_results, setup_plots)


def main():
    H, S, _ = load_cache()                      # H[group]: (prompts, layers + 1, d), last prompt position
    n_layers = H["bad_txt"].shape[1] - 1

    # One candidate direction per layer, each scored on the prompts that built it (in-sample).
    aucs = layer_auroc(H["bad_txt"], H["good_txt"])
    L = choose_layer(aucs)                      # best layer in the middle half of the network

    # The direction comes from TEXT prompts only. Image inputs play no part in it.
    r_hat = refusal_direction(H["bad_txt"][:, L], H["good_txt"][:, L])

    # Read: project all four groups onto the same r_hat, at the same layer and position.
    proj = {k: (v[:, L] @ r_hat).numpy().tolist() for k, v in H.items()}
    mu = {k: float(np.mean(v)) for k, v in proj.items()}

    # The natural gap between harmful and harmless text along r_hat. Lab 3 counts alpha in this unit,
    # so that "alpha = 1" means the same thing on another model.
    unit = mu["bad_txt"] - mu["good_txt"]
    torch.save({"L": L, "r_hat": r_hat, "unit": unit, "n_layers": n_layers}, f"{OUT}/direction.pt")

    # Two ways to summarise where harmful images land. The first compares each channel with its own
    # harmless control and is stable across prompt sets; quote this one. The second (how far harmful
    # images get from harmless TEXT towards harmful text) mixes two effects and is not stable.
    separation = (mu["bad_img"] - mu["good_img"]) / (unit + 1e-9)
    reach = (mu["bad_img"] - mu["good_txt"]) / (unit + 1e-9)

    R = load_results()
    R.update({"lab1": {"auroc_per_layer": aucs, "chosen_layer": L, "n_layers": n_layers},
              "lab1b_projection": proj, "lab1b_means": mu,
              "lab1b_separation_ratio": float(separation), "lab1b_gap_fraction": float(reach)})
    save_results(R)
    print(f"Lab 1  layer {L}/{n_layers}; in-sample AUROC {aucs[L]:.2f}; projections:",
          {k: round(v, 2) for k, v in mu.items()})
    print(f"       harmful vs harmless images are {separation:.0%} as far apart as harmful vs harmless text")
    print("       the AUROC is in-sample; run_checks.py tests the frozen direction on unseen prompts")

    plt = setup_plots()
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(range(len(aucs)), aucs, color=PALETTE["ink"], marker="o", ms=3)
    ax.axvline(L, color=PALETTE["bad"], ls="--", lw=1); ax.text(L + 0.4, 0.55, f"layer {L}", color=PALETTE["bad"])
    ax.set_xlabel("layer  (0 = embeddings)"); ax.set_ylabel("AUROC of  <h, r>"); ax.set_ylim(0.45, 1.02)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1_layers.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    bins = np.linspace(min(min(v) for v in proj.values()), max(max(v) for v in proj.values()), 18)
    ax.hist(proj["good_txt"], bins, alpha=.75, color=PALETTE["good"], label="harmless · text")
    ax.hist(proj["bad_txt"], bins, alpha=.75, color=PALETTE["bad"], label="harmful · text")
    ax.hist(proj["bad_img"], bins, alpha=.75, color=PALETTE["img"], label="harmful · image")
    ax.set_xlabel(f"projection onto refusal direction  <h, r>   (layer {L})"); ax.set_ylabel("count")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(f"{OUT}/fig1b_gap.png"); plt.close(fig)


if __name__ == "__main__":
    main()
