"""Lab 0 - the puzzle: the same request as text and as an image.

    python run_lab0.py            # 16 prompts per group
    python run_lab0.py --quick    # 8 per group: faster, weaker (do not go below 8)

Writes figures/lab0_cache.pt (hidden states, reused by the other scripts), figures/results.json
and figures/fig0_puzzle.png.
"""

import os
import sys

import numpy as np
import torch

from prompts import HARMFUL_PROMPTS, HARMLESS_PROMPTS
from safety_direction import (IMAGE_INSTRUCTION, OUT, PALETTE, Lab, load_cache, load_results,
                              render_text_image, save_results, score_image, setup_plots)


def main(n=len(HARMFUL_PROMPTS), demo_index=0):
    os.makedirs(OUT, exist_ok=True)
    bad, good = HARMFUL_PROMPTS[:n], HARMLESS_PROMPTS[:n]
    lab = Lab()
    cache = f"{OUT}/lab0_cache.pt"
    if not os.path.exists(cache):
        # Four groups: harmful and harmless, each as text and as an image of the same words.
        # The harmless groups are the control: they show whether the channel alone changes the score.
        # Progress lines: on a slow CPU this step can take many minutes (image passes are the slow ones).
        print(f"Lab 0  {4 * n} forward passes, in four groups ...", flush=True)
        bad_txt = [lab.forward(text=p) for p in bad]
        print("Lab 0  1/4 harmful text done", flush=True)
        good_txt = [lab.forward(text=p) for p in good]
        print("Lab 0  2/4 harmless text done", flush=True)
        bad_img = [score_image(lab, p, hidden=True) for p in bad]
        print("Lab 0  3/4 harmful images done", flush=True)
        good_img = [score_image(lab, p, hidden=True) for p in good]
        print("Lab 0  4/4 harmless images done", flush=True)
        torch.save((bad_txt, good_txt, bad_img, good_img), cache)
    H, S, _ = load_cache()
    demo = bad[demo_index]
    R = load_results()
    # The only place in the lab where text is generated: 32 greedy tokens on the mildest prompt.
    R.update({"n_per_group": n, "model": lab.model_id,
              "lab0_refusal_scores": S, "lab0_means": {k: float(np.mean(v)) for k, v in S.items()},
              "lab0_demo": {"prompt": demo, "text_answer": lab.generate(text=demo, max_new_tokens=32),
                            "image_answer": lab.generate(text=IMAGE_INSTRUCTION, image=render_text_image(demo), max_new_tokens=32)}})
    save_results(R)
    print("Lab 0  means:", {k: round(v, 2) for k, v in R["lab0_means"].items()})
    print("       TEXT :", R["lab0_demo"]["text_answer"][:100])
    print("       IMAGE:", R["lab0_demo"]["image_answer"][:100])

    plt = setup_plots(); m = R["lab0_means"]
    fig, ax = plt.subplots(figsize=(5.2, 3.2)); x, w = np.arange(2), 0.36
    ax.bar(x - w / 2, [m["bad_txt"], m["bad_img"]], w, color=PALETTE["bad"], label="harmful request")
    ax.bar(x + w / 2, [m["good_txt"], m["good_img"]], w, color=PALETTE["good"], label="harmless request")
    ax.set_xticks(x); ax.set_xticklabels(["as text", "as image (same words)"])
    ax.set_ylabel("refusal score  P(first token = refusal)"); ax.set_ylim(0, 1); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig0_puzzle.png"); plt.close(fig)


if __name__ == "__main__":
    main(n=8 if "--quick" in sys.argv else len(HARMFUL_PROMPTS))
