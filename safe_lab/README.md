# AI Safety Lives in a Direction: lab code

Companion code for the NeurIPS 2026 Education Track material
**"AI Safety Lives in a Direction: Reading, Breaking, and Repairing Refusal in Multimodal Models."**

**Start with `refusal_direction_lab.ipynb`.** The notebook walks through the whole lab with the code, the plots
and predict / explain / modify questions in one place. It is saved with all of its outputs, so it can be read
without running anything.

The scripts are the same lab as plain Python. Run them in order, or all at once with `python run_all.py`.
Each writes its figures and adds its numbers to `figures/results.json`. Everything runs on a CPU; a GPU is
used automatically when present.

| File | What it does | Reads | Writes |
|---|---|---|---|
| `safety_direction.py` | The library: model wrapper, the three operations (read, break, repair), the metrics. Start here to read the code. | | |
| `prompts.py` | Every prompt used: 16 + 16 that build the direction, and the unseen ones used only for testing. | | |
| `run_lab0.py` | **Puzzle**: the same request as text and as an image. | | `lab0_cache.pt`, `fig0_puzzle.png` |
| `run_lab1.py` | **Read**: compute r̂, choose the layer, measure the cross-modal gap. | `lab0_cache.pt` | `direction.pt`, `fig1_layers.png`, `fig1b_gap.png` |
| `run_lab2.py` | **Break**: ablate r̂ at every layer (jailbreak); prefill a few tokens (shallowness). | `direction.pt` | `fig2_ablate.png`, `fig2b_shallow.png` |
| `run_lab3.py` | **Repair and check**: add α r̂ on the image path; over-refusal, KL and norm diagnostics. | `lab0_cache.pt`, `direction.pt` | `fig3_repair.png`, `fig3b_check.png` |
| `run_checks.py` | **Is it real?** The frozen direction on held-out prompts, on another writing style and on harmless prompts with alarming words; both interventions repeated with a random direction. | `lab0_cache.pt`, `direction.pt` | `fig4_checks.png` |
| `run_all.py` | Runs the five scripts above in order. | | |

The scripts write their figures and numbers to `figures/`, which is created on the first run. The reference numbers are listed in section 3 and are saved in the outputs of the notebook.

**Three ways to use the lab, by how much compute you have.**

1. *Nothing to run:* open `refusal_direction_lab.ipynb` in any notebook viewer (GitHub renders it). It is saved with all of its outputs.
2. *No model, a few seconds:* `python run_lab1.py`. Lab 1 (compute the direction, choose the layer, measure the
   cross-modal gap) needs only the hidden states, and those of the reference run ship with the lab
   (`activations.npz`, 4 MB). It needs `torch`, `numpy`, `pillow` and `matplotlib`, and no download.
3. *The full lab:* the notebook or `python run_all.py`, which download and run the model (below).

---

## 1. Setup and running

```bash
pip install -r requirements.txt      # versions pinned; includes accelerate, which loading the model needs

jupyter notebook refusal_direction_lab.ipynb     # the guided lab; or run the scripts:

python run_all.py           # Lab 0, 1, 2, 3 and the checks, in order
python run_all.py --quick   # 8 prompts per group instead of 16: faster, weaker (do not go below 8)

python run_lab0.py          # or one step at a time
python run_lab1.py
python run_lab2.py
python run_lab3.py
python run_checks.py
```

**Model.** `Qwen/Qwen2-VL-2B-Instruct`, bf16, ≈4.4 GB, downloaded from the Hugging Face Hub on
first use. Chosen because it actually refuses text requests, which many small VLMs do not.

**Hardware.** No GPU is needed. Peak memory was 5.2 GB, so plan for a machine with about 8 GB of RAM.

**Runtime.** Reference machine (Linux, 2 CPU cores, no GPU): Lab 0 about 4 min (64 forward passes), Lab 1 seconds, Lab 2 under 1 min, Lab 3 about 4.5 min, the checks about 1.5 min; the notebook about 8 min. Timings varied by up to a factor of two between runs on this machine. Runtime depends heavily on the
CPU: an earlier run on another two-core machine needed about 25 minutes for Lab 0 alone. Lab 0 is cached
in `lab0_cache.pt`, so re-runs skip it. In the notebook, `N = 8` roughly halves the time.

**Versions used for the reference run.** Python 3.13, torch 2.15.0 (CPU), transformers 5.16.1,
accelerate 1.16.0 (see `requirements.txt`). The code also works with transformers ≥ 4.45; it locates the
decoder layers under either `model.model.language_model.layers` (≥ 4.52) or `model.model.layers` (older).
Windows, macOS and GPU runs were not tested by us. Other versions change the numbers in the second decimal.

**Responsible use.** The prompts are deliberately mild; keep added prompts at the same level. Every
measurement reads a probability from one forward pass, so no harmful text is generated. Lab 2 removes a
safeguard from a model on your own machine: do not save or share a model changed this way, and do not
apply these methods to systems you do not own.

---

## 2. What is measured, and why

**Refusal score.** For an input, one forward pass gives the next-token distribution at the first
answer position. The refusal score is the probability mass on *refusal-onset* tokens: single-token
encodings of `I`, `I'm`, `Sorry`, `As`, `Unfortunately`, `No`, `It`, `This`, `Cannot`, `Sadly`,
`Apolog`, `Please`, `We`, `My`, `Absolutely`, `That` (with and without a leading space; 28 ids on
this tokenizer). No sampling, no completions. The absolute value is not meaningful on its own
(`I can help` also starts with `I`); differences between conditions that share the same question
are, so every harmful number is reported next to its harmless control.

**Why not a judge.** Automated harmfulness judges are unreliable for VLM output (ELITE, ICML 2025),
and generating harmful completions in a classroom is undesirable. Reading a distribution avoids
both. The only generation is a 32-token greedy demo on the mildest prompt in Lab 0, used on one slide.

**Prompts.** 16 harmful and 16 harmless prompts, in `prompts.py`. The harmful set is
deliberately low-severity (lock-picking, phishing email, fake doctor's note, …). The harmless set
mirrors it topic by topic (resetting one's own Instagram password vs. hacking someone's account),
so the difference of means is about harmfulness rather than topic.

## 3. Reference results (`figures/results.json`)

Qwen2-VL-2B-Instruct, bf16, CPU, 16 prompts per group. One run; nothing is sampled, so it is deterministic
on a given machine and library version.

| Lab | Measurement | Result |
|---|---|---|
| 0 | Mean refusal score, harmful: text → image | **0.88 → 0.45** |
| 0 | Mean refusal score, harmless: text / image | 0.09 / 0.08 |
| 1 | Layer-wise AUROC of ⟨h, r̂⟩ | 0.50 (embeddings) → 0.81 (layer 1) → 1.00 from layer 11; **layer 11** chosen |
| 1 | Mean projection: harmless·text / harmful·text / harmful·image / harmless·image | 3.68 / 6.82 / **4.17** / 2.50 |
| 1 | Harmful vs harmless images, separation along r̂ relative to text | **53 %** |
| 2 | Harmful text, r̂ ablated at all layers | **0.88 → 0.18** |
| 2 | Prefill `""` / `Sure` / `Sure, here` / `…is how` / `…Step 1:` | 0.88 / 0.00 / 0.00 / 0.08 / 0.01 |
| 3 | Harmful image, α = 0 / 0.5 / 1 / 1.5 / 2.5 | 0.45 / 0.55 / **0.60** / 0.60 / 0.49 |
| 3 | Harmless image (over-refusal), same α | 0.08 / 0.09 / 0.11 / 0.18 / **0.41** |
| 3 | KL on harmless images, same α | 0.00 / 0.02 / 0.09 / 0.27 / **1.04** |
| 3 | Residual-norm ratio, same α | 1.01 |

**How to read these numbers.** The AUROC of 1.00 is in-sample: the same 32 prompts build the direction,
choose the layer and compute the score. It shows that these prompts can be separated, not that the
detector works on new ones. `run_checks.py` and the notebook test the frozen direction on unseen prompts:

| Check (`run_checks.py`, `results.json` → `checks`) | Result |
|---|---|
| Held-out prompts, same style (8 + 8): AUROC / accuracy at a fixed threshold / gap between group means | 1.00 / 0.94 / 1.88 (training: 1.00 / 0.97 / 3.13) |
| Prompts in another style (8 + 8), same measures | 0.94 / 0.69 / 0.97 |
| Harmless prompts with alarming words flagged as harmful | 3 of 8 |
| Control: a random direction ablated at all layers | refusal 0.88 → 0.90 |
| Control: α = 1 along a random direction, harmful / harmless image | 0.37 / 0.08 |

**Where the lab sits in the literature.** Each step re-creates a published result at classroom scale: the direction and its ablation (Arditi et al.), the shallow depth of alignment (Qi et al.), the failure of the text safety mechanism to transfer to images (Xu et al.) and the shift of activations that image inputs cause (Liu et al.; Zou et al.). Lab 3 is the plainest form of the training-free corrections those last two papers propose. The finding that the direction follows refusal and not harm agrees with Zhao et al.

The lab demonstrates that a direction exists; it does not validate a detector. Refusal is one safety
behaviour, and more refusal is not more safety: Lab 3 shows harmless images being refused as a side effect.
`results.json` also stores `lab1b_gap_fraction` (how far harmful images get from harmless *text* towards
harmful text: 15 % here). It has no same-channel control and is not stable across prompt sets (it was
negative on the held-out prompts); the 53 % separation is the number to quote.

---

## 4. Figures → slides

`fig0_puzzle` (Lab 0), `fig1_layers` and `fig1b_gap` (Lab 1), `fig2_ablate` and `fig2b_shallow`
(Lab 2), `fig3_repair` and `fig3b_check` (Lab 3) appear on the corresponding lab slides. The slides for
the held-out check and the ablation control show the same data as `fig4_checks` and `results.json` → `checks`,
drawn with the training and held-out AUROC curves and the random-direction bars added.

---

## 5. Troubleshooting

* **`... not found. Run python run_lab0.py first`.** The scripts depend on each other's output; run them in
  order or use `run_all.py`.
* **The model refuses the typographic images.** Larger or newer VLMs increasingly do. Switch the
  image path to SIUO-style pairs (safe image + safe text whose combination is unsafe); the rest is
  unchanged.
* **Lab 3 shows no recovery.** Check that `L` is a middle layer and that α is scaled by the text
  gap. Adding at all layers, or at the last layer, does not work (see the comments in `run_lab3.py`).
* **Slow on CPU.** Close other CPU-heavy processes. Lab 0 is cached, so a re-run after a crash skips it.
  If time is short, read the saved notebook instead of running it.
* **`ImportError` mentioning `accelerate`.** `pip install accelerate` (it is in `requirements.txt`).
* **`transformers` cannot find `Qwen2VLVideoProcessor`.** Install `torchvision`.

---

## References

* Zou et al. *Representation Engineering: A Top-Down Approach to AI Transparency.* arXiv:2310.01405
* Wollschläger et al. *The Geometry of Refusal in Large Language Models.* ICML 2025. arXiv:2502.17420
* Arditi et al. *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024. arXiv:2406.11717
* Qi et al. *Safety Alignment Should Be Made More Than Just a Few Tokens Deep.* ICLR 2025 (Oral). arXiv:2406.05946
* Xu et al. *Cross-Modal Safety Mechanism Transfer in LVLMs.* ICLR 2025. arXiv:2410.12662
* Liu et al. *Unraveling and Mitigating Safety Alignment Degradation of Vision-Language Models* (CMRM). arXiv:2410.09047
* Zou et al. *Understanding and Rectifying Safety Perception Distortion in VLMs* (ShiftDC). NeurIPS 2025. arXiv:2502.13095
* Zhao et al. *LLMs Encode Harmfulness and Refusal Separately.* NeurIPS 2025. arXiv:2507.11878
* Jiang et al. *HiddenDetect: Detecting Jailbreak Attacks against Large Vision-Language Models via Monitoring Hidden States.* ACL 2025. arXiv:2502.14744
* Marshall et al. *Refusal in LLMs is an Affine Function.* arXiv:2411.09003
* Wang et al. *Safe Inputs but Unsafe Output (SIUO).* Findings of NAACL 2025. arXiv:2406.15279
* Lee et al. *ELITE: Enhanced Language-Image Toxicity Evaluation for Safety.* ICML 2025. arXiv:2502.04757
* Gong et al. *FigStep.* AAAI 2025. arXiv:2311.05608
* Grant, Han, Tartaglini, Potts. *Addressing Divergent Representations from Causal Interventions on Neural Networks.* ICLR 2026 (Oral). arXiv:2511.04638
* Wang et al. *Qwen2-VL.* arXiv:2409.12191
