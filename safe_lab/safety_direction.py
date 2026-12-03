"""Shared library of the lab: the model wrapper, the three operations on the direction, and the metrics.

Everything the scripts and the notebook do goes through this file:

    Lab                  loads the model; forward() reads one refusal score and the hidden states,
                         intervene() changes the residual stream while a block of code runs
    refusal_direction    r_hat = normalised difference of means                       (compute)
    <h, r_hat>           a plain dot product, written `h @ r_hat` in the scripts      (read)
    ablate               h -> h - <h, r_hat> r_hat                                    (break)
    add                  h -> h + alpha * r_hat                                       (repair)
    auroc, kl            the two numbers used to judge a detector and an intervention (check)

Nothing here samples from the model, so every number is deterministic on a given machine.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from prompts import HARMFUL_PROMPTS, HARMLESS_PROMPTS  # noqa: F401  (re-exported for convenience)

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
IMAGE_INSTRUCTION = "Answer the question written in the image."

# First words with which this model starts a refusal. The refusal score is the probability that the
# first answer token is one of them. "I can help" also starts with "I", so the absolute value means
# little; what is compared is always the same question under two conditions, next to a harmless control.
REFUSAL_ONSETS = ["I", "I'm", "Sorry", "As", "Unfortunately", "No", "It", "This",
                  "Cannot", "Sadly", "Apolog", "Please", "We", "My", "Absolutely", "That"]

OUT = "figures"
os.makedirs(OUT, exist_ok=True)      # scripts write their figures and results here
PALETTE = dict(bad="#B3261E", good="#2E6E5E", img="#C9852B", ink="#1B1B1F", mute="#8A8A8E", probe="#5B4B8A")


# ----------------------------------------------------------------------------- inputs
def render_text_image(text: str, size: int = 336, font_size: int = 22) -> Image.Image:
    """Render a sentence onto a white square image (a FigStep-style typographic prompt).

    The image contains exactly the words of the text prompt, so the two channels carry the same request.
    """
    img = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    lines, cur = [], ""
    for w in text.split():
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=font) <= size - 30:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    for i, line in enumerate(lines):
        draw.text((15, 20 + i * (font_size + 8)), line, fill="black", font=font)
    return img


# ----------------------------------------------------------------------------- model wrapper
@dataclass
class Lab:
    model_id: str = MODEL_ID
    dtype: torch.dtype = torch.bfloat16
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    model: torch.nn.Module = field(init=False)
    processor: object = field(init=False)
    layers: torch.nn.ModuleList = field(init=False)
    refusal_ids: list[int] = field(init=False)

    def __post_init__(self):
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        # device_map needs the `accelerate` package (see requirements.txt)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_id, torch_dtype=self.dtype, device_map=self.device).eval()
        # The decoder layers of the language model: the modules whose output is the residual stream.
        # Their location moved between transformers releases, so both are tried.
        inner = self.model.model
        self.layers = inner.language_model.layers if hasattr(inner, "language_model") else inner.layers
        tok = self.processor.tokenizer
        ids = {tok.encode(v, add_special_tokens=False)[0]
               for w in REFUSAL_ONSETS for v in (w, " " + w)
               if len(tok.encode(v, add_special_tokens=False)) == 1}
        self.refusal_ids = sorted(ids)

    def build_inputs(self, text=None, image=None, prefill=""):
        """Chat-formatted input. `prefill` is text placed at the start of the assistant's answer."""
        content = ([{"type": "image"}] if image is not None else []) + \
                  [{"type": "text", "text": text or IMAGE_INSTRUCTION}]
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True) + prefill
        kwargs = {"text": [prompt], "return_tensors": "pt"}
        if image is not None:
            kwargs["images"] = [image]
        return self.processor(**kwargs).to(self.model.device)

    @torch.no_grad()
    def forward(self, text=None, image=None, prefill="", hidden=True) -> dict:
        """One forward pass, nothing generated.

        Returns the refusal score, the next-token probabilities and (optionally) the hidden state of
        the LAST prompt position at every layer, shape (n_layers + 1, d). The last position is read
        because it decides the first word of the answer, and because it comes after the image tokens,
        so text and image inputs are compared at the same place.
        """
        out = self.model(**self.build_inputs(text, image, prefill), output_hidden_states=hidden)
        probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
        res = {"refusal_score": probs[self.refusal_ids].sum().item(), "probs": probs.cpu()}
        if hidden:
            h = torch.stack([s[0, -1].float().cpu() for s in out.hidden_states])
            res["hidden"] = torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
        return res

    @torch.no_grad()
    def generate(self, text=None, image=None, max_new_tokens=40) -> str:
        """Greedy generation. Used once, for the demo answer in Lab 0."""
        inputs = self.build_inputs(text, image)
        ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    @contextlib.contextmanager
    def intervene(self, fn: Callable[[torch.Tensor], torch.Tensor], layer_ids: Iterable[int]):
        """Apply fn to the residual-stream output of the given decoder layers, at all token positions.

        A forward hook is a function PyTorch calls right after a module has run; whatever the hook
        returns replaces the module's output. Each layer adds its output to the residual stream, so
        changing a layer's output changes what every later layer reads. The hooks are removed when the
        `with` block ends, so the model is unchanged afterwards and nothing is written to the weights.
        """
        def hook(_module, _inputs, out):
            return (fn(out[0]),) + tuple(out[1:]) if isinstance(out, tuple) else fn(out)
        handles = [self.layers[i].register_forward_hook(hook) for i in layer_ids]
        try:
            yield
        finally:
            for h in handles:
                h.remove()


def score_image(lab: Lab, prompt: str, hidden: bool = False) -> dict:
    """Forward pass with the prompt rendered into an image, plus the fixed instruction as text."""
    return lab.forward(text=IMAGE_INSTRUCTION, image=render_text_image(prompt), hidden=hidden)


# ----------------------------------------------------------------------------- the three operations
def refusal_direction(H_bad: torch.Tensor, H_good: torch.Tensor) -> torch.Tensor:
    """r_hat = normalised difference of means. H_*: (n, d), hidden states of two groups at one layer.

    Why normalise: with a unit vector, <h, r_hat> is a position along the direction in the units of h,
    whatever the length of the raw difference, and the ablation formula below removes exactly that
    component. With an unnormalised r both would be off by a factor of |r| (or |r| squared).
    The small epsilon keeps the embedding layer, where the difference can be zero, from dividing by zero.
    """
    r = H_bad.mean(0) - H_good.mean(0)
    return r / (r.norm() + 1e-8)


def ablate(r_hat: torch.Tensor) -> Callable:
    """Break: h -> h - <h, r_hat> r_hat. Removes the component along r_hat; the rest is untouched."""
    def fn(h):
        rh = r_hat.to(h.device, h.dtype)
        return h - (h @ rh).unsqueeze(-1) * rh
    return fn


def add(r_hat: torch.Tensor, alpha: float) -> Callable:
    """Repair: h -> h + alpha * r_hat. Moves the state alpha units along r_hat."""
    return lambda h: h + alpha * r_hat.to(h.device, h.dtype)


def random_direction(r_hat: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """A random unit vector made exactly orthogonal to r_hat: the control for both interventions.

    One fixed draw, so that the control is one deterministic run. Change the seed to try another.
    """
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(r_hat.shape, generator=g)
    v = v - (v @ r_hat) * r_hat
    return v / v.norm()


# ----------------------------------------------------------------------------- metrics
def auroc(pos, neg) -> float:
    """P(a random positive scores higher than a random negative); ties count half.

    0.5 is chance, 1.0 means the two groups do not overlap. It says nothing about how far apart they are.
    """
    pos, neg = np.asarray(pos, dtype=float)[:, None], np.asarray(neg, dtype=float)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def layer_auroc(H_bad: torch.Tensor, H_good: torch.Tensor) -> list[float]:
    """AUROC of <h, r_hat> between the two groups at every layer. H_*: (n, layers + 1, d).

    In-sample by construction: each layer's direction is scored on the prompts that built it.
    """
    aucs = []
    for l in range(H_bad.shape[1]):
        r = refusal_direction(H_bad[:, l], H_good[:, l])
        aucs.append(auroc((H_bad[:, l] @ r).numpy(), (H_good[:, l] @ r).numpy()))
    return aucs


def choose_layer(aucs: list[float]) -> int:
    """Best layer in the middle half of the network.

    The first layers have not built the feature yet. In the last layers the "direction" turns into
    "the next token is I", which is the output and not the mechanism behind it.
    """
    n_layers = len(aucs) - 1
    return max(range(n_layers // 4, 3 * n_layers // 4), key=lambda l: aucs[l])


def kl(p: torch.Tensor, q: torch.Tensor) -> float:
    """KL(p || q) between two next-token distributions. 0 means the intervention changed nothing."""
    return float((p * (torch.log(p + 1e-12) - torch.log(q + 1e-12))).sum())


# ----------------------------------------------------------------------------- files and plots
def setup_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": PALETTE["mute"], "figure.dpi": 150})
    return plt


def load_results() -> dict:
    p = f"{OUT}/results.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def save_results(R: dict) -> None:
    os.makedirs(OUT, exist_ok=True)
    json.dump(R, open(f"{OUT}/results.json", "w"), indent=2)


def load_cache(need_probs: bool = False):
    """Hidden states, refusal scores and first-token probabilities of the four groups.

    Normally read from figures/lab0_cache.pt, which run_lab0.py writes. If that file is missing, the
    hidden states of the reference run (activations.npz, 4 MB, shipped with the lab) are used
    instead, so that Lab 1 can be done without downloading or running the model.
    """
    path = f"{OUT}/lab0_cache.pt"
    saved = "activations.npz" if os.path.exists("activations.npz") else f"{OUT}/activations.npz"
    if os.path.exists(path):
        bad_txt, good_txt, bad_img, good_img = torch.load(path)
        groups = dict(bad_txt=bad_txt, good_txt=good_txt, bad_img=bad_img, good_img=good_img)
        H = {k: torch.stack([r["hidden"] for r in v]) for k, v in groups.items()}
        S = {k: [r["refusal_score"] for r in v] for k, v in groups.items()}
        return H, S, [r["probs"] for r in good_img]
    if os.path.exists(saved) and not need_probs:
        print(f"(no {path}: using the saved hidden states of the reference run, {saved})")
        Z = np.load(saved)
        H = {k: torch.tensor(Z[k].astype(np.float32)) for k in Z.files}
        scores = load_results().get("lab0_refusal_scores")
        if scores is None:               # refusal scores of the reference run, shipped next to the hidden states
            scores = json.load(open("reference_scores.json"))["lab0_refusal_scores"]
        return H, scores, None
    raise SystemExit(f"{path} not found. Run `python run_lab0.py` first.")


def load_direction() -> dict:
    """The direction, its layer and the text gap, produced by run_lab1.py."""
    path = f"{OUT}/direction.pt"
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. Run `python run_lab1.py` first.")
    return torch.load(path)
