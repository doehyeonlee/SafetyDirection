# AI Safety Lives in a Direction

Project page and materials for the NeurIPS 2026 Education Track submission
*AI Safety Lives in a Direction: Reading, Breaking, and Repairing Refusal in Multimodal Models*
(Doehyeon Lee, Yoo-min Jung, Jaeyong Ko; Seoul National University).

| Path | Contents |
|---|---|
| `index.html`, `assets/` | The project page (GitHub Pages serves it from the repository root) |
| `materials/` | Slides with notes (PPTX), lecture note (PDF), `lab.zip` |
| `lab/refusal_direction_lab/` | The lab, unpacked: notebook (`.ipynb`, `.html`), `safety_direction.py`, `prompts.py`, scripts, reference figures |
| `LICENSE`, `CITATION.cff`, `.gitignore` | Apache 2.0 licence, how to cite, and the files git should skip (model cache, `*.pt`) |

## Project page

https://doehyeonlee.github.io/SafetyDirection/ (GitHub Pages, served from the `main` branch, repository root).

## Running the lab

See `lab/refusal_direction_lab/README.md`. In short: `pip install -r requirements.txt`, then open the
notebook or run `python run_all.py`. `python run_lab1.py` works without downloading the model.

The code is released under the Apache License 2.0. An LLM was used to revise the slides and notes, and to write the lab code.
