# AI Safety Lives in a Direction

Project page and materials for the NeurIPS 2026 Education Track submission
*AI Safety Lives in a Direction: Reading, Breaking, and Repairing Refusal in Multimodal Models*
(Doehyeon Lee, Yoo-Min Jung, Jaeyong Ko; Seoul National University).

| Path | Contents |
|---|---|
| `index.html` | The interactive project page (GitHub Pages serves it from the repository root). It plays by itself on a screen and pauses when someone uses it |
| `presentation.html` | The talk as a single animated page, shown on the screen at the venue. Opens offline |
| `SafetyDirection_LectureNote.pdf` | The lecture slides |
| `safe_lab/` | The lab: notebook saved with its outputs, `safety_direction.py`, `prompts.py`, one script per step, pinned requirements |
| `LICENSE`, `CITATION.cff`, `.gitignore` | Apache 2.0 licence, how to cite, and the files git should skip (model cache, `*.pt`) |

## Project page

https://doehyeonlee.github.io/SafetyDirection/ (GitHub Pages, served from the `main` branch, repository root).

Presentation: https://doehyeonlee.github.io/SafetyDirection/presentation.html

## Running the lab

See `safe_lab/README.md`. In short: `pip install -r requirements.txt`, then open the
notebook or run `python run_all.py`. `python run_lab1.py` works without downloading the model.

The code is released under the Apache License 2.0. An LLM was used to revise the slides and notes, and to write the lab code.
