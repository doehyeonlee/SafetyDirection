# AI Safety Lives in a Direction

Project page and materials for the NeurIPS 2026 Education Track paper
*AI Safety Lives in a Direction: Reading, Breaking, and Repairing Refusal in Multimodal Models*
(Doehyeon Lee, Yoo-Min Jung, Jaeyong Ko; Seoul National University).

| Path | Contents |
|---|---|
| `index.html` | The interactive project page |
| `presentation.html` | The talk as a single animated page |
| `SafetyDirection_LectureNote.pdf` | The lecture slides |
| `safe_lab/` | The lab: notebook saved with its outputs, `safety_direction.py`, `prompts.py`, one script per step, pinned requirements |

## Project page

https://doehyeonlee.github.io/SafetyDirection/

Presentation: https://doehyeonlee.github.io/SafetyDirection/presentation.html

## Running the lab

See `safe_lab/README.md`. In short: `pip install -r requirements.txt`, then open the
notebook or run `python run_all.py`. `python run_lab1.py` works without downloading the model.

## Citation

```bibtex
@inproceedings{lee2026ai,
  title={{AI} Safety Lives in a Direction: Reading, Breaking, and Repairing Refusal in Multimodal Models},
  author={Doehyeon Lee and Yoo-Min Jung and Jaeyong Ko},
  booktitle={NeurIPS 2026 Education Track},
  year={2026},
  url={https://openreview.net/forum?id=uojLjpDKIV}
}
```

## License

The code is released under the Apache License 2.0. An LLM was used to revise the slides and notes, and to write the lab code.
