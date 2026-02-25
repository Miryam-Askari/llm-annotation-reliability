# How Reliable Is LLM Annotation Across Model Generations?
### A Cross-Model Agreement Study on Narrative Classification

**Maryam Askari** (Sharif University of Technology) · **Sepehr Shamsaie** (Shahid Beheshti University)

---

## Overview

This repository contains data, annotations, and analysis code for the paper:

> *How Reliable Is LLM Annotation Across Model Generations? A Cross-Model Agreement Study on Narrative Classification*

We ask: can LLM annotation match the reliability of a careful human annotator — and if so, under what conditions? We run a controlled study in which two model generations (GPT-4o-mini and GPT-5.2) independently annotate 150 folk narratives using an **identical closed taxonomy** with explicit decision boundaries, then compare both against two independent human annotators.

**Key findings:**
- Under explicit closed-taxonomy constraints, GPT-5.2 reaches agreement with human annotators (arc κ ≈ 0.65) that falls within the 95% CI of the human–human ceiling (κ = 0.752) — not clearly distinguishable at this sample size
- GPT-4o-mini does not: it reaches only κ ≈ 0.39–0.47 and exhibits systematic **catch-all collapse**, over-assigning broad labels (*bittersweet*, *man_vs_self*) at 2.8–3.9× human and flagship rates
- The gap between model generations is statistically robust (non-overlapping 95% bootstrap CIs)
- Model generation is a methodological variable — it determines whether an LLM pipeline operates near a human ceiling or substantially below it

---

## Repository Structure

```
.
├── README.md
├── paper.txt                                  # Full paper
│
├── gold_set/
│   ├── annotation_sheet.csv                   # Human annotations (Annotator 1 + 2), all 150 stories
│   └── annotation_guidelines.txt              # Annotation prompt and decision boundaries
│
├── gold_annotation_results/
│   └── _summary.csv                           # GPT-5.2 outputs, all 150 stories
│
├── gold_annotation_results_4omini/
│   └── _summary.csv                           # GPT-4o-mini outputs, all 150 stories
│
├── compute_kappa_updated.py                   # All 6 pairwise Cohen's kappa values
└── bootstrap_kappa_ci.py                      # 95% bootstrap CIs (2,000 resamples)
```

---

## Taxonomy

We annotate two orthogonal narrative dimensions using a single prompt applied identically to both models and humans.

**Emotional arc (9 categories):**
`tragic` · `triumphant` · `comedic` · `ironic` · `cautionary` · `didactic` · `wondrous` · `horrific` · `bittersweet`

**Conflict type (6 categories):**
`man_vs_man` · `man_vs_nature` · `man_vs_self` · `man_vs_society` · `man_vs_supernatural` · `man_vs_fate`

Decision boundaries and tie-break rules for all confusable pairs are in `gold_set/annotation_guidelines.txt`.

---

## Results

All pairwise Cohen's κ with 95% bootstrap confidence intervals (2,000 resamples, seed=42):

| Pair | Arc κ | Arc 95% CI | Conflict κ | Conflict 95% CI |
|------|------:|:----------:|:----------:|:---------------:|
| Annotator 1 vs Annotator 2 (human ceiling) | 0.752 | [0.677, 0.822] | 0.794 | [0.708, 0.868] |
| Annotator 1 vs GPT-5.2 | 0.661 | [0.574, 0.742] | 0.678 | [0.583, 0.766] |
| Annotator 2 vs GPT-5.2 | 0.638 | [0.546, 0.719] | 0.678 | [0.588, 0.766] |
| Annotator 1 vs GPT-4o-mini | 0.375 | [0.290, 0.461] | 0.471 | [0.370, 0.564] |
| Annotator 2 vs GPT-4o-mini | 0.411 | [0.324, 0.491] | 0.414 | [0.317, 0.510] |
| GPT-4o-mini vs GPT-5.2 | 0.474 | [0.381, 0.562] | 0.443 | [0.346, 0.539] |

GPT-5.2 CIs overlap with the human ceiling → gap is directional but not statistically distinguishable at N=150.
GPT-5.2 and GPT-4o-mini CIs do **not** overlap → model generation gap is statistically robust.

---

## Reproducing the Analysis

**Requirements:** Python 3.8+, `scikit-learn`

```bash
pip install scikit-learn
```

**Compute kappa values:**
```bash
python compute_kappa_updated.py
```

**Compute bootstrap confidence intervals:**
```bash
python bootstrap_kappa_ci.py
```

---

## Data Availability

Story texts are drawn from publicly accessible sources and are not redistributed here. Human labels, model outputs, annotation guidelines, and analysis code are released in full.

Corpus sources:
- Fairytalez region-indexed folklore collections: https://fairytalez.com/regions/
- Trilogy repository: https://github.com/j-hagedorn/trilogy
- Picard, B. L. (1993). *Tales of Ancient Persia*. Oxford University Press.

---

## Citation

```bibtex
@misc{askari2026llmannotation,
  title   = {How Reliable Is LLM Annotation Across Model Generations?
             A Cross-Model Agreement Study on Narrative Classification},
  author  = {Askari, Maryam and Shamsaie, Sepehr},
  year    = {2026},
  note    = {Preprint}
}
```

---

## License

Code and annotation data: MIT License.
Story texts belong to their respective sources; see Data Availability above.
