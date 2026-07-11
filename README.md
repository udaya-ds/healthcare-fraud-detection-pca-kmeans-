# Healthcare Fraud & Irregularity Detection — Category-Based Clustering

![Python](https://img.shields.io/badge/python-3.11-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.5-orange)
![License](https://img.shields.io/badge/license-MIT-green)

An unsupervised machine learning pipeline that flags patients — and by
extension healthcare providers — whose billing profile in an OBGYN
outpatient claims dataset deviates from the norm, as a practical, explainable
first pass for prioritizing manual fraud / utilization review.

Claims are aggregated by clinical category (Consultation / Obstetrics /
Delivery / Gynaecology) via a process-mining mapping, then clustered with
K-Means fit directly on the original scaled feature space (not PCA-reduced
— see *Methodology notes* below for why that choice matters).

## Why unsupervised learning?

Fraud/irregularity labels are almost never available in real claims data —
you rarely know in advance which claims were fraudulent. This project shows
how to surface **candidates for review** using only the structure of the
billing data itself: category aggregation + K-Means for segmentation +
distance-from-centroid as an outlier score.

## Dataset

`data/OBGYN_practice_dataset.csv` — 52,193 claim lines / 9,263 patients / 4
providers / 59 distinct procedure types. Each row is one billed procedure:
`person_id`, `procedure_date`, `procedure_concept_id`, `concept_name`,
`amount`, `total_paid`, `provider_id`, `provider_name`.

`data/OBGYN_categories_v2.csv` — maps each `procedure_concept_id` to one of
4 process-mining categories (Consultation / Obstetrics / Delivery /
Gynaecology).

**Neither raw data file is included in this repo** — both are sourced from
a licensed course and aren't redistributed here. Full schemas, summary
statistics, and instructions for reproducing the pipeline with your own
copies are documented in [`data/README.md`](data/README.md).

## Pipeline

| Step | What happens |
|---|---|
| 1-2. Merge + pivot | Claims merged with the process-mining category mapping, pivoted to per-patient claim counts by category (4 features: Consultation, Obstetrics, Delivery, Gynaecology) |
| 3. Scale | Standardized — even same-unit (count) features need this, since variance differs a lot across categories (Delivery is rare, Consultation near-universal) |
| 4. K-Means | Fit **directly on the original scaled 4D space** (k=4) — not on PCA output. See *Methodology notes* below |
| 5. PCA | Computed separately, purely for 2D visualization of the 4D clusters |
| 6. Outlier metric | Distance to nearest centroid, computed in the original 4D scaled space via `kmeans.transform()` |
| 7. Cluster naming | Named by total **dollars paid** per category: *Complex gyn*, *OB*, *Simple gyn*, *last minute deliveries* |
| 8-9. Pivots | Cluster × category and provider × cluster total-paid pivots, with relative (%) visualizations |
| 10. Distance bucketing | Patients bucketed into Category 1 (<1.5) / Category 2 (1.5-3) / Category 3 (>3) by distance from centroid; providers flagged where Category 2 > 10% AND Category 3 > 3% of their patients |
| 10b. Fraud review shortlist | Top 10 most deviant patients at the flagged provider, ranked by distance from centroid — aggregated data only (no claim detail), safe to keep as a reproducible output |
| 11. Deep dive | Top 3 most deviant patients at the flagged provider manually reviewed against full claim history |

## Key results

- **East Westfield Health Services** is the only provider clearing both
  flagging thresholds (12.80% Category 2, 3.58% Category 3).
- The top 10 fraud-review shortlist (`outputs/results/fraud_review_shortlist_top10.csv`)
  is topped by patient 19006 at distance 14.13 — more than 1.5x farther
  from centroid than the next-closest patient.
- The deep-dive surfaced concrete billing irregularities:
  - A labor-specific procedure ("Intrapartum monitoring") billed on 18
    consecutive days, often duplicated 2-7 times on the same day (27 extra
    duplicate claims total), with the actual delivery only occurring on
    the final day.
  - A patient with follow-up consultations clustered abnormally close
    together (1-3 day gaps vs. the typical 2-4 week antenatal spacing).
  - A "Curettage, postpartum" procedure billed with **zero delivery claims**
    anywhere in the patient's history, plus three separate "New patient
    consultation" codes for the same person.

## Methodology notes: clustering on PCA output vs. original scaled space

An earlier version of this pipeline clustered on 2D PCA output instead of
the original scaled space. Both are valid designs, but they're not
interchangeable — quantifying the difference on this data:

| | PCA-space clustering | Original-space clustering (used here) |
|---|---|---|
| Cluster assignment agreement | — | **89.7%** (10.3% of patients assigned differently) |
| Top-10 outlier overlap | — | **60%** (4 of 10 "worst" patients differ) |
| Correlation between distance metrics | — | **0.853** |
| Provider flagging at 10%/3% thresholds | No provider qualifies | East Westfield qualifies cleanly |

**Takeaway:** clustering on PCA output discards the variance the 2
components don't capture (~18% here) before clustering ever happens.
Clustering on the original scaled space uses 100% of the feature variance,
at the cost of losing the "cluster directly in the space you'll visualize"
convenience. Neither is "wrong," but they're genuinely different pipeline
designs that can change which patients/providers get flagged — worth
stating explicitly rather than treating "PCA then cluster" as a default
that doesn't need justifying.

## Repo structure

```
├── data/
│   ├── OBGYN_practice_dataset.csv       # gitignored — see data/README.md
│   ├── OBGYN_categories_v2.csv          # gitignored — see data/README.md
│   └── README.md                        # schemas + how to reproduce
├── notebooks/
│   └── category_based_analysis.ipynb    # narrative walkthrough, fully executed
├── src/
│   ├── category_based_analysis.py       # end-to-end script
│   └── build_category_notebook.py       # generates the notebook above
├── outputs/
│   ├── plots/                           # saved charts
│   └── results/                         # CSV outputs (aggregated/derived only — see data/README.md)
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## Run it yourself

```bash
git clone <your-repo-url>
cd healthcare-fraud-detection-pca-kmeans
pip install -r requirements.txt
python src/category_based_analysis.py
```

The notebook `notebooks/category_based_analysis.ipynb` is already executed
with all outputs baked in — view it directly on GitHub, no local Jupyter
install needed. If you want to regenerate or interactively re-run it
yourself, see the note in `requirements.txt` about installing `notebook` /
`ipykernel` separately (the full `jupyter` metapackage can hit a Windows
long-path install error).

## Important caveat

This pipeline surfaces **statistical candidates** for review — it does not
prove fraud. Legitimate complex cases (e.g. high-risk pregnancies) will also
appear as outliers and must be adjudicated by a clinical or fraud reviewer
before any action is taken. This is designed as a **triage / prioritization**
tool, not an automated fraud determination system.

## Relevance to production ML engineering

This project mirrors core responsibilities of a data-pipeline / ML
engineering role: building repeatable feature-engineering pipelines from raw
multi-source data, applying dimensionality reduction and feature
selection techniques, training and validating unsupervised models,
interpreting model output for non-technical stakeholders, and delivering
statistically grounded, actionable business outcomes.

## License

Released under the [MIT License](LICENSE).
