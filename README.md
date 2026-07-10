# Healthcare Fraud & Irregularity Detection — PCA + K-Means

![Python](https://img.shields.io/badge/python-3.11-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.5-orange)
![License](https://img.shields.io/badge/license-MIT-green)

An unsupervised machine learning pipeline that flags patients — and by
extension healthcare providers — whose billing profile in an OBGYN
outpatient claims dataset deviates from the norm, as a practical, explainable
first pass for prioritizing manual fraud / utilization review.

This repo contains **two complementary approaches**, both converging on the
same flagged provider from independently constructed feature sets:

1. **Statistical features approach** (`src/fraud_detection_pipeline.py`) —
   10 generic billing statistics per patient (total paid, claim count,
   payment variability, etc.), PCA → K-Means on the PCA output.
2. **Category-based approach** (`src/category_based_analysis.py`) — claims
   aggregated by clinical category (Consultation/Obstetrics/Delivery/
   Gynaecology) via a process-mining mapping, K-Means fit directly on the
   original scaled feature space (not PCA-reduced — see *Methodology notes*
   below for why that choice matters).

> Companion project: a supervised learning + SQL + deployment project on the
> same dataset (predicting delivery mode) is in progress, targeting the
> remaining requirements — SQL, cross-validated model training, production
> deployment — from the same job description.

## Why unsupervised learning?

Fraud/irregularity labels are almost never available in real claims data —
you rarely know in advance which claims were fraudulent. This project shows
how to surface **candidates for review** using only the structure of the
billing data itself: PCA for dimensionality reduction + K-Means for
segmentation + distance-from-centroid as an outlier score.

## Dataset

`data/OBGYN_practice_dataset.csv` — 52,193 claim lines / 9,263 patients / 4
providers / 59 distinct procedure types. Each row is one billed procedure:
`person_id`, `procedure_date`, `procedure_concept_id`, `concept_name`,
`amount`, `total_paid`, `provider_id`, `provider_name`.

`data/OBGYN_categories_v2.csv` — maps each `procedure_concept_id` to one of
4 process-mining categories (Consultation / Obstetrics / Delivery /
Gynaecology), used by the category-based approach.

**Neither raw data file is included in this repo** — both are sourced from
a licensed course and aren't redistributed here. Full schemas, summary
statistics, and instructions for reproducing the pipelines with your own
copies are documented in [`data/README.md`](data/README.md).

## Approach 1: Statistical features (`fraud_detection_pipeline.py`)

| Step | What happens |
|---|---|
| 1. Data prep | Claim-line data is aggregated to **one row per patient**, engineering 10 numeric billing features (total paid, claim count, visit count, payment variability, procedure breadth, etc.) |
| 2. PCA | The 10 standardized features are reduced to 2 principal components (~75% of variance retained), enabling visualization |
| 3. K-Means | Patients are clustered on the 2 PCs (k chosen via elbow + silhouette score) |
| 4. Outlier metric | Each patient's Euclidean distance to their assigned cluster centroid is computed — a continuous "irregularity score" |
| 5. Cluster interpretation | Clusters are profiled by average total paid and renamed (e.g. *Low-cost / routine care*, *High-cost / complex care*) |
| 6. Provider comparison | Cluster mix (patient profile distribution) is compared across the 4 providers |
| 7. Red-flag detection | Providers are compared on **concentration of outlier patients** (not just average cost) to surface statistically unusual providers |
| 8. Deep dive | Full claim history is pulled for the most deviant patients under the flagged provider for manual case review |

**Key results:** 2 PCs capture ~75% of variance. Silhouette analysis selects
**3 clusters** (routine / moderate / high-cost care). **East Westfield
Health Services** shows the highest average distance-from-centroid *and*
the highest concentration of top-5% outlier patients among the 4 providers.

## Approach 2: Category-based (`category_based_analysis.py`)

| Step | What happens |
|---|---|
| 1-2. Merge + pivot | Claims merged with the process-mining category mapping, pivoted to per-patient claim counts by category (4 features: Consultation, Obstetrics, Delivery, Gynaecology) |
| 3. Scale | Standardized — even same-unit (count) features need this, since variance differs a lot across categories (Delivery is rare, Consultation near-universal) |
| 4. K-Means | Fit **directly on the original scaled 4D space** (k=4) — not on PCA output. See *Methodology notes* below |
| 5. PCA | Computed separately, purely for 2D visualization of the 4D clusters |
| 6. Outlier metric | Distance to nearest centroid, computed in the original 4D scaled space via `kmeans.transform()` |
| 7. Cluster naming | Named by total **dollars paid** per category: *Complex gyn*, *OB*, *Simple gyn*, *last minute deliveries* |
| 8-9. Pivots | Cluster × category and provider × cluster total-paid pivots, with relative (%) visualizations |
| 10. Distance bucketing | Patients bucketed into Category 1 (<1.5) / 2 (1.5–3) / 3 (≥3) by distance from centroid; providers flagged where Category 2 > 10% AND Category 3 > 3% of their patients |
| 11. Deep dive | Top 3 most deviant patients at the flagged provider manually reviewed against full claim history |

**Key results:** **East Westfield Health Services** is the only provider
clearing both flagging thresholds (12.80% Category 2, 3.58% Category 3) —
independently corroborating the same provider flagged in Approach 1. The
deep-dive surfaced concrete billing irregularities: a labor-specific
procedure billed on 18 consecutive days (often duplicated same-day), a
patient with abnormally clustered follow-up visits, and a postpartum
procedure billed with no delivery on record.

## Methodology notes: clustering on PCA output vs. original scaled space

Approach 2 originally clustered on the 2D PCA output (same design as
Approach 1), then was deliberately redone clustering directly on the
original 4D scaled space instead, to check whether the choice actually
mattered. It does:

| | PCA-space clustering | Original-space clustering |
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
stating explicitly rather than treating "PCA then cluster" as a
default that doesn't need justifying.

## Repo structure

```
├── data/
│   ├── OBGYN_practice_dataset.csv       # gitignored — see data/README.md
│   ├── OBGYN_categories_v2.csv          # gitignored — see data/README.md
│   └── README.md                        # schemas + how to reproduce
├── notebooks/
│   ├── fraud_detection_analysis.ipynb   # Approach 1, fully executed
│   └── category_based_analysis.ipynb    # Approach 2, fully executed
├── src/
│   ├── fraud_detection_pipeline.py      # Approach 1, end-to-end script
│   ├── category_based_analysis.py       # Approach 2, end-to-end script
│   ├── build_notebook.py                # generates the Approach 1 notebook
│   └── build_category_notebook.py       # generates the Approach 2 notebook
├── outputs/
│   ├── plots/                           # saved charts, both approaches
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

python src/fraud_detection_pipeline.py     # Approach 1
python src/category_based_analysis.py      # Approach 2
```

Both notebooks (`notebooks/fraud_detection_analysis.ipynb` and
`notebooks/category_based_analysis.ipynb`) are already executed with all
outputs baked in — view them directly on GitHub, no local Jupyter install
needed. If you want to regenerate or interactively re-run them yourself,
see the note in `requirements.txt` about installing `notebook` /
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
