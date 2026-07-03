# Healthcare Fraud & Irregularity Detection — PCA + K-Means

![Python](https://img.shields.io/badge/python-3.11-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.5-orange)
![License](https://img.shields.io/badge/license-MIT-green)

An unsupervised machine learning pipeline that flags patients — and by
extension healthcare providers — whose billing profile in an OBGYN
outpatient claims dataset deviates from the norm, as a practical, explainable
first pass for prioritizing manual fraud / utilization review.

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

**The raw data file is not included in this repo** — it's sourced from a
licensed course and isn't redistributed here. Full schema, summary
statistics, and instructions for reproducing the pipeline with your own copy
are documented in [`data/README.md`](data/README.md).

## Pipeline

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

## Key results

- 2 principal components capture ~75% of the variance in the 10 billing
  features.
- Silhouette analysis selects **3 clusters**: routine, moderate, and
  high-cost/complex care profiles.
- **East Westfield Health Services** shows both the highest average
  distance-from-centroid *and* the highest concentration of top-5% outlier
  patients among the 4 providers — flagged for deep-dive review.
- The 10 most deviant patients under the flagged provider are pulled out
  with full claim-level detail in `outputs/results/flagged_patients_claim_detail.csv`.

## Repo structure

```
├── data/
│   ├── OBGYN_practice_dataset.csv       # gitignored — see data/README.md
│   └── README.md                        # schema + how to reproduce
├── notebooks/
│   └── fraud_detection_analysis.ipynb   # narrative walkthrough, fully executed
├── src/
│   └── fraud_detection_pipeline.py      # production-style script, same pipeline end-to-end
├── outputs/
│   ├── plots/                           # 7 saved charts
│   └── results/                         # CSV outputs (clustered data, summaries, flagged cases)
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
python src/fraud_detection_pipeline.py
```

The notebook `notebooks/fraud_detection_analysis.ipynb` is already executed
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
