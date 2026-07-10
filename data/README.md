# Data

`OBGYN_practice_dataset.csv` and `OBGYN_categories_v2.csv` are **not
included in this repository**. Both come from a licensed Udemy course and
are not redistributed here. This file documents their schemas so the
pipelines can be understood and reproduced by anyone with their own
licensed copy of the data (or an equivalent dataset shaped the same way).

## How to reproduce

1. Obtain your own copy of both files (or similarly-shaped equivalents —
   see schemas below).
2. Place them at `data/OBGYN_practice_dataset.csv` and
   `data/OBGYN_categories_v2.csv`.
3. Run the pipelines as described in the main [README](../README.md).

## Schema — `OBGYN_practice_dataset.csv`

One row = one billed procedure (a claim line).

| Column | Type | Description |
|---|---|---|
| `person_id` | int | Unique patient identifier |
| `procedure_date` | date (`M/D/YYYY`) | Date the procedure was billed |
| `procedure_concept_id` | int | Numeric ID for the procedure (OMOP-style concept ID) |
| `concept_name` | string | Human-readable procedure name, e.g. `"Follow-up consultation"`, `"Caesarean section"` |
| `amount` | int | Billed unit count (constant = 1 in this dataset) |
| `total_paid` | int | Total dollar amount paid for the claim line |
| `provider_id` | int | Unique provider identifier |
| `provider_name` | string | Provider / practice name |

## Summary statistics (from the original file)

- **52,193** claim-line rows
- **9,263** unique patients
- **4** unique providers
- **59** distinct procedure types
- Date range: **July 2019 – November 2020**
- `total_paid`: min \$65, median \$234, mean ≈\$296, max \$3,174

## Most frequent procedures

| Procedure | Count |
|---|---|
| Follow-up consultation | 22,490 |
| New patient consultation | 7,405 |
| Diagnostic Ultrasound Procedures of the Stomach Organs | 5,329 |
| Ultrasonography for antepartum monitoring of fetus | 4,907 |
| Intrapartum monitoring of fetus with pulsed Doppler ultrasound | 4,101 |
| Papanicolaou test | 1,598 |
| New obstetrical consultation | 1,011 |
| Vaginal delivery with forceps including postpartum care | 634 |
| Caesarean section | 386 |

## Providers

| Provider | Claim lines |
|---|---|
| East Westfield Health Services | 17,433 |
| dr. Mariano & Co. | 14,772 |
| Baptist Health & Medical Center | 14,278 |
| Boudica Female Care | 5,710 |

## Schema — `OBGYN_categories_v2.csv`

Maps each `procedure_concept_id` to a process-mining category. Used by
`src/category_based_analysis.py` to aggregate patient claims by clinical
category instead of raw statistics.

| Column | Type | Description |
|---|---|---|
| `procedure_concept_id` | int | Matches `procedure_concept_id` in the raw claims file |
| `concept_name` | string | Procedure name (redundant with the raw file, kept for reference) |
| `category according to process mining` | string | One of: `Consultation`, `Obstetrics`, `Delivery`, `Gynaecology` |

**Coverage:** all 59 distinct `procedure_concept_id` values in the raw
claims file have exactly one matching category — verified with a left-join
merge that produces zero unmapped rows.

## A note on `outputs/`

Two categories of claim-level output are excluded from version control for
the same licensing reason as the source files:

- `outputs/results/flagged_patients_claim_detail.csv` (from the first
  analysis) and any similar deep-dive exports from
  `category_based_analysis.py`'s `deep_dive()` function — these are
  near-verbatim slices of raw claim rows for a handful of specific
  patients, not aggregated/derived data.
- Any full claim-level dataset that re-attaches PCA/cluster/distance
  columns to every original row (e.g. `merged_full_*.csv` variants used
  during interactive analysis) — still substantially a reproduction of the
  source data, just with extra columns appended.

Everything else in `outputs/` — cluster assignments, pivot tables, summary
statistics, PCA coordinates, provider-level percentages — is aggregated or
derived and doesn't reproduce the source data row-for-row, so it's safe to
keep in the repo.
