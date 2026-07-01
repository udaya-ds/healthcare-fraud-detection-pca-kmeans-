# Data

`OBGYN_practice_dataset.csv` is **not included in this repository**. It comes
from a licensed Udemy course and is not redistributed here. This file
documents the schema so the pipeline can be understood and reproduced by
anyone with their own licensed copy of the data (or an equivalent dataset
shaped the same way).

## How to reproduce

1. Obtain your own copy of the dataset (or a similarly-shaped OBGYN /
   healthcare claims dataset — see schema below).
2. Place it at `data/OBGYN_practice_dataset.csv`.
3. Run the pipeline as described in the main [README](../README.md).

## Schema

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

## A note on `outputs/`

`outputs/results/flagged_patients_claim_detail.csv` is also excluded from
version control, since it's a near-verbatim slice of raw claim rows for the
~10 most deviant patients (same licensing concern as the source CSV). All
other files in `outputs/` are aggregated or derived (cluster assignments,
summary statistics, PCA coordinates) and don't reproduce the source data
row-for-row, so they're safe to keep in the repo.
