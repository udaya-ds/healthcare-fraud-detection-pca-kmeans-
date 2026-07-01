"""Builds notebooks/fraud_detection_analysis.ipynb from scratch using nbformat.
Run once: python3 build_notebook.py
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# ---------------------------------------------------------------------------
md("""# Healthcare Fraud & Irregularity Detection with Unsupervised ML
### PCA + K-Means clustering on an OBGYN outpatient claims dataset

**Goal:** Identify patients — and by extension, providers — whose billing
profile deviates so strongly from the norm that it warrants a manual fraud
review.

**Approach (8 steps):**
1. Prepare the data for unsupervised machine learning
2. Apply PCA to reduce the feature space to 2 principal components
3. Cluster the PCA output with K-Means
4. Add a *distance from nearest cluster centroid* outlier metric
5. Interpret and name the clusters (by average amount paid)
6. Compare the cluster mix across the 4 healthcare providers
7. Compare providers on the outlier-distance metric to flag red-flag providers
8. Deep-dive on individual patients under the flagged provider(s)
""")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110
RANDOM_STATE = 42
""")

# STEP 1 -------------------------------------------------------------------
md("""## Step 1 — Prepare the data for unsupervised ML

The raw file is one row per **claim line** (person, procedure, date, amount
paid, provider). Fraud/irregularity is a question about a *patient's overall
billing pattern*, so we aggregate the claim-line data up to **one row per
patient** and engineer numeric features that describe that pattern:

- `total_paid_sum` — total amount paid across all claims
- `num_claims` — number of claim lines
- `avg_paid`, `std_paid`, `max_paid`, `min_paid` — payment distribution shape
- `num_distinct_procedures` — breadth of procedures billed
- `num_visits` — distinct visit dates
- `date_span_days` — days between first and last visit
- `paid_per_visit`, `claims_per_visit` — intensity per visit

We also tag each patient with a `primary_provider` (the provider seen most
often) — this is **not** used as a clustering feature, only later for the
provider-level comparisons in steps 6-7.
""")

code("""df = pd.read_csv("../data/OBGYN_practice_dataset.csv")
df["procedure_date"] = pd.to_datetime(df["procedure_date"], format="%m/%d/%Y")

# Note: raw row-level output is intentionally not displayed here (the source
# data is licensed course material and isn't redistributed — see data/README.md).
# Summary shape/schema only:
print("shape:", df.shape)
print(df.dtypes)
""")

code("""agg = df.groupby("person_id").agg(
    total_paid_sum=("total_paid", "sum"),
    num_claims=("total_paid", "count"),
    avg_paid=("total_paid", "mean"),
    std_paid=("total_paid", "std"),
    max_paid=("total_paid", "max"),
    min_paid=("total_paid", "min"),
    num_distinct_procedures=("concept_name", "nunique"),
    num_visits=("procedure_date", "nunique"),
    first_visit=("procedure_date", "min"),
    last_visit=("procedure_date", "max"),
).reset_index()

agg["std_paid"] = agg["std_paid"].fillna(0)
agg["date_span_days"] = (agg["last_visit"] - agg["first_visit"]).dt.days
agg["paid_per_visit"] = agg["total_paid_sum"] / agg["num_visits"]
agg["claims_per_visit"] = agg["num_claims"] / agg["num_visits"]

primary_provider = (
    df.groupby(["person_id", "provider_name"]).size().reset_index(name="n")
    .sort_values("n", ascending=False)
    .drop_duplicates("person_id")[["person_id", "provider_name"]]
    .rename(columns={"provider_name": "primary_provider"})
)
agg = agg.merge(primary_provider, on="person_id", how="left")
print(agg.shape)
agg.head()
""")

code("""FEATURE_COLS = [
    "total_paid_sum", "num_claims", "avg_paid", "std_paid", "max_paid",
    "num_distinct_procedures", "num_visits", "date_span_days",
    "paid_per_visit", "claims_per_visit",
]

X = agg[FEATURE_COLS].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled.shape
""")

# STEP 2 -------------------------------------------------------------------
md("""## Step 2 — PCA: reduce to 2 principal components

Reducing 10 correlated billing features down to 2 orthogonal components lets
us visualize every patient as a single point on a scatterplot, and gives
K-Means a clean, low-dimensional space to cluster on.
""")

code("""pca = PCA(n_components=2, random_state=RANDOM_STATE)
pcs = pca.fit_transform(X_scaled)
agg["pc1"], agg["pc2"] = pcs[:, 0], pcs[:, 1]

print("Explained variance ratio:", pca.explained_variance_ratio_)
print(f"Total variance captured by 2 PCs: {pca.explained_variance_ratio_.sum():.1%}")
""")

code("""plt.figure(figsize=(7, 6))
plt.scatter(pcs[:, 0], pcs[:, 1], s=8, alpha=0.5, color="steelblue")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Patients projected onto 2 Principal Components")
plt.tight_layout()
plt.show()
""")

# STEP 3 ---------------------------------------------------------------
md("""## Step 3 — K-Means clustering on the PCA output

We first use the elbow method and silhouette score to pick a reasonable
number of clusters `k`, then fit K-Means.
""")

code("""k_range = range(2, 8)
inertias, sils = [], []
for k in k_range:
    km_tmp = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    lbl_tmp = km_tmp.fit_predict(pcs)
    inertias.append(km_tmp.inertia_)
    sils.append(silhouette_score(pcs, lbl_tmp))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(list(k_range), inertias, marker="o")
axes[0].set_title("Elbow Method"); axes[0].set_xlabel("k"); axes[0].set_ylabel("Inertia")
axes[1].plot(list(k_range), sils, marker="o", color="darkorange")
axes[1].set_title("Silhouette Score"); axes[1].set_xlabel("k"); axes[1].set_ylabel("Score")
plt.tight_layout(); plt.show()

best_k = list(k_range)[int(np.argmax(sils))]
print("Silhouette-optimal k =", best_k)
""")

code("""km = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
labels = km.fit_predict(pcs)
agg["cluster"] = labels

plt.figure(figsize=(7.5, 6))
scatter = plt.scatter(pcs[:, 0], pcs[:, 1], c=labels, cmap="tab10", s=10, alpha=0.6)
plt.xlabel("Principal Component 1"); plt.ylabel("Principal Component 2")
plt.title("K-Means Clusters on PCA-reduced data")
plt.legend(*scatter.legend_elements(), title="Cluster", loc="best")
plt.tight_layout(); plt.show()
""")

# STEP 4 -----------------------------------------------------------------
md("""## Step 4 — Distance from nearest cluster centroid

For every patient we compute the Euclidean distance (in PCA space) between
their point and the centroid of the cluster they were assigned to. Patients
sitting far from their own cluster's centroid are the ones whose billing
pattern doesn't cleanly fit *any* typical profile — the classic definition
of a statistical outlier, and our primary irregularity signal.
""")

code("""centroids = km.cluster_centers_
distances = np.linalg.norm(pcs - centroids[labels], axis=1)
agg["distance_from_centroid"] = distances

plt.figure(figsize=(7, 4.5))
sns.histplot(distances, bins=60, color="crimson", kde=True)
plt.xlabel("Distance from nearest cluster centroid")
plt.title("Distribution of outlier distance across all patients")
plt.tight_layout(); plt.show()
""")

# STEP 5 -------------------------------------------------------------------
md("""## Step 5 — Interpret and rename the clusters

We characterize each cluster by its average total amount paid (and a few
other descriptive stats), then replace the arbitrary cluster numbers with
meaningful business names.
""")

code("""summary = (
    agg.groupby("cluster")
    .agg(
        n_patients=("person_id", "count"),
        avg_total_paid=("total_paid_sum", "mean"),
        avg_num_claims=("num_claims", "mean"),
        avg_num_visits=("num_visits", "mean"),
        avg_distance=("distance_from_centroid", "mean"),
    )
    .sort_values("avg_total_paid")
    .reset_index()
)
summary
""")

code("""ordered = summary.sort_values("avg_total_paid").reset_index(drop=True)
base_names = ["Low-cost / routine care", "Moderate-cost care",
              "High-cost / complex care", "Very high-cost / intensive care"]
names = base_names[:len(ordered)]
name_map = dict(zip(ordered["cluster"], names))

agg["cluster_name"] = agg["cluster"].map(name_map)
summary["cluster_name"] = summary["cluster"].map(name_map)

plt.figure(figsize=(8, 5))
sns.barplot(data=summary, x="cluster_name", y="avg_total_paid",
            hue="cluster_name", palette="viridis", legend=False)
plt.xticks(rotation=20, ha="right")
plt.ylabel("Average total paid per patient ($)"); plt.xlabel("")
plt.title("Cluster profiles by average amount paid")
plt.tight_layout(); plt.show()

summary
""")

# STEP 6 -------------------------------------------------------------------
md("""## Step 6 — Cluster distribution across providers

Now we check whether the four providers see similar *mixes* of patient
profiles, or whether some providers skew toward higher-cost / more complex
cases (which could be a legitimate specialty difference, or could be a
signal worth further scrutiny).
""")

code("""ct = pd.crosstab(agg["primary_provider"], agg["cluster_name"], normalize="index") * 100
ct = ct.round(1)

ct.plot(kind="bar", stacked=True, figsize=(9, 5.5), colormap="viridis")
plt.ylabel("% of patients"); plt.xlabel("")
plt.title("Cluster (patient profile) distribution by provider")
plt.xticks(rotation=20, ha="right")
plt.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout(); plt.show()

ct
""")

# STEP 7 -------------------------------------------------------------------
md("""## Step 7 — Provider comparison on distance-from-centroid (red flags)

This is the key fraud-analytics check: we compare providers not on *how
much* they bill, but on how **concentrated** their patients are among the
statistical outliers (top 5% by distance-from-centroid). A provider with a
disproportionate share of outlier patients is a red flag worth investigating.
""")

code("""outlier_threshold = agg["distance_from_centroid"].quantile(0.95)
agg["is_outlier"] = agg["distance_from_centroid"] >= outlier_threshold

provider_summary = (
    agg.groupby("primary_provider")
    .agg(
        n_patients=("person_id", "count"),
        avg_distance=("distance_from_centroid", "mean"),
        pct_outlier_patients=("is_outlier", "mean"),
    )
    .sort_values("pct_outlier_patients", ascending=False)
)
provider_summary["pct_outlier_patients"] = (provider_summary["pct_outlier_patients"] * 100).round(2)
provider_summary["avg_distance"] = provider_summary["avg_distance"].round(3)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
s1 = provider_summary.sort_values("avg_distance", ascending=False)
sns.barplot(x=s1.index, y=s1["avg_distance"], hue=s1.index, ax=axes[0], palette="rocket", legend=False)
axes[0].set_title("Avg. distance-from-centroid by provider"); axes[0].set_ylabel("Avg distance"); axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=25)

s2 = provider_summary.sort_values("pct_outlier_patients", ascending=False)
sns.barplot(x=s2.index, y=s2["pct_outlier_patients"], hue=s2.index, ax=axes[1], palette="rocket", legend=False)
axes[1].set_title("% of patients flagged as outliers (top 5%) by provider"); axes[1].set_ylabel("% outlier patients"); axes[1].set_xlabel("")
axes[1].tick_params(axis="x", rotation=25)
plt.tight_layout(); plt.show()

provider_summary
""")

code("""flagged_provider = provider_summary.index[0]
print(f"RED FLAG provider: {flagged_provider}")
""")

# STEP 8 -------------------------------------------------------------------
md("""## Step 8 — Deep-dive: case-by-case review of flagged patients

Finally, we pull the 10 most deviant patients under the red-flag provider
and inspect their full claim history line-by-line. This is where a human
reviewer (fraud analyst / medical director) would take over to judge
whether each case is legitimate complex care or a genuine irregularity.
""")

code("""flagged_patients = (
    agg[(agg["primary_provider"] == flagged_provider) & (agg["is_outlier"])]
    .sort_values("distance_from_centroid", ascending=False)
    .head(10)
)
flagged_patients[["person_id", "total_paid_sum", "num_claims",
                   "num_distinct_procedures", "distance_from_centroid"]]
""")

code("""# Raw claim-level detail for flagged patients is not displayed here (same
# licensing reason as above), but here's an aggregated view of what's driving
# each flagged patient's outlier status: procedure mix, without exposing
# individual claim rows.
detail = df[df["person_id"].isin(flagged_patients["person_id"])]

procedure_mix = (
    detail.groupby("person_id")["concept_name"]
    .agg(lambda x: x.value_counts().to_dict())
    .rename("procedure_counts")
)
n_unique_procedures = detail.groupby("person_id")["concept_name"].nunique().rename("n_unique_procedure_types")

pd.concat([n_unique_procedures], axis=1)
""")

md("""## Summary & next steps

- PCA + K-Means on patient-level billing features cleanly separates
  routine, moderate, and high-cost/complex care profiles.
- The distance-from-centroid metric gives a continuous, unsupervised
  "irregularity score" per patient with no labeled fraud data required.
- Comparing providers on the *concentration* of outlier patients (not just
  average cost) surfaces providers whose patient mix looks statistically
  unusual relative to peers — a practical, explainable first pass for
  prioritizing manual fraud/utilization review.
- **Caveat:** unsupervised outlier detection surfaces *candidates* for
  review, not proof of fraud — legitimate complex cases (e.g. high-risk
  pregnancies) will also show up here and must be adjudicated by a
  clinical/fraud reviewer before any action is taken.
""")

nb['cells'] = cells

with open("../notebooks/fraud_detection_analysis.ipynb", "w") as f:
    nbf.write(nb, f)

print("Notebook written.")
