"""Builds notebooks/category_based_analysis.ipynb using nbformat."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# Category-Based Fraud Detection — K-Means on Original Scaled Space
### A complementary approach using process-mining categories

This is a second, complementary pipeline to `fraud_detection_analysis.ipynb`.
Instead of generic statistical features (total paid, claim count, std,
etc.), this approach merges the raw claims with a **process-mining category
mapping** (Consultation / Obstetrics / Delivery / Gynaecology) and clusters
patients on their per-category claim counts directly.

**Key design decision:** K-Means is fit on the **original scaled 4-category
feature space**, not on PCA-reduced components. PCA is computed separately,
purely for 2D visualization. An earlier version of this analysis clustered
on the PCA output instead — both are valid designs. Clustering on the
original space uses 100% of the feature variance (vs. ~82% captured by 2
PCs), at the cost of losing the convenience of clustering directly in the
visualized space. A direct, quantified comparison of the two approaches
found **89.7% cluster-assignment agreement** and only **60% overlap in the
top-10 outlier patients** — a meaningful practical difference, not just a
theoretical one. See the README for the full comparison.

**Pipeline:**
1. Merge raw claims with the category mapping
2. Pivot to patient x category claim counts
3. Scale features
4. K-Means (k=4) fit on the *original* scaled space
5. PCA (2 components), computed separately, for visualization only
6. Distance from nearest centroid (in original scaled space)
7. Interpret & name clusters via total $ paid per category
8. Cluster x category total-paid pivot + visualization
9. Provider x cluster relative total-paid pivot + visualization
10. Distance-based outlier bucketing + provider flagging
11. Deep-dive discussion (claim-level detail intentionally not reproduced here — see note below)
""")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110
RANDOM_STATE = 42
""")

md("""## Step 1-2 — Merge with categories, pivot to patient x category counts

The raw claims are merged with the category mapping on `procedure_concept_id`.
All 59 distinct procedure IDs match (0 unmapped rows). We then pivot so each
patient gets one row with a claim count per category.
""")

code("""raw = pd.read_csv("../data/OBGYN_practice_dataset.csv")
cats = pd.read_csv("../data/OBGYN_categories_v2.csv")
merged = raw.merge(cats, on="procedure_concept_id", how="left")

print("Unmapped rows:", merged["category according to process mining"].isna().sum())

pivot = merged.pivot_table(
    index="person_id", columns="category according to process mining",
    values="amount", aggfunc=np.sum, fill_value=0
).reset_index()

feature_cols = [c for c in pivot.columns if c != "person_id"]
print("Patients:", pivot.shape[0], "| Features:", feature_cols)
""")

md("""## Step 3 — Scale

Even though all 4 columns share the same unit (claim counts), their
*variance* differs a lot — Delivery is rare (most patients = 0) while
Consultation is near-universal. Standardizing equalizes variance so PCA and
K-Means reflect genuine correlation structure rather than just chasing
whichever category has the widest raw spread.
""")

code("""data_scaled = StandardScaler().fit_transform(pivot[feature_cols])
""")

md("""## Step 4 — K-Means fit on the ORIGINAL scaled space

This is the key methodological choice in this notebook: `KMeans` is fit
directly on `data_scaled` (all 4 dimensions), not on a PCA-reduced version.
`kmeans.transform()` then gives distance to all 4 centroids in that same
4D space; taking the row-wise minimum gives distance to each patient's
*assigned* (nearest) centroid — equivalent to `np.linalg.norm` against
`cluster_centers_[labels]`, just using sklearn's built-in method.
""")

code("""km = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=10)
labels = km.fit_predict(data_scaled)

all_distances = km.transform(data_scaled)         # distance to all 4 centroids, in 4D space
distance = np.min(all_distances, axis=1).round(2)   # distance to nearest (=assigned) centroid

pd.Series(labels).value_counts().sort_index()
""")

md("""## Step 5 — PCA, computed separately, for visualization only

PCA here plays no role in clustering — it's purely so we can *see* the
4-dimensional cluster structure on a 2D scatter plot.
""")

code("""pca = PCA(n_components=2, random_state=RANDOM_STATE)
pcs = pca.fit_transform(data_scaled)

pca_df = pd.DataFrame({
    "person_id": pivot["person_id"].values,
    "PC1": pcs[:, 0], "PC2": pcs[:, 1],
    "cluster": labels,
})
print("Variance captured by the 2 PCs (visualization only):", pca.explained_variance_ratio_.sum())

plt.figure(figsize=(7.5, 6.5))
scatter = plt.scatter(pca_df["PC1"], pca_df["PC2"], c=pca_df["cluster"], cmap="tab10", s=10, alpha=0.6)
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance, display only)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance, display only)")
plt.title("K-Means (k=4, fit on original scaled space) — projected onto PCA for display")
plt.legend(*scatter.legend_elements(), title="Cluster", loc="upper left")
plt.tight_layout()
plt.show()
""")

md("""## Step 6-7 — Distance bucketing + cluster naming

Clusters are named using total **dollars paid** per category (not just
claim counts), which better reflects clinical/cost complexity:

- **Complex gyn** — moderate patient volume, meaningful spend spread across
  Consultation, Gynaecology *and* some Obstetrics (multi-category mix)
- **OB** — heaviest Obstetrics + Delivery spend
- **Simple gyn** — overwhelmingly Gynaecology-focused, minimal Delivery/Obstetrics (single-category focus)
- **last minute deliveries** — Delivery-heavy with low Consultation build-up beforehand (little antenatal history before a delivery event)
""")

code("""CLUSTER_NAMES = {0: "Complex gyn", 1: "OB", 2: "Simple gyn", 3: "last minute deliveries"}
CLUSTER_ORDER = ["Complex gyn", "OB", "Simple gyn", "last minute deliveries"]

pca_df["cluster_name"] = pca_df["cluster"].map(CLUSTER_NAMES)
pca_df["distance_from_centroid"] = distance

def bucket(d):
    if d < 1.5: return "Category 1 (<1.5)"
    elif d < 3: return "Category 2 (1.5-3)"
    return "Category 3 (>3)"
pca_df["distance_category"] = pca_df["distance_from_centroid"].apply(bucket)

pca_df["distance_category"].value_counts()
""")

md("""## Step 8 — Cluster x category total-paid pivot
""")

code("""merged_c = merged.merge(pca_df[["person_id", "cluster_name"]], on="person_id", how="left")

cluster_totalpaid = merged_c.pivot_table(
    index="cluster_name", columns="category according to process mining",
    values="total_paid", aggfunc="sum", fill_value=0
).reindex(CLUSTER_ORDER)

cluster_totalpaid.plot(kind="bar", figsize=(9, 5.5), colormap="viridis")
plt.ylabel("Total paid ($)"); plt.xlabel("Cluster")
plt.title("Total paid by category, per cluster")
plt.xticks(rotation=20, ha="right")
plt.legend(title="Category", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout(); plt.show()

cluster_totalpaid
""")

md("""## Step 9 — Provider x cluster, relative total paid
""")

code("""provider_cluster = merged_c.pivot_table(
    index="provider_name", columns="cluster_name",
    values="total_paid", aggfunc="sum", fill_value=0
)[CLUSTER_ORDER]
provider_cluster_relative = (provider_cluster.div(provider_cluster.sum(axis=1), axis=0) * 100).round(2)

provider_cluster_relative.plot(kind="bar", stacked=True, figsize=(9, 5.5), colormap="viridis")
plt.ylabel("% of provider's total paid"); plt.xlabel("Provider")
plt.title("Relative total paid by cluster, per provider")
plt.xticks(rotation=20, ha="right")
plt.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout(); plt.show()

provider_cluster_relative
""")

md("""**East Westfield Health Services carries 45% of its total spend in the
"OB" cluster** — more than double any other provider. This is the same
provider flagged as an outlier in the original 10-feature project, now
corroborated from a completely different feature construction.
""")

md("""## Step 10 — Distance-category provider flagging
""")

code("""primary_provider = (
    merged.groupby(["person_id", "provider_name"]).size().reset_index(name="n")
    .sort_values("n", ascending=False)
    .drop_duplicates("person_id")[["person_id", "provider_name"]]
    .rename(columns={"provider_name": "primary_provider"})
)
patient_provider = pca_df.merge(primary_provider, on="person_id", how="left")

dist_ct = pd.crosstab(patient_provider["primary_provider"], patient_provider["distance_category"],
                       normalize="index") * 100
dist_ct = dist_ct.round(2)

dist_ct.plot(kind="bar", figsize=(9, 5.5), colormap="rocket")
plt.ylabel("% of provider's patients"); plt.xlabel("Provider")
plt.title("Distance-category distribution by provider")
plt.xticks(rotation=20, ha="right")
plt.axhline(10, color="orange", linestyle="--", linewidth=1)
plt.axhline(3, color="red", linestyle="--", linewidth=1)
plt.legend(title="Distance category")
plt.tight_layout(); plt.show()

dist_ct
""")

code("""flagged = dist_ct[(dist_ct["Category 2 (1.5-3)"] > 10) & (dist_ct["Category 3 (>3)"] > 3)]
print("Flagged providers (Category 2 > 10% AND Category 3 > 3%):")
flagged
""")

md("""**East Westfield Health Services** is the only provider clearing both
thresholds — 12.80% of its patients fall in Category 2 and 3.58% in
Category 3, both above the specified bars. This is consistent with every
other angle explored in this analysis.
""")

md("""## Step 10b — Fraud review shortlist

The top 10 most deviant patients at the flagged provider, by distance from
centroid. This is aggregated/derived data only (person_id, cluster,
distance) — no claim-level detail — so it's safe to keep as a reproducible
output, unlike the claim-level review that follows.
""")

code("""flagged_provider = flagged.index[0]
shortlist = (
    patient_provider[patient_provider["primary_provider"] == flagged_provider]
    .sort_values("distance_from_centroid", ascending=False)
    .head(10)[["person_id", "cluster_name", "distance_from_centroid", "distance_category"]]
    .reset_index(drop=True)
)
shortlist
""")

md("""## Step 11 — Deep dive (discussion only)

The three most deviant patients at East Westfield (by distance from
centroid) were manually reviewed against their full claim histories. That
review surfaced concrete, checkable irregularities:

1. **Highest distance (14.13):** "Intrapartum monitoring" — a labor-specific
   procedure — billed on 18 consecutive calendar days, often 2-7 times per
   day (27 duplicate same-day claims total), with the actual delivery only
   occurring on the final day. Clinically implausible as routine care.
2. **2nd highest (2.97):** follow-up consultations clustered abnormally
   close together (1-3 day gaps vs. the typical 2-4 week antenatal spacing
   seen elsewhere), suggesting possible visit-padding.
3. **3rd highest (2.91):** a "Curettage, postpartum" procedure billed with
   **zero delivery claims** anywhere in the patient's history — clinically
   inconsistent, since that procedure name specifically implies following
   childbirth — plus three separate "New patient consultation" codes for
   the same person, which shouldn't recur.

**Claim-level detail for these specific patients is intentionally not
reproduced in this notebook** (dates, procedure names, dollar amounts row
by row) since it constitutes a near-verbatim slice of licensed source data
for identifiable individuals — the same reasoning that keeps the raw CSV
itself out of this repo (see `data/README.md`). The aggregated findings
above are the reproducible, shareable output of that review; the row-level
claim detail is for local/interactive use only.
""")

md("""## Summary

- Clustering directly in the original 4D scaled space (vs. clustering on
  2D PCA output) is a genuinely different design choice, not just a
  different formula — it changes ~10% of cluster assignments and ~40% of
  the top-10 outlier list.
- Regardless of which clustering space is used, **East Westfield Health
  Services** consistently surfaces as the outlier-concentrated provider —
  across the original 10-feature project, the category-based cluster mix,
  and this distance-based flagging. That convergence across independently
  constructed feature sets is a stronger signal than any single method
  alone.
- The deep-dive on the top 3 flagged patients found concrete, specific
  billing irregularities (duplicate same-day procedures, abnormal visit
  clustering, a procedure billed without its clinical prerequisite) — real
  candidates for manual/medical-notes review, not just statistical
  curiosities.
""")

nb['cells'] = cells
with open("../notebooks/category_based_analysis.ipynb", "w") as f:
    nbf.write(nb, f)
print("Notebook written.")
