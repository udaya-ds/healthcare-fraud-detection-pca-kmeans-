"""
category_based_analysis.py
----------------------------
Second, complementary approach to patient-level fraud/irregularity
detection: instead of generic statistical features (total paid, claim
count, std, etc. — see fraud_detection_pipeline.py), this pipeline merges
the raw claims with a process-mining category mapping (Consultation /
Obstetrics / Delivery / Gynaecology) and clusters patients on their
per-category claim counts directly.

Key design decision (see README for the full discussion): K-Means is fit
on the ORIGINAL scaled 4-category feature space, not on PCA-reduced
components. PCA is computed separately, purely for 2D visualization. This
means clustering uses 100% of the feature variance rather than only the
~82% captured by 2 principal components, at the cost of losing the
convenience of clustering directly in the visualized space. An earlier
version of this pipeline clustered on the PCA output instead — both are
valid designs; see the README for a quantified comparison (89.7% cluster
agreement, 60% top-10-outlier overlap between the two approaches).

Steps:
  1. Merge raw claims with category mapping on procedure_concept_id
  2. Pivot to patient x category claim counts
  3. Scale features
  4. K-Means (k=4) fit directly on the scaled original features
  5. PCA (2 components), computed separately, for visualization only
  6. Distance from nearest centroid (in the ORIGINAL scaled space)
  7. Interpret & name clusters based on total $ paid per category
  8. Cluster x category total-paid pivot + visualization
  9. Provider x cluster relative total-paid pivot + visualization
  10. Distance-based outlier bucketing (Category 1/2/3) + provider flagging
  11. Deep-dive on the flagged provider's most deviant patients
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import os

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "OBGYN_practice_dataset.csv")
CATS_PATH = os.path.join(BASE_DIR, "data", "OBGYN_categories_v2.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", "plots")
RESULTS_DIR = os.path.join(BASE_DIR, "outputs", "results")
RANDOM_STATE = 42

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

CLUSTER_NAMES = {0: "Complex gyn", 1: "OB", 2: "Simple gyn", 3: "last minute deliveries"}
CLUSTER_ORDER = ["Complex gyn", "OB", "Simple gyn", "last minute deliveries"]


# ---------------------------------------------------------------------------
# STEP 1-2: Merge + pivot
# ---------------------------------------------------------------------------
def load_merge_pivot():
    raw = pd.read_csv(RAW_PATH)
    cats = pd.read_csv(CATS_PATH)
    merged = raw.merge(cats, on="procedure_concept_id", how="left")

    n_unmapped = merged["category according to process mining"].isna().sum()
    assert n_unmapped == 0, "Unmapped procedure_concept_id values found"

    pivot = merged.pivot_table(
        index="person_id", columns="category according to process mining",
        values="amount", aggfunc=np.sum, fill_value=0
    ).reset_index()

    return merged, pivot


# ---------------------------------------------------------------------------
# STEP 3-6: Scale, K-Means on original space, PCA for viz, distance
# ---------------------------------------------------------------------------
def cluster_and_score(pivot, feature_cols):
    data_scaled = StandardScaler().fit_transform(pivot[feature_cols])

    # K-Means fit on the ORIGINAL scaled feature space (not PCA)
    km = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(data_scaled)
    all_distances = km.transform(data_scaled)          # distance to all 4 centroids
    distance = np.min(all_distances, axis=1).round(2)   # distance to nearest (=assigned) centroid

    # PCA computed separately, purely for visualization
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pcs = pca.fit_transform(data_scaled)

    pca_df = pd.DataFrame({
        "person_id": pivot["person_id"].values,
        "PC1": pcs[:, 0], "PC2": pcs[:, 1],
        "cluster": labels,
        "distance_from_centroid": distance,
    })
    pca_df["cluster_name"] = pca_df["cluster"].map(CLUSTER_NAMES)

    def bucket(d):
        if d < 1.5:
            return "Category 1 (<1.5)"
        elif d < 3:
            return "Category 2 (1.5-3)"
        return "Category 3 (>3)"
    pca_df["distance_category"] = pca_df["distance_from_centroid"].apply(bucket)

    return pca_df, pca, km


def plot_pca_clusters(pca_df, pca, save_name="01_category_kmeans_original_space.png"):
    plt.figure(figsize=(7.5, 6.5))
    scatter = plt.scatter(pca_df["PC1"], pca_df["PC2"], c=pca_df["cluster"], cmap="tab10", s=10, alpha=0.6)
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance, for visualization only)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance, for visualization only)")
    plt.title("K-Means (k=4, fit on original scaled space) — projected onto PCA for display")
    plt.legend(*scatter.legend_elements(), title="Cluster", loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, save_name))
    plt.close()


# ---------------------------------------------------------------------------
# STEP 7-8: Cluster interpretation via total $ paid by category
# ---------------------------------------------------------------------------
def cluster_category_totalpaid(merged, pca_df, save_name="02_cluster_category_totalpaid.png"):
    merged_c = merged.merge(pca_df[["person_id", "cluster_name"]], on="person_id", how="left")
    pivot_tp = merged_c.pivot_table(
        index="cluster_name", columns="category according to process mining",
        values="total_paid", aggfunc="sum", fill_value=0
    ).reindex(CLUSTER_ORDER)

    pivot_tp.plot(kind="bar", figsize=(9, 5.5), colormap="viridis")
    plt.ylabel("Total paid ($)")
    plt.xlabel("Cluster")
    plt.title("Total paid by category, per cluster")
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Category", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, save_name))
    plt.close()

    return pivot_tp


# ---------------------------------------------------------------------------
# STEP 9: Provider x cluster, relative total paid
# ---------------------------------------------------------------------------
def provider_cluster_relative(merged, pca_df, save_name="03_provider_cluster_relative_totalpaid.png"):
    merged_c = merged.merge(pca_df[["person_id", "cluster_name"]], on="person_id", how="left")
    pivot_pc = merged_c.pivot_table(
        index="provider_name", columns="cluster_name",
        values="total_paid", aggfunc="sum", fill_value=0
    )[CLUSTER_ORDER]
    relative = pivot_pc.div(pivot_pc.sum(axis=1), axis=0) * 100

    relative.plot(kind="bar", stacked=True, figsize=(9, 5.5), colormap="viridis")
    plt.ylabel("% of provider's total paid")
    plt.xlabel("Provider")
    plt.title("Relative total paid by cluster, per provider")
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, save_name))
    plt.close()

    return pivot_pc, relative.round(2)


# ---------------------------------------------------------------------------
# STEP 10: Distance-category provider flagging
# ---------------------------------------------------------------------------
def provider_distance_flagging(merged, pca_df, cat2_threshold=10, cat3_threshold=3,
                                save_name="04_provider_distance_category_pct.png"):
    primary_provider = (
        merged.groupby(["person_id", "provider_name"]).size().reset_index(name="n")
        .sort_values("n", ascending=False)
        .drop_duplicates("person_id")[["person_id", "provider_name"]]
        .rename(columns={"provider_name": "primary_provider"})
    )
    patient_provider = pca_df.merge(primary_provider, on="person_id", how="left")

    ct = pd.crosstab(patient_provider["primary_provider"], patient_provider["distance_category"],
                      normalize="index") * 100
    ct = ct.round(2)

    flagged = ct[(ct["Category 2 (1.5-3)"] > cat2_threshold) & (ct["Category 3 (>3)"] > cat3_threshold)]

    ct.plot(kind="bar", figsize=(9, 5.5), colormap="rocket")
    plt.ylabel("% of provider's patients")
    plt.xlabel("Provider")
    plt.title("Distance-category distribution by provider")
    plt.xticks(rotation=20, ha="right")
    plt.axhline(cat2_threshold, color="orange", linestyle="--", linewidth=1)
    plt.axhline(cat3_threshold, color="red", linestyle="--", linewidth=1)
    plt.legend(title="Distance category")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, save_name))
    plt.close()

    return patient_provider, ct, flagged


# ---------------------------------------------------------------------------
# STEP 10b: Fraud review shortlist (aggregated — safe to save, no claim detail)
# ---------------------------------------------------------------------------
def fraud_review_shortlist(patient_provider, flagged_provider, top_n=10):
    """Top N most deviant patients at the flagged provider, by distance from
    centroid. Contains only person_id, cluster, and distance info -- no
    claim-level detail (dates, procedures, dollar amounts) -- so this is
    safe to save/version-control, unlike deep_dive()'s output.
    """
    provider_patients = patient_provider[patient_provider["primary_provider"] == flagged_provider]
    shortlist = provider_patients.sort_values("distance_from_centroid", ascending=False).head(top_n)
    return shortlist[["person_id", "cluster_name", "distance_from_centroid", "distance_category"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# STEP 11: Deep dive
# ---------------------------------------------------------------------------
def deep_dive(merged, pca_df, patient_provider, flagged_provider, top_n=3):
    """Returns the top_n most deviant patients at the flagged provider
    (highest distance_from_centroid), for manual claim-history review.
    NOTE: this function returns claim-level detail (dates, procedure names,
    amounts) for a handful of specific patients. That output is NOT written
    to outputs/results/ by default, since it reproduces raw claim rows for
    identifiable patients — same licensing concern as the source data. See
    data/README.md. Use interactively / for your own local review only.
    """
    provider_patients = patient_provider[patient_provider["primary_provider"] == flagged_provider]
    flagged_patients = provider_patients.sort_values("distance_from_centroid", ascending=False).head(top_n)

    merged["procedure_date"] = pd.to_datetime(merged["procedure_date"], format="%m/%d/%Y")
    detail = merged[merged["person_id"].isin(flagged_patients["person_id"])].sort_values(
        ["person_id", "procedure_date"]
    )
    return flagged_patients, detail


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    print("STEP 1-2: Merging + pivoting on category claim counts ...")
    merged, pivot = load_merge_pivot()
    feature_cols = [c for c in pivot.columns if c != "person_id"]
    print(f"  -> {pivot.shape[0]} patients, {len(feature_cols)} category features: {feature_cols}")

    print("\nSTEP 3-6: K-Means (k=4) on original scaled space, PCA for viz, distance ...")
    pca_df, pca, km = cluster_and_score(pivot, feature_cols)
    print(pca_df["cluster_name"].value_counts())
    plot_pca_clusters(pca_df, pca)

    print("\nSTEP 7-8: Cluster interpretation (total $ paid by category) ...")
    cluster_totalpaid = cluster_category_totalpaid(merged, pca_df)
    print(cluster_totalpaid)

    print("\nSTEP 9: Provider x cluster relative total paid ...")
    provider_cluster_abs, provider_cluster_rel = provider_cluster_relative(merged, pca_df)
    print(provider_cluster_rel)

    print("\nSTEP 10: Distance-category provider flagging ...")
    patient_provider, dist_ct, flagged = provider_distance_flagging(merged, pca_df)
    print(dist_ct)
    print("\nFlagged providers (Category 2 > 10% AND Category 3 > 3%):")
    print(flagged)

    if len(flagged) > 0:
        flagged_provider = flagged.index[0]
        print(f"\nSTEP 10b: Top {10} fraud-review shortlist for flagged provider: {flagged_provider}")
        shortlist = fraud_review_shortlist(patient_provider, flagged_provider, top_n=10)
        print(shortlist)
        shortlist.to_csv(os.path.join(RESULTS_DIR, "fraud_review_shortlist_top10.csv"), index=False)

        print(f"\nSTEP 11: Deep dive on flagged provider: {flagged_provider}")
        flagged_patients, detail = deep_dive(merged, pca_df, patient_provider, flagged_provider)
        print(flagged_patients[["person_id", "distance_from_centroid", "cluster_name"]])

    # Save non-sensitive (aggregated/derived) outputs only
    pca_df.to_csv(os.path.join(RESULTS_DIR, "category_patient_pca_cluster_distance.csv"), index=False)
    cluster_totalpaid.to_csv(os.path.join(RESULTS_DIR, "category_cluster_totalpaid_pivot.csv"))
    provider_cluster_rel.to_csv(os.path.join(RESULTS_DIR, "category_provider_cluster_relative.csv"))
    dist_ct.to_csv(os.path.join(RESULTS_DIR, "category_provider_distance_category_pct.csv"))

    print("\nSaved aggregated outputs to outputs/plots and outputs/results")
    print("(Claim-level deep-dive detail is intentionally not auto-saved — see deep_dive() docstring)")

    return merged, pivot, pca_df, patient_provider


if __name__ == "__main__":
    main()
