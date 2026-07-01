"""
Healthcare Fraud & Irregularity Detection using Unsupervised Machine Learning
================================================================================
An OBGYN outpatient claims dataset is analyzed using PCA + K-Means clustering
to flag patients / providers whose billing profile deviates from the norm.

Pipeline (per project brief):
  1. Prepare data for unsupervised ML (patient-level feature engineering)
  2. PCA -> reduce to 2 principal components
  3. K-Means clustering on the PCA output
  4. Add 'distance from nearest cluster centroid' as an outlier metric
  5. Interpret clusters (based on total amount paid) and rename them
  6. Compare cluster distribution across healthcare providers
  7. Compare providers on avg. distance-from-centroid -> flag red-flag providers
  8. Deep-dive case review of the most deviant patients under flagged providers

Author: Portfolio project (Udaya) - Clinical Programming -> AI/ML Engineering
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import os

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "OBGYN_practice_dataset.csv")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "plots")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "results")
RANDOM_STATE = 42

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# STEP 1: Load data & prepare patient-level features for unsupervised ML
# ---------------------------------------------------------------------------
def load_and_prepare_data(path=DATA_PATH):
    """Load raw claim-line data and aggregate it to one row per patient.

    Unsupervised algorithms (PCA / K-Means) need a fixed-length numeric
    feature vector per observation. Since fraud/irregularity is a *patient
    billing pattern* question, we aggregate the claim-line data up to the
    patient level.
    """
    df = pd.read_csv(path)
    df["procedure_date"] = pd.to_datetime(df["procedure_date"], format="%m/%d/%Y")

    agg = df.groupby("person_id").agg(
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

    # Assign each patient a 'primary provider' = the provider seen most often.
    # This is only used later for provider-level comparisons (steps 6-7),
    # never fed into the PCA/K-Means model itself.
    primary_provider = (
        df.groupby(["person_id", "provider_name"])
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False)
        .drop_duplicates("person_id")[["person_id", "provider_name"]]
        .rename(columns={"provider_name": "primary_provider"})
    )
    agg = agg.merge(primary_provider, on="person_id", how="left")

    return df, agg


# Feature columns used for PCA / clustering
FEATURE_COLS = [
    "total_paid_sum",
    "num_claims",
    "avg_paid",
    "std_paid",
    "max_paid",
    "num_distinct_procedures",
    "num_visits",
    "date_span_days",
    "paid_per_visit",
    "claims_per_visit",
]


def scale_features(agg):
    X = agg[FEATURE_COLS].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


# ---------------------------------------------------------------------------
# STEP 2: PCA -> 2 principal components
# ---------------------------------------------------------------------------
def run_pca(X_scaled, n_components=2):
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    pcs = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_
    print(f"Explained variance by PC1, PC2: {explained}, total={explained.sum():.2%}")
    return pcs, pca, explained


def plot_pca_scatter(pcs, save_name="01_pca_scatter.png"):
    plt.figure(figsize=(7, 6))
    plt.scatter(pcs[:, 0], pcs[:, 1], s=8, alpha=0.5, color="steelblue")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("Patients projected onto 2 Principal Components")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, save_name))
    plt.close()


# ---------------------------------------------------------------------------
# STEP 3: K-Means clustering on the PCA output
# ---------------------------------------------------------------------------
def choose_k(pcs, k_range=range(2, 8)):
    """Elbow method (inertia) + silhouette score to help pick k."""
    inertias, sils = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(pcs)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(pcs, labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(list(k_range), inertias, marker="o")
    axes[0].set_title("Elbow Method")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(list(k_range), sils, marker="o", color="darkorange")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Score")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "02_k_selection.png"))
    plt.close()
    return list(k_range), inertias, sils


def run_kmeans(pcs, k):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(pcs)
    return km, labels


def plot_clusters(pcs, labels, save_name="03_kmeans_clusters.png"):
    plt.figure(figsize=(7.5, 6))
    scatter = plt.scatter(pcs[:, 0], pcs[:, 1], c=labels, cmap="tab10", s=10, alpha=0.6)
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("K-Means Clusters on PCA-reduced data")
    plt.legend(*scatter.legend_elements(), title="Cluster", loc="best")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, save_name))
    plt.close()


# ---------------------------------------------------------------------------
# STEP 4: Distance from nearest cluster centroid (outlier metric)
# ---------------------------------------------------------------------------
def add_distance_to_centroid(pcs, km, labels):
    centroids = km.cluster_centers_
    distances = np.linalg.norm(pcs - centroids[labels], axis=1)
    return distances


def plot_distance_distribution(distances, save_name="04_distance_distribution.png"):
    plt.figure(figsize=(7, 4.5))
    sns.histplot(distances, bins=60, color="crimson", kde=True)
    plt.xlabel("Distance from nearest cluster centroid")
    plt.title("Distribution of outlier distance across all patients")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, save_name))
    plt.close()


# ---------------------------------------------------------------------------
# STEP 5: Interpret & rename clusters based on total_paid_sum
# ---------------------------------------------------------------------------
def interpret_clusters(agg):
    summary = (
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
    return summary


def assign_cluster_names(summary):
    """Rank clusters by avg total paid and assign human-readable labels."""
    ordered = summary.sort_values("avg_total_paid").reset_index(drop=True)
    n = len(ordered)
    base_names = ["Low-cost / routine care", "Moderate-cost care",
                  "High-cost / complex care", "Very high-cost / intensive care"]
    # If more clusters than named tiers, extend generically
    names = base_names[:n] if n <= len(base_names) else \
        base_names + [f"Tier {i+1} cost" for i in range(n - len(base_names))]
    mapping = dict(zip(ordered["cluster"], names))
    return mapping


def plot_cluster_profile(summary, save_name="05_cluster_profile.png"):
    plt.figure(figsize=(8, 5))
    sns.barplot(data=summary, x="cluster_name", y="avg_total_paid", hue="cluster_name", palette="viridis", legend=False)
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Average total paid per patient ($)")
    plt.xlabel("")
    plt.title("Cluster profiles by average amount paid")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, save_name))
    plt.close()


# ---------------------------------------------------------------------------
# STEP 6: Cluster distribution across providers
# ---------------------------------------------------------------------------
def cluster_distribution_by_provider(agg):
    ct = pd.crosstab(agg["primary_provider"], agg["cluster_name"], normalize="index") * 100
    return ct.round(1)


def plot_cluster_distribution(ct, save_name="06_cluster_distribution_by_provider.png"):
    ct.plot(kind="bar", stacked=True, figsize=(9, 5.5), colormap="viridis")
    plt.ylabel("% of patients")
    plt.xlabel("")
    plt.title("Cluster (patient profile) distribution by provider")
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, save_name))
    plt.close()


# ---------------------------------------------------------------------------
# STEP 7: Provider comparison on distance-from-centroid -> red flags
# ---------------------------------------------------------------------------
def provider_distance_comparison(agg, outlier_quantile=0.95):
    threshold = agg["distance_from_centroid"].quantile(outlier_quantile)
    agg["is_outlier"] = agg["distance_from_centroid"] >= threshold

    summary = (
        agg.groupby("primary_provider")
        .agg(
            n_patients=("person_id", "count"),
            avg_distance=("distance_from_centroid", "mean"),
            pct_outlier_patients=("is_outlier", "mean"),
        )
        .sort_values("pct_outlier_patients", ascending=False)
    )
    summary["pct_outlier_patients"] = (summary["pct_outlier_patients"] * 100).round(2)
    summary["avg_distance"] = summary["avg_distance"].round(3)
    return summary, threshold


def plot_provider_distance(summary, save_name="07_provider_red_flags.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    summary_sorted = summary.sort_values("avg_distance", ascending=False)
    sns.barplot(x=summary_sorted.index, y=summary_sorted["avg_distance"], hue=summary_sorted.index, ax=axes[0], palette="rocket", legend=False)
    axes[0].set_title("Avg. distance-from-centroid by provider")
    axes[0].set_ylabel("Avg distance")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=25)

    summary_sorted2 = summary.sort_values("pct_outlier_patients", ascending=False)
    sns.barplot(x=summary_sorted2.index, y=summary_sorted2["pct_outlier_patients"], hue=summary_sorted2.index, ax=axes[1], palette="rocket", legend=False)
    axes[1].set_title("% of patients flagged as outliers (top 5%) by provider")
    axes[1].set_ylabel("% outlier patients")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=25)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, save_name))
    plt.close()


# ---------------------------------------------------------------------------
# STEP 8: Deep-dive on flagged patients under the red-flag provider(s)
# ---------------------------------------------------------------------------
def deep_dive(df, agg, flagged_provider, top_n=10):
    flagged_patients = (
        agg[(agg["primary_provider"] == flagged_provider) & (agg["is_outlier"])]
        .sort_values("distance_from_centroid", ascending=False)
        .head(top_n)
    )
    detail = df[df["person_id"].isin(flagged_patients["person_id"])].sort_values(
        ["person_id", "procedure_date"]
    )
    return flagged_patients, detail


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------
def main():
    print("STEP 1: Loading & preparing data ...")
    df, agg = load_and_prepare_data()
    X_scaled, scaler = scale_features(agg)
    print(f"  -> {agg.shape[0]} patients, {len(FEATURE_COLS)} features engineered")

    print("STEP 2: Running PCA ...")
    pcs, pca, explained = run_pca(X_scaled)
    plot_pca_scatter(pcs)
    agg["pc1"], agg["pc2"] = pcs[:, 0], pcs[:, 1]

    print("STEP 3: Choosing k & running K-Means ...")
    k_range, inertias, sils = choose_k(pcs)
    best_k = k_range[int(np.argmax(sils))]
    print(f"  -> Silhouette-optimal k = {best_k}")
    km, labels = run_kmeans(pcs, best_k)
    agg["cluster"] = labels
    plot_clusters(pcs, labels)

    print("STEP 4: Computing distance from nearest cluster centroid ...")
    distances = add_distance_to_centroid(pcs, km, labels)
    agg["distance_from_centroid"] = distances
    plot_distance_distribution(distances)

    print("STEP 5: Interpreting & naming clusters ...")
    summary = interpret_clusters(agg)
    name_map = assign_cluster_names(summary)
    agg["cluster_name"] = agg["cluster"].map(name_map)
    summary["cluster_name"] = summary["cluster"].map(name_map)
    plot_cluster_profile(summary)
    print(summary)

    print("STEP 6: Cluster distribution by provider ...")
    ct = cluster_distribution_by_provider(agg)
    plot_cluster_distribution(ct)
    print(ct)

    print("STEP 7: Provider comparison on outlier distance (red flags) ...")
    provider_summary, threshold = provider_distance_comparison(agg)
    plot_provider_distance(provider_summary)
    print(provider_summary)
    flagged_provider = provider_summary.index[0]
    print(f"  -> RED FLAG provider: {flagged_provider}")

    print("STEP 8: Deep dive on flagged provider's most deviant patients ...")
    flagged_patients, detail = deep_dive(df, agg, flagged_provider)
    print(flagged_patients[["person_id", "total_paid_sum", "num_claims", "distance_from_centroid"]])

    # Save all results
    agg.to_csv(os.path.join(RESULTS_DIR, "patient_level_clustered.csv"), index=False)
    summary.to_csv(os.path.join(RESULTS_DIR, "cluster_summary.csv"), index=False)
    ct.to_csv(os.path.join(RESULTS_DIR, "cluster_distribution_by_provider.csv"))
    provider_summary.to_csv(os.path.join(RESULTS_DIR, "provider_red_flag_summary.csv"))
    flagged_patients.to_csv(os.path.join(RESULTS_DIR, "flagged_patients_deep_dive.csv"), index=False)
    detail.to_csv(os.path.join(RESULTS_DIR, "flagged_patients_claim_detail.csv"), index=False)

    print("\nAll outputs saved to outputs/plots and outputs/results")
    return agg, summary, ct, provider_summary, flagged_patients, detail


if __name__ == "__main__":
    main()
