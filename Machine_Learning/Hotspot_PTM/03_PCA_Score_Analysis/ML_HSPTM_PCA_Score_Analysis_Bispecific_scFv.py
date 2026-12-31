import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# -------------------- Settings --------------------

PLOT_SIZE = (16, 12)
PLOT_DPI = 100
TOP_N = 10

# -------------------- Load PCA Results --------------------

try:
    pca_scores_df = pd.read_csv(
    r"C:\Users\meeko\OneDrive\Desktop\ML Practice\Bispecific_scFv\Bispecific_scFv_HSPTM_PCA_Scores.csv"
)
except OSError:
    pca_scores_df = pd.read_csv(r"C:\Users\bunsr\OneDrive\Bunsree\OneDrive\Desktop\ML Practice\Bispecific_scFv\Bispecific_scFv_HSPTM_PCA_Scores.csv")


print("Dataset shape:", pca_scores_df.shape)

print("\nFirst 5 rows:")
print(pca_scores_df.head())

print("\nMissing values:")
print(pca_scores_df.isnull().sum())


# -------------------- Verify PCA Scores --------------------

score_features = [
    "General_Structure_Score",
    "ASN_deamidation_Score",
    "ASP_isomerization_Score",
    "CYS_oxidation_Score",
    "Free_CYS_Score",
    "GLN_deamidation_Score",
    "HIS_oxidation_Score",
    "MET_oxidation_Score",
    "N_glycosylation_Score",
    "TRP_oxidation_Score",
]

required_columns = [
    "Therapeutic"
] + score_features

missing_columns = [
    column for column in required_columns
    if column not in pca_scores_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in PCA score export: {missing_columns}"
    )

if pca_scores_df[required_columns].isnull().any().any():
    raise ValueError(
        "Missing values detected in PCA score export."
    )

if not pca_scores_df[
    score_features
].apply(
    lambda column: pd.to_numeric(
        column, errors="coerce"
    ).notna().all()
).all():
    raise ValueError(
        "Non-numeric values detected in PCA score export."
    )

print("\nPCA score verification successful.")


# -------------------- Identify Extreme Antibodies --------------------

print("\n" + "=" * 80)
print("EXTREME ANTIBODY SCORES")
print("=" * 80)

extreme_results = []

for feature in score_features:

    sorted_scores = pca_scores_df.sort_values(
        feature,
        ascending=True
    )

    lowest_scores = sorted_scores.head(TOP_N).copy()
    lowest_scores["Score_Extreme"] = "Lowest"

    highest_scores = sorted_scores.tail(TOP_N).copy()
    highest_scores["Score_Extreme"] = "Highest"

    extreme_results.extend([
        lowest_scores,
        highest_scores
    ])

    print(f"\n{feature} - Lowest {TOP_N}:")
    print(
        lowest_scores[
            ["Therapeutic", feature]
        ].to_string(index=False)
    )

    print(f"\n{feature} - Highest {TOP_N}:")
    print(
        highest_scores[
            ["Therapeutic", feature]
        ].sort_values(
            feature, ascending=False
        ).to_string(index=False)
    )

extreme_antibodies = pd.concat(
    extreme_results,
    ignore_index=True
)

try:
    extreme_antibodies.to_csv(
        r"C:\Users\meeko\OneDrive\Desktop\ML Practice\Bispecific_scFv\Bispecific_scFv_HSPTM_PCA_Score_Analysis_Extreme_Antibodies.csv",
        index=False
    )
except OSError:
    Path(r"C:\Users\bunsr\OneDrive\Bunsree\OneDrive\Desktop\ML Practice\Bispecific_scFv").mkdir(parents=True, exist_ok=True)
        
    extreme_antibodies.to_csv(
        r"C:\Users\bunsr\OneDrive\Bunsree\OneDrive\Desktop\ML Practice\Bispecific_scFv\Bispecific_scFv_HSPTM_PCA_Score_Analysis_Extreme_Antibodies.csv",
        index=False
    )


# -------------------- Compare Antibody Score Distributions --------------------

for feature in score_features:

    plt.figure(figsize=PLOT_SIZE, dpi=PLOT_DPI)

    plt.boxplot(
        pca_scores_df[feature],
        patch_artist=True,
        tick_labels=[feature]
    )

    plt.ylabel("PCA Score")
    plt.title(f"{feature} Antibody Score Distribution")

    plt.tight_layout()
    plt.show()


# -------------------- Compare Scores Across Therapeutics --------------------

print("\n" + "=" * 80)
print("THERAPEUTIC SCORE COMPARISONS")
print("=" * 80)

therapeutic_statistics = pca_scores_df.copy()

for feature in score_features:
    therapeutic_statistics[f"{feature}_Z"] = (
        (therapeutic_statistics[feature] - therapeutic_statistics[feature].mean())
        / therapeutic_statistics[feature].std()
    )
    therapeutic_statistics[f"{feature}_Percentile"] = (
        therapeutic_statistics[feature].rank(pct=True) * 100
    ).round(1)

z_score_columns = [f"{feature}_Z" for feature in score_features]

# Equal weighting is currently applied to all 10 PCA score features.
# Each feature contributes 10% to the composite HSPTM Z-score.
# Feature-specific weighting may be explored in future model development.

therapeutic_statistics["Composite_HSPTM_Z"] = therapeutic_statistics[z_score_columns].mean(axis=1)
therapeutic_statistics["Composite_HSPTM_Percentile"] = (
    therapeutic_statistics["Composite_HSPTM_Z"].rank(pct=True) * 100
).round(1)

therapeutic_statistics = therapeutic_statistics.sort_values(
    "Composite_HSPTM_Z",
    ascending=True
)

print(therapeutic_statistics.head(20).to_string(index=False))

try:
    therapeutic_statistics.to_csv(
        r"C:\Users\meeko\OneDrive\Desktop\ML Practice\Bispecific_scFv\Bispecific_scFv_HSPTM_PCA_Score_Analysis_Therapeutic_Score_Statistics.csv",
        index=False
    )
except OSError:
    Path(r"C:\Users\bunsr\OneDrive\Bunsree\OneDrive\Desktop\ML Practice\Bispecific_scFv").mkdir(parents=True, exist_ok=True)
        
    therapeutic_statistics.to_csv(
        r"C:\Users\bunsr\OneDrive\Bunsree\OneDrive\Desktop\ML Practice\Bispecific_scFv\Bispecific_scFv_HSPTM_PCA_Score_Analysis_Therapeutic_Score_Statistics.csv",
        index=False
    )


# -------------------- Export PCA Score Analysis Results --------------------

print("\nPCA score analysis completed successfully.")

print("\nExported files:")
print("1. Bispecific_scFv_HSPTM_PCA_Score_Analysis_Extreme_Antibodies.csv")
print("2. Bispecific_scFv_HSPTM_PCA_Score_Analysis_Therapeutic_Score_Statistics.csv")