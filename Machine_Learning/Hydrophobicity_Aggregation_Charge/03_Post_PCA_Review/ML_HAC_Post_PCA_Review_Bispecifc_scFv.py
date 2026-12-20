import pandas as pd
import matplotlib.pyplot as plt

# -------------------- Settings --------------------

PLOT_SIZE = (16, 12)
PLOT_DPI = 100

# -------------------- Load PCA Results --------------------

pca_scores_df = pd.read_csv(
    r"C:\Users\meeko\OneDrive\Desktop\ML Practice\Bispecific_scFv\Bispecific_scFv_HAC_PCA_scores.csv"
)

print("Dataset shape:", pca_scores_df.shape)

print("\nFirst 5 rows:")
print(pca_scores_df.head())

print("\nDataset information:")
pca_scores_df.info()

print("\nMissing values:")
print(pca_scores_df.isnull().sum())


# -------------------- Verify PCA Score Export --------------------

derived_features = [
    "Fab_Total_SASA",
    "Hydrophobicity_Score",
    "Aggregation_Score",
    "Charge_Score"
]

required_columns = [
    "Therapeutic"
] + derived_features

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

if not pca_scores_df[derived_features].apply(
    lambda column: pd.to_numeric(
        column, errors="coerce"
    ).notna().all()
).all():
    raise ValueError(
        "Non-numeric values detected in PCA score export."
    )

print("\nPCA score export verification successful.")


# -------------------- Verify Derived PCA Scores --------------------

print("\n" + "=" * 80)
print("DERIVED PCA SCORES")
print("=" * 80)

print("\nFirst 10 Antibody Records:")

print(
    pca_scores_df[
        required_columns
    ].head(10).to_string(index=False)
)


# -------------------- Derived Score Descriptive Statistics --------------------

print("\n" + "=" * 80)
print("DERIVED SCORE DESCRIPTIVE STATISTICS")
print("=" * 80)

score_features = [
    "Hydrophobicity_Score",
    "Aggregation_Score",
    "Charge_Score"
]

score_statistics = pca_scores_df[
    score_features
].describe()

print(score_statistics.to_string())

print(
    "\nNote: Aggregation_Score is derived from a single input feature "
    "(Fab_Total_SAP)."
)


# -------------------- Visualize Derived Score Distributions --------------------

for feature in score_features:

    plt.figure(figsize=PLOT_SIZE, dpi=PLOT_DPI)

    plt.hist(
        pca_scores_df[feature],
        bins=20,
        color="#040454",
        edgecolor="white"
    )

    plt.axvline(
        x=0,
        color="black",
        linestyle="--",
        linewidth=1
    )

    plt.xlabel(feature)
    plt.ylabel("Frequency")
    plt.title(f"{feature} Distribution")

    plt.tight_layout()
    plt.show()


# -------------------- Verify PCA Score Relationships --------------------

print("\n" + "=" * 80)
print("PCA SCORE CORRELATIONS")
print("=" * 80)

score_correlations = pca_scores_df[
    score_features
].corr()

print(score_correlations.to_string())


# -------------------- Visualize PCA Score Relationships --------------------

plt.figure(figsize=PLOT_SIZE, dpi=PLOT_DPI)

plt.imshow(
    score_correlations,
    cmap="RdBu_r",
    interpolation="nearest",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(score_correlations.columns)),
    score_correlations.columns,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(score_correlations.index)),
    score_correlations.index
)

plt.title("PCA Derived Score Correlations")

plt.tight_layout()
plt.show()


# -------------------- Export Reviewed PCA Scores --------------------

pca_scores_df[
    required_columns
].to_csv(
    r"C:\Users\meeko\OneDrive\Desktop\ML Practice\Bispecific_scFv\Bispecific_scFv_HAC_PCA_Reviewed_Scores.csv",
    index=False
)


print("\nPost-PCA review completed successfully.")

print("\nExported file:")
print("1. Bispecific_scFv_HAC_PCA_Reviewed_Scores.csv")