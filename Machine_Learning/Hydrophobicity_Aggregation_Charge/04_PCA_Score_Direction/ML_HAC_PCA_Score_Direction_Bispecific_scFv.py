import pandas as pd

# -------------------- Load Data --------------------

df = pd.read_csv(
    r"C:\Users\meeko\OneDrive\Desktop\ML Practice\Bispecific_scFv\ML Practice_Structure_Based_HAC_Module_Bispecific_scFv.csv"
)

pca_scores_df = pd.read_csv(
    r"C:\Users\meeko\OneDrive\Desktop\ML Practice\Bispecific_scFv\Bispecific_scFv_HAC_PCA_Scores.csv"
)

print("Dataset shape:", pca_scores_df.shape)


# -------------------- Verify PCA Scores --------------------

score_features = [
    "Hydrophobicity_Score",
    "Aggregation_Score",
    "Charge_Score"
]

required_columns = [
    "Therapeutic",
    "Fab_Total_SASA"
] + score_features

missing_columns = [
    column for column in required_columns
    if column not in pca_scores_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in PCA score export: {missing_columns}"
    )

if not df["Therapeutic"].equals(
    pca_scores_df["Therapeutic"]
):
    raise ValueError(
        "Original dataset and PCA scores do not match."
    )

if pca_scores_df[required_columns].isnull().any().any():
    raise ValueError(
        "Missing values detected in PCA score export."
    )

print("\nPCA score verification successful.")


# -------------------- Establish PCA Score Direction --------------------

direction_features = {
    "Hydrophobicity_Score": "Sum_Total_Hydrophobic_Patch_SASA",
    "Aggregation_Score": "Fab_Total_SAP",
    "Charge_Score": "Net_Charge"
}

direction_results = {}

print("\n" + "=" * 80)
print("PCA SCORE DIRECTION")
print("=" * 80)

for score, feature in direction_features.items():

    if feature not in df.columns:
        raise ValueError(
            f"Missing direction reference feature: {feature}"
        )

    correlation = pca_scores_df[score].corr(
        df[feature]
    )

    if pd.isna(correlation) or correlation == 0:
        raise ValueError(
            f"Unable to establish direction for {score}."
        )

    direction = 1 if correlation > 0 else -1

    direction_results[score] = direction

    print(f"\n{score}:")
    print(f"Reference feature: {feature}")
    print(f"Correlation: {correlation:.4f}")
    print(f"Direction: {direction}")


# -------------------- Apply PCA Score Direction --------------------

final_scores_df = pca_scores_df[required_columns].copy()

for score, direction in direction_results.items():

    final_scores_df[score] = (
        final_scores_df[score] * direction
    )


# -------------------- Verify Final PCA Score Direction --------------------

print("\n" + "=" * 80)
print("FINAL PCA SCORE DIRECTION")
print("=" * 80)

for score, feature in direction_features.items():

    correlation = final_scores_df[score].corr(
        df[feature]
    )

    print(f"{score}: {correlation:.4f}")


# -------------------- Export Final PCA Scores --------------------

final_scores_df.to_csv(
    r"C:\Users\meeko\OneDrive\Desktop\ML Practice\Bispecific_scFv\Bispecific_scFv_HAC_PCA_Final_Scores.csv",
    index=False
)


print("\nPCA score direction completed successfully.")

print("\nExported file:")
print("1. Bispecific_scFv_HAC_PCA_Final_Scores.csv")