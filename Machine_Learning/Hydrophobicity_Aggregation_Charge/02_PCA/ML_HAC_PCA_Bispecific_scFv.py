import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from pathlib import Path

# Load data
try:
    df = pd.read_csv(
    r"C:\Users\meeko\OneDrive\Desktop\ML Practice\Bispecific_scFv\ML Practice_Structure_Based_HAC_Module_Bispecific_scFv.csv"
    )
except OSError:
    df = pd.read_csv(r"C:\Users\bunsr\OneDrive\Bunsree\OneDrive\Desktop\ML Practice\Bispecific_scFv\ML Practice_Structure_Based_HAC_Module_Bispecific_scFv.csv")

# Verify successful load with some randomly selected records
print(df.sample(min(5, len(df))))
print(df.describe())

print("First 5 rows:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

# Feature groups
hydrophobicity_features = [
    "Num_Hydrophobic_Patches",
    "Largest_Hydrophobic_Patch_Size",
    "Largest_Hydrophobic_Patch_SASA",
    "Max_Hydrophobic_Patch_Intensity",
    "Mean_Hydrophobic_Patch_Intensity",
    "Sum_Total_Hydrophobic_Patch_SASA",
    "Top_Hydrophobic_Patch_Burden",
    "Num_Aromatic_Patches",
    "Largest_Aromatic_Patch_Size",
    "Largest_Aromatic_Patch_SASA",
    "Max_Aromatic_Patch_Intensity",
    "Mean_Aromatic_Patch_Intensity",
    "Sum_Total_Aromatic_Patch_SASA",
    "Top_Aromatic_Patch_Burden",
    "Hydro_Dipole_Moment_X",
    "Hydro_Dipole_Moment_Y",
    "Hydro_Dipole_Moment_Z",
]

aggregation_features = [
    "Fab_Total_SAP",
]

charge_features = [
    "Net_Charge",
    "Dipole_Moment_X",
    "Dipole_Moment_Y",
    "Dipole_Moment_Z",
    "Complementary_Charge_Patches"
]

# Apply the manual drops from the validation script
manual_drops = {
    "Hydrophobicity": {
        "Max_Aromatic_Patch_Intensity",
        "Mean_Aromatic_Patch_Intensity",
        "Sum_Total_Aromatic_Patch_SASA",
    },
    "Aggregation": set(),
    "Charge": set(),
}


def get_final_features(features, group_name):
    X = df[features].copy()

    non_numeric = X.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise TypeError(
            f"Non-numeric columns in {group_name}: {non_numeric}"
        )

    if X.isnull().any().any():
        missing_columns = X.columns[X.isnull().any()].tolist()
        raise ValueError(
            f"Missing values detected in {group_name}: {missing_columns}"
        )

    variances = X.var()
    zero_variance_features = set(variances[variances == 0].index)
    dropped_features = manual_drops[group_name] | zero_variance_features

    final_features = [
        feature for feature in features
        if feature not in dropped_features
    ]

    if not final_features:
        raise ValueError(f"No usable features remain in {group_name}.")

    print(f"\n{group_name} zero-variance features:")
    print(sorted(zero_variance_features) if zero_variance_features else "None")

    print(f"{group_name} manually dropped features:")
    print(sorted(manual_drops[group_name]) if manual_drops[group_name] else "None")

    print(f"{group_name} final features:")
    print(final_features)

    return final_features


# Filter features before creating the input datasets
hydrophobicity_features = get_final_features(
    hydrophobicity_features, "Hydrophobicity"
)
aggregation_features = get_final_features(
    aggregation_features, "Aggregation"
)
charge_features = get_final_features(
    charge_features, "Charge"
)


# Create three input datasets using the final feature lists
X_hydrophobicity = df[hydrophobicity_features]
X_aggregation = df[aggregation_features]
X_charge = df[charge_features]

print("\nHydrophobicity input shape:")
print(X_hydrophobicity.shape)

print("\nAggregation input shape:")
print(X_aggregation.shape)

print("\nCharge input shape:")
print(X_charge.shape)

# ---------- Visualize Feature Distributions ----------

# Hydrophobicity
X_hydrophobicity.hist(figsize=(15, 12), bins=20)
plt.suptitle("Hydrophobicity Feature Distributions")
plt.tight_layout()
plt.show()

# Aggregation
X_aggregation.hist(figsize=(15, 12), bins=20)
plt.suptitle("Aggregation Feature Distributions")
plt.tight_layout()
plt.show()

# Charge
X_charge.hist(figsize=(15, 8), bins=20)
plt.suptitle("Charge Feature Distributions")
plt.tight_layout()
plt.show()

# ---------- UNSUPERVISED LEARNING ----------

# ---------- Hydrophobicity ----------
# Standardize all hydrophobicity input features
hydrophobicity_scaler = StandardScaler()
X_hydrophobicity_scaled = hydrophobicity_scaler.fit_transform(X_hydrophobicity)

# Create PCA model
hydrophobicity_pca = PCA(n_components=1)

# Combine all hydrophobicity features into one derived component
hydrophobicity_score = hydrophobicity_pca.fit_transform(X_hydrophobicity_scaled).flatten()

# Add the derived output to the dataframe
df["Hydrophobicity_Score"] = hydrophobicity_score

# Print PCA information
print("\nHydrophobicity PCA")
print("Number of input features:", X_hydrophobicity.shape[1])
print("Number of derived outputs:", 1)
print("Variance explained by Hydrophobicity Score:", hydrophobicity_pca.explained_variance_ratio_[0])
print("\nHydrophobicity PCA coefficients:")

hydrophobicity_coefficients = pd.DataFrame(hydrophobicity_pca.components_[0], index=hydrophobicity_features, columns=["Coefficient"])
print(hydrophobicity_coefficients)

# Scatterplot of observations using the derived score
plt.figure(figsize=(8, 6))
plt.scatter(range(len(hydrophobicity_score)), hydrophobicity_score, color="green")
plt.axhline(y=0, color="black", linestyle="--", linewidth=1)
plt.xlabel("Observation")
plt.ylabel("Hydrophobicity Score")
plt.title("Derived Hydrophobicity Score")
plt.show()


# ---------- Aggregation ----------
# Standardize all aggregation input features
aggregation_scaler = StandardScaler()
X_aggregation_scaled = aggregation_scaler.fit_transform(X_aggregation)

# Create PCA model
aggregation_pca = PCA(n_components=1)

# Combine all aggregation features into one derived component
aggregation_score = aggregation_pca.fit_transform(X_aggregation_scaled).flatten()

# Add the derived output to the dataframe
df["Aggregation_Score"] = aggregation_score

# Print PCA information
print("\nAggregation PCA")
print("Number of input features:", X_aggregation.shape[1])
print("Number of derived outputs:", 1)
print("Variance explained by Aggregation Score:", aggregation_pca.explained_variance_ratio_[0])
print("\nAggregation PCA coefficients:")

aggregation_coefficients = pd.DataFrame(aggregation_pca.components_[0], index=aggregation_features, columns=["Coefficient"])
print(aggregation_coefficients)

# Scatterplot of observations using the derived score
plt.figure(figsize=(8, 6))
plt.scatter(range(len(aggregation_score)), aggregation_score, color="blue")
plt.axhline(y=0, color="black", linestyle="--", linewidth=1)
plt.xlabel("Observation")
plt.ylabel("Aggregation Score")
plt.title("Derived Aggregation Score")
plt.show()


# ---------- Charge ----------
# Standardize all charge input features
charge_scaler = StandardScaler()
X_charge_scaled = charge_scaler.fit_transform(X_charge)

# Create PCA model
charge_pca = PCA(n_components=1)

# Combine all charge features into one derived component
charge_score = charge_pca.fit_transform(X_charge_scaled).flatten()

# Add the derived output to the dataframe
df["Charge_Score"] = charge_score

# Print PCA information
print("\nCharge PCA")
print("Number of input features:", X_charge.shape[1])
print("Number of derived outputs:", 1)
print("Variance explained by Charge Score:", charge_pca.explained_variance_ratio_[0])
print("\nCharge PCA coefficients:")

charge_coefficients = pd.DataFrame(charge_pca.components_[0], index=charge_features, columns=["Coefficient"])
print(charge_coefficients)

# Scatterplot of observations using the derived score
plt.figure(figsize=(8, 6))
plt.scatter(range(len(charge_score)), charge_score, color="purple")
plt.axhline(y=0, color="black", linestyle="--", linewidth=1)
plt.xlabel("Observation")
plt.ylabel("Charge Score")
plt.title("Derived Charge Score")
plt.show()


print(df.columns.tolist())
# Run PCA on HAC feature groups and save component scores by Therapeutic.

try:
    df[[
        "Therapeutic",
        "Fab_Total_SASA",
        "Hydrophobicity_Score",
        "Aggregation_Score",
        "Charge_Score",
    ]].to_csv(
        r"C:\Users\meeko\OneDrive\Desktop\ML Practice\Bispecific_scFv\Bispecific_scFv_HAC_PCA_Scores.csv",
        index=False
    )

except OSError:
    Path(r"C:\Users\bunsr\OneDrive\Bunsree\OneDrive\Desktop\ML Practice\Bispecific_scFv").mkdir(parents=True, exist_ok=True)
    df[[
        "Therapeutic",
        "Fab_Total_SASA",
        "Hydrophobicity_Score",
        "Aggregation_Score",
        "Charge_Score",
    ]].to_csv(
            r"C:\Users\bunsr\OneDrive\Bunsree\OneDrive\Desktop\ML Practice\Bispecific_scFv\Bispecific_scFv_HAC_PCA_Scores.csv",
            index=False
        )


# -------------------- Post-PCA Score Verification & Plots --------------------

score_features = [
    "Hydrophobicity_Score",
    "Aggregation_Score",
    "Charge_Score"
]

required_columns = ["Therapeutic", "Fab_Total_SASA"] + score_features

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values detected in PCA score export.")

print("\n" + "=" * 80)
print("DERIVED SCORE DESCRIPTIVE STATISTICS")
print("=" * 80)
print(df[score_features].describe().to_string())

# Derived Score Distributions
for feature in score_features:
    plt.figure(figsize=(16, 12), dpi=100)
    plt.hist(df[feature], bins=20, color="#040454", edgecolor="white")
    plt.axvline(x=0, color="black", linestyle="--", linewidth=1)
    plt.xlabel(feature)
    plt.ylabel("Frequency")
    plt.title(f"{feature} Distribution")
    plt.tight_layout()
    plt.show()

# PCA Score Correlations
print("\n" + "=" * 80)
print("PCA SCORE CORRELATIONS")
print("=" * 80)
score_correlations = df[score_features].corr()
print(score_correlations.to_string())

plt.figure(figsize=(16, 12), dpi=100)
plt.imshow(score_correlations, cmap="RdBu_r", interpolation="nearest", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(score_correlations.columns)), score_correlations.columns, rotation=45, ha="right")
plt.yticks(range(len(score_correlations.index)), score_correlations.index)
plt.title("PCA Derived Score Correlations")
plt.tight_layout()
plt.show()