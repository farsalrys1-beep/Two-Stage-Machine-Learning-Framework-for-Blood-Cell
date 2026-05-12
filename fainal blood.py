import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import gaussian_kde

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    balanced_accuracy_score,
    confusion_matrix
)

# =========================================================
# 1) Load Data
# =========================================================
df = pd.read_csv("/Users/farisalrayes/Desktop/blood_cell_anomaly_detection.csv")

# =========================================================
# 2) Exploratory Data Analysis (EDA)
# =========================================================
if "cell_type" in df.columns:
    # Distribution of cell types
    plt.figure(figsize=(12, 6))
    sns.countplot(data=df, y="cell_type", order=df["cell_type"].value_counts().index)
    plt.title("Distribution of cell_type", fontsize=16, fontweight="bold")
    plt.xlabel("Count")
    plt.ylabel("Cell Type")
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
# Infected cases only
# ---------------------------------------------------------
infected_cases = df[df["anomaly_label"] == 1].copy()

# Donut charts by sex and age group
if "patient_sex" in infected_cases.columns and "patient_age_group" in infected_cases.columns:
    age_by_gender = infected_cases.groupby(["patient_sex", "patient_age_group"]).size().unstack(fill_value=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
    colors = sns.color_palette("pastel")[0:5]

    if "F" in age_by_gender.index:
        female_data = age_by_gender.loc["F"]
        ax1.pie(
            female_data,
            labels=female_data.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=colors,
            pctdistance=0.85
        )
        centre_circle = plt.Circle((0, 0), 0.70, fc="white")
        ax1.add_artist(centre_circle)
        ax1.set_title("Infected Females by Age Group", fontsize=14, fontweight="bold")

    if "M" in age_by_gender.index:
        male_data = age_by_gender.loc["M"]
        ax2.pie(
            male_data,
            labels=male_data.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=colors,
            pctdistance=0.85
        )
        centre_circle = plt.Circle((0, 0), 0.70, fc="white")
        ax2.add_artist(centre_circle)
        ax2.set_title("Infected Males by Age Group", fontsize=14, fontweight="bold")

    plt.suptitle("Blood Disease Distribution: Age Groups per Gender", fontsize=18, fontweight="bold", y=1.0)
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
# Disease prevalence by demographic segment
# ---------------------------------------------------------
infected_df = df[df["anomaly_label"] == 1].copy()

def create_segment(row):
    if row["patient_age_group"] not in ["Adult", "Elderly"]:
        return "Child"
    return "Male" if row["patient_sex"] == "M" else "Female"

if "patient_age_group" in infected_df.columns and "patient_sex" in infected_df.columns:
    infected_df["demographic_segment"] = infected_df.apply(create_segment, axis=1)

    plt.figure(figsize=(16, 8))
    ax = sns.countplot(
        data=infected_df,
        x="disease_category",
        hue="demographic_segment",
        palette={"Male": "#3498db", "Female": "#e74c3c", "Child": "#2ecc71"}
    )

    plt.xticks(rotation=30, ha="right", fontsize=12, fontweight="bold")
    plt.yticks(fontsize=11)
    plt.title("Comparison of Disease Prevalence: Men vs Women vs Children", fontsize=18, fontweight="bold", pad=20)
    plt.xlabel("Disease Category", fontsize=14, fontweight="bold")
    plt.ylabel("Number of Cases", fontsize=14, fontweight="bold")
    plt.legend(title="Demographic Group", fontsize=12, title_fontsize=13)

    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(
                f"{int(height)}",
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="center",
                xytext=(0, 8),
                textcoords="offset points",
                fontsize=10,
                fontweight="bold",
                color="black"
            )

    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
# Violin plots for healthy vs anomaly
# ---------------------------------------------------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 7))

sns.violinplot(
    data=df, x="anomaly_label", y="circularity",
    hue="anomaly_label", palette="muted", ax=ax1, inner="quartile", legend=False
)
ax1.set_title("Cell Circularity", fontsize=14, fontweight="bold")
ax1.set_xticks([0, 1])
ax1.set_xticklabels(["Healthy (0)", "Anomaly (1)"])
ax1.set_ylabel("Score (0 to 1)")

sns.violinplot(
    data=df, x="anomaly_label", y="eccentricity",
    hue="anomaly_label", palette="pastel", ax=ax2, inner="quartile", legend=False
)
ax2.set_title("Cell Eccentricity", fontsize=14, fontweight="bold")
ax2.set_xticks([0, 1])
ax2.set_xticklabels(["Healthy (0)", "Anomaly (1)"])
ax2.set_ylabel("Score (0 to 1)")

sns.violinplot(
    data=df, x="anomaly_label", y="membrane_smoothness",
    hue="anomaly_label", palette="deep", ax=ax3, inner="quartile", legend=False
)
ax3.set_title("Membrane Smoothness", fontsize=14, fontweight="bold")
ax3.set_xticks([0, 1])
ax3.set_xticklabels(["Healthy (0)", "Anomaly (1)"])
ax3.set_ylabel("Smoothness Index")

plt.suptitle("Morphological Feature Analysis: Shape & Texture Metrics", fontsize=20, fontweight="bold", y=1.03)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Box plots for advanced morphological features
# ---------------------------------------------------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 10))

plots = [
    (ax1, "granularity_score", "Cytoplasmic Granularity", "viridis"),
    (ax2, "lobularity_score", "Nuclear Lobularity", "magma"),
    (ax3, "chromatin_density", "Chromatin Density", "rocket")
]

for ax, column, title, pal in plots:
    sns.boxplot(
        data=df, x="cell_type", y=column,
        hue="cell_type", palette=pal, ax=ax, legend=False
    )
    ax.set_title(title, fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Cell Type", fontsize=14, fontweight="bold")
    ax.set_xticks(range(len(df["cell_type"].unique())))
    ax.set_xticklabels(df["cell_type"].unique(), rotation=45, ha="right", fontsize=12, fontweight="bold")

plt.suptitle("Comparison of Advanced Morphological Features by Cell Type", fontsize=22, fontweight="bold", y=1.02)
plt.tight_layout(pad=3.0)
plt.show()

# ---------------------------------------------------------
# Density comparison helper
# ---------------------------------------------------------
plt.style.use("default")
plt.rcParams["figure.figsize"] = (16, 10)
plt.rcParams["font.size"] = 11

def plot_density_comparison(ax, group1, group2, label1, label2, color1, color2, xlabel, panel_label, title_note=""):
    group1 = pd.Series(group1).dropna()
    group2 = pd.Series(group2).dropna()

    if len(group1) < 5 or len(group2) < 5:
        ax.text(0.5, 0.5, "Not enough data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(panel_label)
        return

    x_min = min(group1.min(), group2.min())
    x_max = max(group1.max(), group2.max())
    x_pad = (x_max - x_min) * 0.1 if x_max > x_min else 1
    x_vals = np.linspace(x_min - x_pad, x_max + x_pad, 400)

    kde1 = gaussian_kde(group1)
    kde2 = gaussian_kde(group2)

    y1 = kde1(x_vals)
    y2 = kde2(x_vals)

    ax.plot(x_vals, y1, color=color1, linewidth=2.5, label=f"{label1} dens.")
    ax.plot(x_vals, y2, color=color2, linewidth=2.5, label=f"{label2} dens.")

    qs = [0.10, 0.25, 0.50, 0.75, 0.90]
    q1 = np.quantile(group1, qs)
    q2 = np.quantile(group2, qs)

    yq1 = kde1(q1)
    yq2 = kde2(q2)

    ax.scatter(q1, yq1, s=75, color=color1, edgecolor="black", zorder=5, label=f"{label1} prop.")
    ax.scatter(q2, yq2, s=75, color=color2, edgecolor="black", zorder=5, label=f"{label2} prop.")

    for i, (x, y) in enumerate(zip(q1, yq1), start=1):
        ax.vlines(x, 0, y, color=color1, linestyle="dotted", linewidth=1)
        ax.text(
            x, y + y1.max() * 0.03, str(i),
            ha="center", va="bottom", fontsize=10,
            bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="gray")
        )

    for i, (x, y) in enumerate(zip(q2, yq2), start=1):
        ax.vlines(x, 0, y, color=color2, linestyle="dotted", linewidth=1)
        ax.text(
            x, y + y2.max() * 0.03, str(i),
            ha="center", va="bottom", fontsize=10,
            bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="gray")
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.set_title(panel_label, loc="left", fontsize=18, fontweight="bold", pad=10)

    if title_note:
        ax.text(0.5, 1.02, title_note, transform=ax.transAxes, ha="center", va="bottom", fontsize=12)

    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_ylabel("Relative point positions")

    txt = (
        f"mean {label1} = {group1.mean():.2f}\n"
        f"mean {label2} = {group2.mean():.2f}\n"
        f"var {label1} = {group1.var():.2f}\n"
        f"var {label2} = {group2.var():.2f}"
    )
    ax.text(0.98, 0.95, txt, transform=ax.transAxes, ha="right", va="top", fontsize=10)

    handles1, labels1 = ax.get_legend_handles_labels()
    ax.legend(handles1, labels1, frameon=False, fontsize=9, loc="upper left")

# ---------------------------------------------------------
# Publication-style comparisons
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(18, 11))
plt.subplots_adjust(hspace=0.35, wspace=0.28)

g1 = df[df["anomaly_label"] == 0]["granularity_score"]
g2 = df[df["anomaly_label"] == 1]["granularity_score"]
plot_density_comparison(
    axes[0, 0], g1, g2,
    "Healthy", "Anomaly",
    "gray", "#e78aa0",
    "Granularity score",
    "a",
    "Healthy vs Anomaly"
)

g1 = df[df["disease_category"] == "Normal_WBC"]["chromatin_density"]
g2 = df[df["disease_category"] == "Leukemia"]["chromatin_density"]
plot_density_comparison(
    axes[0, 1], g1, g2,
    "Normal_WBC", "Leukemia",
    "forestgreen", "firebrick",
    "Chromatin density",
    "b",
    "Normal WBC vs Leukemia"
)

g1 = df[df["cell_type"] == "Neutrophil"]["lobularity_score"]
g2 = df[df["cell_type"] == "Hypersegmented_Neutrophil"]["lobularity_score"]
plot_density_comparison(
    axes[1, 0], g1, g2,
    "Neutrophil", "Hyperseg.",
    "#2b8cbe", "#6a3d9a",
    "Lobularity score",
    "c",
    "Neutrophil vs Hypersegmented Neutrophil"
)

g1 = df[df["cell_type"] == "Normal_RBC"]["cell_area_px"]
g2 = df[df["cell_type"] == "Sickle_Cell"]["cell_area_px"]
plot_density_comparison(
    axes[1, 1], g1, g2,
    "Normal_RBC", "Sickle_Cell",
    "#3c8dd0", "#7b4ab2",
    "Cell area (px)",
    "d",
    "Normal RBC vs Sickle Cell"
)

plt.suptitle("Publication-Style Morphological Comparisons", fontsize=20, fontweight="bold", y=0.98)
plt.tight_layout()
plt.show()

# =========================================================
# 3) Regression Model
# =========================================================
threshold = 0.60
reg_target = "cytodiffusion_anomaly_score"

reg_drop_cols = [
    "cell_id",
    "anomaly_label",
    "cell_type",
    "disease_category",
    "cytodiffusion_classification_confidence",
    "labeller_confidence_score"
]

X_reg = df.drop(columns=[reg_target] + [c for c in reg_drop_cols if c in df.columns], errors="ignore")
y_reg = df[reg_target]

num_cols_reg = X_reg.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols_reg = X_reg.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

num_pipe_reg = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipe_reg = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor_reg = ColumnTransformer([
    ("num", num_pipe_reg, num_cols_reg),
    ("cat", cat_pipe_reg, cat_cols_reg)
])

reg_model = Pipeline([
    ("preprocessor", preprocessor_reg),
    ("regressor", ExtraTreesRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ))
])

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

reg_model.fit(X_train_reg, y_train_reg)
y_pred_reg = reg_model.predict(X_test_reg)

mae = mean_absolute_error(y_test_reg, y_pred_reg)
mse = mean_squared_error(y_test_reg, y_pred_reg)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_reg, y_pred_reg)

print("=== Regression Metrics ===")
print("MAE :", round(mae, 4))
print("MSE :", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("R2  :", round(r2, 4))

# =========================================================
# 4) Classification Model
# =========================================================
cls_target = "disease_category"

df_cls = df[df["cytodiffusion_anomaly_score"] >= threshold].copy()
df_cls = df_cls.dropna(subset=[cls_target])

df_cls = df_cls[~df_cls["disease_category"].isin([
    "Normal_WBC", "Normal_RBC", "Normal_Platelet", "Artefact"
])].copy()

cls_drop_cols = [
    "cell_id",
    "anomaly_label",
    "cell_type",
    "disease_category",
    "cytodiffusion_anomaly_score",
    "cytodiffusion_classification_confidence",
    "labeller_confidence_score"
]

X_cls = df_cls.drop(columns=[c for c in cls_drop_cols if c in df_cls.columns], errors="ignore")
y_cls = df_cls[cls_target]

num_cols_cls = X_cls.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols_cls = X_cls.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

num_pipe_cls = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipe_cls = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor_cls = ColumnTransformer([
    ("num", num_pipe_cls, num_cols_cls),
    ("cat", cat_pipe_cls, cat_cols_cls)
])

cls_model = Pipeline([
    ("preprocessor", preprocessor_cls),
    ("classifier", LogisticRegression(
        max_iter=3000,
        solver="lbfgs"
    ))
])

X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42, stratify=y_cls
)

cls_model.fit(X_train_cls, y_train_cls)
y_pred_cls = cls_model.predict(X_test_cls)

acc = accuracy_score(y_test_cls, y_pred_cls)
precision_macro = precision_score(y_test_cls, y_pred_cls, average="macro", zero_division=0)
recall_macro = recall_score(y_test_cls, y_pred_cls, average="macro", zero_division=0)
f1_macro = f1_score(y_test_cls, y_pred_cls, average="macro", zero_division=0)
balanced_acc = balanced_accuracy_score(y_test_cls, y_pred_cls)

print("\n=== Classification Metrics ===")
print("Accuracy          :", round(acc, 4))
print("Balanced Accuracy :", round(balanced_acc, 4))
print("Precision (Macro) :", round(precision_macro, 4))
print("Recall (Macro)    :", round(recall_macro, 4))
print("F1-score (Macro)  :", round(f1_macro, 4))
print("\nClassification Report:")
print(classification_report(y_test_cls, y_pred_cls, zero_division=0))

# =========================================================
# 5) Regression Plots
# =========================================================
plt.style.use("default")
sns.set_theme(style="darkgrid")

residuals = y_test_reg - y_pred_reg

# Actual vs Predicted
plt.figure(figsize=(12, 8))
plt.scatter(y_test_reg, y_pred_reg, alpha=0.5)
plt.plot(
    [y_test_reg.min(), y_test_reg.max()],
    [y_test_reg.min(), y_test_reg.max()],
    linestyle="--",
    linewidth=3
)
plt.title("Actual vs Predicted Anomaly Score", fontsize=22, fontweight="bold")
plt.xlabel("Actual Anomaly Score", fontsize=18)
plt.ylabel("Predicted Anomaly Score", fontsize=18)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()

# Residual Distribution
plt.figure(figsize=(12, 8))
sns.histplot(residuals, bins=30, kde=True)
plt.title("Residual Distribution", fontsize=22, fontweight="bold")
plt.xlabel("Residual", fontsize=18)
plt.ylabel("Count", fontsize=18)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()

# Feature Importance
feature_names = reg_model.named_steps["preprocessor"].get_feature_names_out()
importances = reg_model.named_steps["regressor"].feature_importances_

feature_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(
    data=feature_importance_df,
    x="Importance",
    y="Feature",
    hue="Feature",
    palette="viridis",
    legend=False
)
plt.title("Top 10 Morphological Features for Anomaly Detection", fontsize=18, fontweight="bold")
plt.xlabel("Importance", fontsize=14)
plt.ylabel("Feature", fontsize=14)
plt.tight_layout()
plt.show()

# =========================================================
# 6) Classification Plots
# =========================================================
cm = confusion_matrix(y_test_cls, y_pred_cls)
labels = sorted(y_cls.unique())

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)
plt.title("Classification Confusion Matrix", fontsize=18, fontweight="bold")
plt.xlabel("Predicted Class", fontsize=14)
plt.ylabel("Actual Class", fontsize=14)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

cls_metrics_df = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Balanced Accuracy",
        "Precision (Macro)",
        "Recall (Macro)",
        "F1-score (Macro)"
    ],
    "Value": [
        acc,
        balanced_acc,
        precision_macro,
        recall_macro,
        f1_macro
    ]
})

plt.figure(figsize=(10, 6))
sns.barplot(
    data=cls_metrics_df,
    x="Value",
    y="Metric",
    hue="Metric",
    palette="viridis",
    legend=False
)
plt.title("Classification Metrics", fontsize=18, fontweight="bold")
plt.xlabel("Score", fontsize=14)
plt.ylabel("Metric", fontsize=14)
plt.xlim(0, 1.05)
plt.tight_layout()
plt.show()

# =========================================================
# 7) Linked Two-Stage Framework
# =========================================================
def linked_prediction(input_df, reg_model, cls_model, threshold=0.60):
    data = input_df.copy()

    reg_input = data[X_reg.columns].copy()
    data["predicted_anomaly_score"] = reg_model.predict(reg_input)

    data["predicted_status"] = np.where(
        data["predicted_anomaly_score"] >= threshold,
        "Potentially Abnormal",
        "Likely Normal"
    )

    data["predicted_disease"] = pd.Series(index=data.index, dtype="object")

    mask = data["predicted_anomaly_score"] >= threshold
    if mask.sum() > 0:
        cls_input = data.loc[mask, X_cls.columns].copy()
        data.loc[mask, "predicted_disease"] = cls_model.predict(cls_input)

    return data

# ---------------------------------------------------------
# Apply linked model to test-related rows
# ---------------------------------------------------------
common_cols = list(set(X_reg.columns).union(set(X_cls.columns)))
test_input = df.loc[X_test_reg.index, common_cols].copy()

for col in ["cell_id", "cell_type", "disease_category", "cytodiffusion_anomaly_score"]:
    if col in df.columns and col not in test_input.columns:
        test_input[col] = df.loc[X_test_reg.index, col]

final_results = linked_prediction(
    input_df=test_input,
    reg_model=reg_model,
    cls_model=cls_model,
    threshold=threshold
)

abnormal_only = final_results[final_results["predicted_anomaly_score"] >= threshold].copy()

# Linked model outcome plot
plt.figure(figsize=(8, 5))
sns.countplot(data=final_results, x="predicted_status", hue="predicted_status", palette="Set2", legend=False)
plt.title("Linked Model Outcome: Normal vs Abnormal", fontsize=16, fontweight="bold")
plt.xlabel("Predicted Status")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# Predicted disease distribution
if len(abnormal_only) > 0:
    plt.figure(figsize=(10, 6))
    sns.countplot(
        data=abnormal_only,
        y="predicted_disease",
        order=abnormal_only["predicted_disease"].value_counts().index,
        hue="predicted_disease",
        palette="viridis",
        legend=False
    )
    plt.title("Predicted Disease Distribution for Abnormal Cells", fontsize=16, fontweight="bold")
    plt.xlabel("Count")
    plt.ylabel("Predicted Disease")
    plt.tight_layout()
    plt.show()

# =========================================================
# 8) One sample test above threshold
# =========================================================
