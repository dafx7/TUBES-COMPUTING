# ============================================================
# EDUCATIONAL REPORT DASHBOARD - ML PIPELINE
# Scholarship Eligibility: Classification, Regression, Clustering
# Author  : [Your Name]
# Version : 1.0 (Production-Ready)
# ============================================================
# To convert to Jupyter Notebook:
#   pip install jupytext
#   jupytext --to notebook notebook_beasiswa_ml.py

# %% [markdown]
# # 🎓 Scholarship Eligibility ML Pipeline
# **Goal:** Predict scholarship eligibility (`Status_Kelayakan`),
# estimate scholarship amount (`Jumlah_Beasiswa_Per_Semester`),
# and segment students into meaningful clusters for the dashboard.

# %%
# ──────────────────────────────────────────────────────────────
# 0. IMPORTS & GLOBAL CONFIG
# ──────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    mean_squared_error, r2_score, accuracy_score
)

# Models
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    RandomForestRegressor, AdaBoostClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans

# Imbalance handling
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Export
import joblib
import os

# Reproducibility
SEED = 42
np.random.seed(SEED)

OUTPUT_DIR = "exported_models"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("✅ All libraries loaded successfully.")


# %% [markdown]
# ---
# ## 1. DATA LOADING & EDA

# %%
# ──────────────────────────────────────────────────────────────
# 1.1 Load Dataset
# ──────────────────────────────────────────────────────────────
df = pd.read_csv("dataset_kelayakan_beasiswa.csv")
print(f"Shape: {df.shape}")
print(f"\nMissing values:\n{df.isnull().sum()}")
df.head()

# %%
# ──────────────────────────────────────────────────────────────
# 1.2 Target Distribution
# ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Classification target
counts = df["Status_Kelayakan"].value_counts()
axes[0].bar(counts.index, counts.values, color=["#e74c3c", "#2ecc71"], edgecolor="black")
axes[0].set_title("Distribusi Status Kelayakan", fontsize=14, fontweight="bold")
axes[0].set_ylabel("Jumlah Mahasiswa")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 10, f"{v}\n({v/len(df)*100:.1f}%)", ha="center", fontsize=11)

# Regression target (non-zero only)
eligible_amounts = df[df["Jumlah_Beasiswa_Per_Semester"] > 0]["Jumlah_Beasiswa_Per_Semester"]
axes[1].hist(eligible_amounts, bins=30, color="#3498db", edgecolor="black", alpha=0.8)
axes[1].set_title("Distribusi Jumlah Beasiswa (Mahasiswa Layak)", fontsize=14, fontweight="bold")
axes[1].set_xlabel("Jumlah Beasiswa (Rp)")
axes[1].set_ylabel("Frekuensi")

plt.suptitle("Target Variable Analysis", fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/eda_target_distribution.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"\n⚠️  Class Imbalance: Tidak Layak={counts['Tidak Layak']}, Layak={counts['Layak']}")
print(f"   Ratio: {counts['Tidak Layak']/counts['Layak']:.1f}:1 → SMOTE will be applied")

# %%
# ──────────────────────────────────────────────────────────────
# 1.3 Correlation Heatmap (Numerical Features)
# ──────────────────────────────────────────────────────────────
NUMERICAL_FEATURES = [
    "IPK", "Semester", "Pendapatan_Orang_Tua", "Jumlah_Tanggungan",
    "Jumlah_Kegiatan_Relawan", "Skor_Motivasi_Tertulis",
    "Skor_Keaktifan_Kampus", "Rekam_Ketidakhadiran", "Skor_Literasi_Finansial"
]

# Encode target for correlation analysis
df["Status_Kelayakan_Enc"] = (df["Status_Kelayakan"] == "Layak").astype(int)

corr_df = df[NUMERICAL_FEATURES + ["Status_Kelayakan_Enc", "Jumlah_Beasiswa_Per_Semester"]].corr()

plt.figure(figsize=(12, 9))
mask = np.triu(np.ones_like(corr_df, dtype=bool))
sns.heatmap(
    corr_df, mask=mask, annot=True, fmt=".2f",
    cmap="RdYlGn", center=0, linewidths=0.5,
    annot_kws={"size": 9}
)
plt.title("Correlation Heatmap – Numerical Features vs Targets", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/eda_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

# Check correlation with classification target
corr_with_target = corr_df["Status_Kelayakan_Enc"].drop("Status_Kelayakan_Enc").sort_values(key=abs, ascending=False)
print("\nCorrelation with Status_Kelayakan (Layak=1):")
print(corr_with_target.to_string())

# %%
# ──────────────────────────────────────────────────────────────
# 1.4 Feature Definition & Selection Rationale
# ──────────────────────────────────────────────────────────────
# WHY WE DROP 'Jenis_Kelamin':
#   Gender has no ethical or statistical justification for scholarship
#   allocation. Including it risks introducing discriminatory bias.
#   We drop it proactively (fairness-aware ML).
#
# WHY WE KEEP THESE CATEGORICALS:
#   Jurusan, Pekerjaan_Orang_Tua, Status_Tempat_Tinggal, Asal_Daerah
#   → Socioeconomic indicators that are highly relevant for need-based
#     scholarships in the Indonesian context.

CATEGORICAL_FEATURES = [
    "Jurusan", "Pernah_Mengulang", "Pekerjaan_Orang_Tua",
    "Status_Tempat_Tinggal", "Asal_Daerah", "Aktif_Organisasi",
    "Pengalaman_Magang", "Surat_Rekomendasi", "Pernah_Mendapat_Beasiswa",
    "Pernah_Melawan_Hukum"
    # "Jenis_Kelamin" ← intentionally excluded (fairness / bias prevention)
]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET_CLF = "Status_Kelayakan"
TARGET_REG = "Jumlah_Beasiswa_Per_Semester"

X = df[ALL_FEATURES].copy()
y_clf = df[TARGET_CLF].copy()          # "Layak" / "Tidak Layak"
y_reg = df[TARGET_REG].copy()          # integer amount

print(f"Features used: {len(ALL_FEATURES)} ({len(NUMERICAL_FEATURES)} num + {len(CATEGORICAL_FEATURES)} cat)")
print(f"Dropped: Jenis_Kelamin (fairness-aware ML)")


# %% [markdown]
# ---
# ## 2. PREPROCESSING PIPELINE

# %%
# ──────────────────────────────────────────────────────────────
# 2.1 Build ColumnTransformer (shared by Clf & Reg)
# ──────────────────────────────────────────────────────────────
# WHY ColumnTransformer?
#   Single object that applies different transformations to different
#   column subsets. Makes inference reproducible — the AI Eng team
#   only needs to call preprocessor.transform(X_new) with raw data.

numerical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),  # robust to outliers
    ("scaler", StandardScaler()),                   # zero mean, unit variance
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    # WHY OneHotEncoder?
    #   None of our categoricals have natural ordinal ranking
    #   (e.g., Jurusan: Teknik ≠ > Kedokteran). OHE avoids
    #   imposing false numeric order.
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, NUMERICAL_FEATURES),
    ("cat", categorical_transformer, CATEGORICAL_FEATURES),
])

print("✅ ColumnTransformer built.")

# %%
# ──────────────────────────────────────────────────────────────
# 2.2 Train-Test Split
# ──────────────────────────────────────────────────────────────
X_train, X_test, y_clf_train, y_clf_test = train_test_split(
    X, y_clf,
    test_size=0.2,
    random_state=SEED,
    stratify=y_clf  # preserve class ratio in both splits
)

# Regression split mirrors the classification split indices
_, _, y_reg_train, y_reg_test = train_test_split(
    X, y_reg,
    test_size=0.2,
    random_state=SEED,
    stratify=y_clf   # same stratify so splits are aligned
)

print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")
print(f"Train Layak: {(y_clf_train=='Layak').sum()} | Train Tidak Layak: {(y_clf_train=='Tidak Layak').sum()}")


# %% [markdown]
# ---
# ## 3. REGRESSION TASK — Predicting `Jumlah_Beasiswa_Per_Semester`

# %%
# ──────────────────────────────────────────────────────────────
# 3.1 Why Filter to Eligible Students Only?
# ──────────────────────────────────────────────────────────────
# The 1,462 students with 0 scholarship are "Tidak Layak".
# Training a regressor on these zeros would:
#   (a) skew the model toward predicting near-zero for everyone, and
#   (b) conflate two distinct phenomena: eligibility (classification)
#       and amount (regression).
# Best practice: two-stage approach.
#   Stage 1 → Classifier decides Layak/Tidak Layak.
#   Stage 2 → Regressor (trained only on Layak) predicts the amount.
# At inference the AI Eng team calls clf first, then reg if Layak.

mask_train_eligible = y_reg_train > 0
mask_test_eligible  = y_reg_test  > 0

X_reg_train = X_train[mask_train_eligible]
y_reg_train_f = y_reg_train[mask_train_eligible]
X_reg_test  = X_test[mask_test_eligible]
y_reg_test_f  = y_reg_test[mask_test_eligible]

print(f"Regression train set (Layak only): {X_reg_train.shape[0]} rows")
print(f"Regression test set  (Layak only): {X_reg_test.shape[0]}")

# %%
# ──────────────────────────────────────────────────────────────
# 3.2 Train Regression Models
# ──────────────────────────────────────────────────────────────
def evaluate_regressor(name, model, X_tr, y_tr, X_te, y_te):
    """Fit, score, and return metrics for a regression pipeline."""
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    mse  = mean_squared_error(y_te, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_te, y_pred)
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"  MSE  : {mse:,.0f}")
    print(f"  RMSE : {rmse:,.0f}  (avg prediction error in Rp)")
    print(f"  R²   : {r2:.4f}")
    return model, y_pred, {"MSE": mse, "RMSE": rmse, "R2": r2}


# Model 1: Linear Regression (baseline — interpretable, fast)
pipe_lr_reg = Pipeline([
    ("prep", preprocessor),
    ("model", LinearRegression())
])

# Model 2: Random Forest Regressor
# WHY Random Forest?
#   Captures non-linear relationships (e.g., scholarship ↑ if IPK high
#   AND income low simultaneously). Robust to outliers vs. linear models.
pipe_rf_reg = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestRegressor(n_estimators=200, max_depth=10, random_state=SEED, n_jobs=-1))
])

_, pred_lr_reg, metrics_lr_reg = evaluate_regressor(
    "Linear Regression", pipe_lr_reg,
    X_reg_train, y_reg_train_f, X_reg_test, y_reg_test_f
)
_, pred_rf_reg, metrics_rf_reg = evaluate_regressor(
    "Random Forest Regressor", pipe_rf_reg,
    X_reg_train, y_reg_train_f, X_reg_test, y_reg_test_f
)

best_reg_pipeline = pipe_rf_reg  # save winner for export

# %%
# ──────────────────────────────────────────────────────────────
# 3.3 Regression — Actual vs Predicted Plot
# ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, name, preds, metrics in zip(
    axes,
    ["Linear Regression", "Random Forest Regressor"],
    [pred_lr_reg, pred_rf_reg],
    [metrics_lr_reg, metrics_rf_reg]
):
    ax.scatter(y_reg_test_f, preds, alpha=0.4, color="#3498db", edgecolors="k", linewidth=0.3, s=20)
    lims = [min(y_reg_test_f.min(), preds.min()), max(y_reg_test_f.max(), preds.max())]
    ax.plot(lims, lims, "r--", lw=1.5, label="Perfect Prediction")
    ax.set_xlabel("Actual (Rp)")
    ax.set_ylabel("Predicted (Rp)")
    ax.set_title(f"{name}\nRMSE={metrics['RMSE']:,.0f}  R²={metrics['R2']:.3f}", fontweight="bold")
    ax.legend()

plt.suptitle("Regression: Actual vs Predicted Scholarship Amount", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/regression_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
plt.show()


# %% [markdown]
# ---
# ## 4. CLASSIFICATION TASK — Predicting `Status_Kelayakan`

# %%
# ──────────────────────────────────────────────────────────────
# 4.1 Handle Class Imbalance with SMOTE
# ──────────────────────────────────────────────────────────────
# Class ratio: Tidak Layak 1462 : Layak 538  ≈ 2.7:1
# WHY SMOTE (Synthetic Minority Over-sampling Technique)?
#   - Accuracy alone is misleading with imbalanced data.
#     A model predicting "Tidak Layak" always gets ~73% accuracy!
#   - SMOTE generates synthetic minority-class (Layak) samples by
#     interpolating between real samples in feature space.
#   - Better than random oversampling (avoids exact duplicates).
#   - Alternative considered: class_weight='balanced' → simpler but
#     less effective when imbalance is structural, not random.
# IMPORTANT: SMOTE is only applied to the TRAINING set.
#   Applying it to test would leak info and inflate metrics.

def evaluate_classifier(name, pipeline, X_tr, y_tr, X_te, y_te):
    """Fit, evaluate, and display full classification report."""
    pipeline.fit(X_tr, y_tr)
    y_pred = pipeline.predict(X_te)
    print(f"\n{'='*60}")
    print(f"  MODEL: {name}")
    print(f"{'='*60}")
    print(classification_report(y_te, y_pred, target_names=["Tidak Layak", "Layak"]))
    
    cm = confusion_matrix(y_te, y_pred, labels=["Tidak Layak", "Layak"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Tidak Layak", "Layak"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {name}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/cm_{name.replace(' ', '_').lower()}.png", dpi=150, bbox_inches="tight")
    plt.show()
    return pipeline, y_pred


# %%
# ──────────────────────────────────────────────────────────────
# 4.2 Build Classification Pipelines
# ──────────────────────────────────────────────────────────────
# WHY ImbPipeline from imblearn?
#   Regular sklearn Pipeline doesn't know about SMOTE.
#   ImbPipeline handles resamplers as first-class steps,
#   ensuring SMOTE only fires during .fit(), not .predict().

smote = SMOTE(random_state=SEED, k_neighbors=5)

# ── Model A: Logistic Regression (baseline — interpretable) ──
pipe_lr_clf = ImbPipeline([
    ("prep",  preprocessor),
    ("smote", smote),
    ("model", LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced"))
])

# ── Model B: Random Forest (ensemble — handles non-linearity) ──
# WHY Random Forest for classification?
#   - Ensemble of decision trees reduces variance (overfitting).
#   - Built-in feature importance.
#   - Robust to irrelevant features (many trees vote).
pipe_rf_clf = ImbPipeline([
    ("prep",  preprocessor),
    ("smote", smote),
    ("model", RandomForestClassifier(
        n_estimators=200, max_depth=12,
        min_samples_leaf=5, random_state=SEED, n_jobs=-1
    ))
])

# ── Model C: Gradient Boosting (ensemble — boosting strategy) ──
# WHY Gradient Boosting?
#   Sequential learners: each tree corrects the errors of the prior.
#   Often best in tabular data competitions.
pipe_gb_clf = ImbPipeline([
    ("prep",  preprocessor),
    ("smote", smote),
    ("model", GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05,
        max_depth=5, subsample=0.8, random_state=SEED
    ))
])

# %%
# ──────────────────────────────────────────────────────────────
# 4.3 Train & Evaluate All Classifiers
# ──────────────────────────────────────────────────────────────
clf_lr,  pred_lr_clf  = evaluate_classifier("Logistic Regression",    pipe_lr_clf, X_train, y_clf_train, X_test, y_clf_test)
clf_rf,  pred_rf_clf  = evaluate_classifier("Random Forest",          pipe_rf_clf, X_train, y_clf_train, X_test, y_clf_test)
clf_gb,  pred_gb_clf  = evaluate_classifier("Gradient Boosting",      pipe_gb_clf, X_train, y_clf_train, X_test, y_clf_test)

# Select best classifier by macro F1-score (balances precision & recall)
from sklearn.metrics import f1_score

scores = {
    "Logistic Regression": f1_score(y_clf_test, pred_lr_clf, average="macro"),
    "Random Forest"      : f1_score(y_clf_test, pred_rf_clf, average="macro"),
    "Gradient Boosting"  : f1_score(y_clf_test, pred_gb_clf, average="macro"),
}
best_clf_name = max(scores, key=scores.get)
best_clf_pipeline = {"Logistic Regression": clf_lr, "Random Forest": clf_rf, "Gradient Boosting": clf_gb}[best_clf_name]

print(f"\n🏆 Best Classifier: {best_clf_name} (Macro F1 = {scores[best_clf_name]:.4f})")

# %%
# ──────────────────────────────────────────────────────────────
# 4.4 Feature Importance (from Random Forest)
# ──────────────────────────────────────────────────────────────
# Extract feature names after OHE
rf_fitted_prep = clf_rf.named_steps["prep"]
ohe_features   = rf_fitted_prep.named_transformers_["cat"]["encoder"].get_feature_names_out(CATEGORICAL_FEATURES)
all_feature_names = NUMERICAL_FEATURES + list(ohe_features)

importances = clf_rf.named_steps["model"].feature_importances_
fi_df = pd.DataFrame({"Feature": all_feature_names, "Importance": importances})
fi_df = fi_df.sort_values("Importance", ascending=False).head(20)

plt.figure(figsize=(10, 7))
sns.barplot(data=fi_df, x="Importance", y="Feature", palette="viridis")
plt.title("Top 20 Feature Importances — Random Forest Classifier", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/feature_importance_rf.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# ──────────────────────────────────────────────────────────────
# 4.5 Cross-Validation — Best Model
# ──────────────────────────────────────────────────────────────
# WHY cross-validation? Gives a more reliable estimate of
# generalisation performance than a single train-test split.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_scores = cross_val_score(
    best_clf_pipeline, X, y_clf,
    cv=cv, scoring="f1_macro", n_jobs=-1
)
print(f"\n5-Fold CV Macro F1 — {best_clf_name}:")
print(f"  Scores : {cv_scores.round(4)}")
print(f"  Mean   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")


# %% [markdown]
# ---
# ## 5. UNSUPERVISED — Student Segmentation (K-Means)

# %%
# ──────────────────────────────────────────────────────────────
# 5.1 Elbow Method to Choose k
# ──────────────────────────────────────────────────────────────
# WHY K-Means?
#   - Interpretable clusters (mean-based centroids easy to explain).
#   - DBSCAN was considered but requires tuning ε which is
#     sensitive to scaling; K-Means is more stable for dashboards.
#   - Our features are continuous → K-Means is appropriate.

CLUSTER_FEATURES = [
    "IPK", "Pendapatan_Orang_Tua",
    "Skor_Keaktifan_Kampus", "Jumlah_Tanggungan",
    "Skor_Motivasi_Tertulis"
]

X_cluster = df[CLUSTER_FEATURES].copy()
scaler_cluster = StandardScaler()
X_cluster_scaled = scaler_cluster.fit_transform(X_cluster)

inertias = []
K_RANGE = range(2, 10)
for k in K_RANGE:
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    km.fit(X_cluster_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(K_RANGE, inertias, marker="o", color="#e74c3c", linewidth=2)
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia (Within-cluster SSE)")
plt.title("Elbow Method — Optimal k for K-Means", fontweight="bold")
plt.xticks(K_RANGE)
plt.grid(alpha=0.4)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/kmeans_elbow.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# ──────────────────────────────────────────────────────────────
# 5.2 Fit K-Means with Chosen k
# ──────────────────────────────────────────────────────────────
OPTIMAL_K = 4   # adjust based on elbow plot above
kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=SEED, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_cluster_scaled)

# ──────────────────────────────────────────────────────────────
# 5.3 Cluster Profile Summary
# ──────────────────────────────────────────────────────────────
cluster_profile = df.groupby("Cluster")[CLUSTER_FEATURES].mean().round(2)
cluster_profile["Jumlah_Mahasiswa"] = df.groupby("Cluster").size()
cluster_profile["% Layak"] = (
    df.groupby("Cluster")["Status_Kelayakan"]
    .apply(lambda x: (x == "Layak").mean() * 100).round(1)
)
print("\n📊 Cluster Profile Summary:")
print(cluster_profile.to_string())

# %%
# ──────────────────────────────────────────────────────────────
# 5.4 Creative Cluster Naming
# ──────────────────────────────────────────────────────────────
# Cluster names are derived from the profile means above.
# These names will appear in the dashboard visualization.

CLUSTER_LABELS = {
    # Will be assigned after reviewing the actual profile output.
    # Example naming logic:
    #   High IPK + Low Income         → "Prestasi Tinggi, Ekonomi Rentan"
    #   Low IPK + High Income         → "Mampu Secara Finansial, Akademik Rendah"
    #   High IPK + High Income        → "Berprestasi & Mandiri"
    #   Low IPK + Low Income + Active → "Potensi Tersembunyi"
    0: "Cluster 0: Evaluasi profil (lihat tabel atas)",
    1: "Cluster 1: Evaluasi profil (lihat tabel atas)",
    2: "Cluster 2: Evaluasi profil (lihat tabel atas)",
    3: "Cluster 3: Evaluasi profil (lihat tabel atas)",
}

# After reviewing the table, update CLUSTER_LABELS with creative names.
# Example:
# CLUSTER_LABELS = {
#     0: "🔥 Cluster A: Berprestasi & Mandiri",
#     1: "💡 Cluster B: Potensi Tersembunyi",
#     2: "❤️  Cluster C: Keluarga Rentan, Prestasi Tinggi",
#     3: "📘 Cluster D: Mampu Finansial, Akademik Rendah",
# }

df["Cluster_Label"] = df["Cluster"].map(CLUSTER_LABELS)
print("\n✅ Cluster labels assigned. Update CLUSTER_LABELS dict after reviewing profile above.")

# %%
# ──────────────────────────────────────────────────────────────
# 5.5 Cluster Visualization (Scatter)
# ──────────────────────────────────────────────────────────────
from sklearn.decomposition import PCA

pca = PCA(n_components=2, random_state=SEED)
X_pca = pca.fit_transform(X_cluster_scaled)

plt.figure(figsize=(9, 6))
palette = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]
for c in range(OPTIMAL_K):
    mask = df["Cluster"] == c
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1],
                label=CLUSTER_LABELS[c], alpha=0.6,
                s=30, color=palette[c])
plt.xlabel(f"PCA Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
plt.ylabel(f"PCA Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
plt.title("Student Segmentation — K-Means Clusters (PCA 2D)", fontweight="bold")
plt.legend(title="Segment", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/kmeans_clusters_pca.png", dpi=150, bbox_inches="tight")
plt.show()


# %% [markdown]
# ---
# ## 6. BONUS — NLP Mockup (Motivation Letter Analysis)

# %%
# ──────────────────────────────────────────────────────────────
# 6. NLP Standalone Function (Demonstrative)
# ──────────────────────────────────────────────────────────────
# This function shows what the AI Eng team would call when the
# frontend sends a raw motivation letter (text) from the applicant.
# In the real pipeline this replaces / augments Skor_Motivasi_Tertulis.

from sklearn.feature_extraction.text import TfidfVectorizer

def analyze_motivation_letter(texts: list[str]) -> pd.DataFrame:
    """
    Analyzes raw motivation letter texts from the API.
    
    Parameters
    ----------
    texts : list of str
        Raw motivation letter strings received from the frontend.
    
    Returns
    -------
    pd.DataFrame with TF-IDF top terms and a rule-based sentiment score.
    
    Production extension:
        Replace rule-based sentiment with a fine-tuned IndoBERT model
        (e.g., indobenchmark/indobert-base-p1) via HuggingFace Transformers.
    """
    # ── TF-IDF ──
    # WHY TF-IDF?
    #   Rewards words that appear frequently in a document but are
    #   rare across all documents — captures unique motivational keywords.
    tfidf = TfidfVectorizer(max_features=50, ngram_range=(1, 2), stop_words=None)
    tfidf_matrix = tfidf.fit_transform(texts)
    feature_names = tfidf.get_feature_names_out()

    # ── Rule-Based Sentiment (Indonesian) ──
    # WHY rule-based first?
    #   Quick, no GPU required, interpretable for presentation.
    #   Production: swap with IndoBERT / SentimentAnalysis ID.
    positive_keywords = [
        "berprestasi", "bersemangat", "berkontribusi", "disiplin",
        "bertanggung jawab", "membanggakan", "berdedikasi", "unggul",
        "inovatif", "kepemimpinan", "sukarela", "aktif", "meraih"
    ]
    negative_keywords = [
        "gagal", "kendala", "kesulitan", "terbatas", "kurang",
        "tidak mampu", "hambatan"
    ]

    results = []
    for i, text in enumerate(texts):
        text_lower = text.lower()
        pos_score = sum(1 for kw in positive_keywords if kw in text_lower)
        neg_score = sum(1 for kw in negative_keywords if kw in text_lower)
        sentiment = "POSITIF" if pos_score > neg_score else ("NEGATIF" if neg_score > pos_score else "NETRAL")

        top_terms_idx = tfidf_matrix[i].toarray().argsort()[0][-5:][::-1]
        top_terms     = [feature_names[j] for j in top_terms_idx]

        results.append({
            "document_index": i,
            "sentiment"      : sentiment,
            "pos_keywords"   : pos_score,
            "neg_keywords"   : neg_score,
            "top_tfidf_terms": ", ".join(top_terms),
            "suggested_score": min(100, pos_score * 10 + 50),  # 0–100 scale
        })

    return pd.DataFrame(results)


# --- Demo ---
sample_letters = [
    "Saya adalah mahasiswa berprestasi yang berdedikasi dan aktif berkontribusi dalam kegiatan kepemimpinan kampus.",
    "Saya mengalami banyak kendala finansial. Ayah saya tidak mampu membiayai pendidikan karena keterbatasan ekonomi.",
    "Dengan semangat dan disiplin yang tinggi, saya siap meraih prestasi terbaik demi membanggakan keluarga.",
]
nlp_result = analyze_motivation_letter(sample_letters)
print("📝 NLP Motivation Letter Analysis:")
print(nlp_result.to_string(index=False))


# %% [markdown]
# ---
# ## 7. EXPORT MODELS (Handover to AI Engineering)

# %%
# ──────────────────────────────────────────────────────────────
# 7.1 Export Best Classification Pipeline
# ──────────────────────────────────────────────────────────────
# We export the FULL Pipeline (preprocessor + SMOTE + model).
# The AI Eng team only needs to call:
#   clf_pipeline.predict(X_raw_dataframe)
# — no separate scaling or encoding step needed.

clf_export_path = f"{OUTPUT_DIR}/model_classification.pkl"
joblib.dump(best_clf_pipeline, clf_export_path)
print(f"✅ Classification pipeline saved → {clf_export_path}")

# ──────────────────────────────────────────────────────────────
# 7.2 Export Regression Pipeline
# ──────────────────────────────────────────────────────────────
reg_export_path = f"{OUTPUT_DIR}/model_regression.pkl"
joblib.dump(best_reg_pipeline, reg_export_path)
print(f"✅ Regression pipeline saved    → {reg_export_path}")

# ──────────────────────────────────────────────────────────────
# 7.3 Export Clustering Artifacts
# ──────────────────────────────────────────────────────────────
joblib.dump(kmeans,         f"{OUTPUT_DIR}/model_kmeans.pkl")
joblib.dump(scaler_cluster, f"{OUTPUT_DIR}/scaler_cluster.pkl")
joblib.dump(CLUSTER_FEATURES, f"{OUTPUT_DIR}/cluster_feature_names.pkl")
print(f"✅ K-Means + cluster scaler saved → {OUTPUT_DIR}/")

# ──────────────────────────────────────────────────────────────
# 7.4 Export Feature Config (for inference reproducibility)
# ──────────────────────────────────────────────────────────────
feature_config = {
    "numerical_features"  : NUMERICAL_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "all_features"        : ALL_FEATURES,
    "cluster_features"    : CLUSTER_FEATURES,
    "target_clf"          : TARGET_CLF,
    "target_reg"          : TARGET_REG,
    "dropped_features"    : ["Jenis_Kelamin"],  # fairness drop
}
joblib.dump(feature_config, f"{OUTPUT_DIR}/feature_config.pkl")
print(f"✅ Feature config saved          → {OUTPUT_DIR}/feature_config.pkl")
print(f"\n📦 All artifacts exported to: ./{OUTPUT_DIR}/")


# %% [markdown]
# ---
# ## 8. INFERENCE DEMO — Simulating AI Eng Integration

# %%
# ──────────────────────────────────────────────────────────────
# 8. End-to-End Inference Example
# ──────────────────────────────────────────────────────────────
# This is exactly what the FastAPI endpoint will call.

def predict_student(raw_input: dict) -> dict:
    """
    Full prediction pipeline for a single student.
    
    Parameters
    ----------
    raw_input : dict — raw student data from frontend form (no preprocessing).
    
    Returns
    -------
    dict with eligibility, amount (if eligible), and cluster segment.
    """
    # Load models
    clf_pipe     = joblib.load(f"{OUTPUT_DIR}/model_classification.pkl")
    reg_pipe     = joblib.load(f"{OUTPUT_DIR}/model_regression.pkl")
    km_model     = joblib.load(f"{OUTPUT_DIR}/model_kmeans.pkl")
    km_scaler    = joblib.load(f"{OUTPUT_DIR}/scaler_cluster.pkl")
    cluster_feats= joblib.load(f"{OUTPUT_DIR}/cluster_feature_names.pkl")
    feat_config  = joblib.load(f"{OUTPUT_DIR}/feature_config.pkl")

    X_input = pd.DataFrame([raw_input])[feat_config["all_features"]]

    # Stage 1: Classification
    eligibility = clf_pipe.predict(X_input)[0]
    proba       = clf_pipe.predict_proba(X_input)[0]
    layak_prob  = proba[list(clf_pipe.classes_).index("Layak")]

    # Stage 2: Regression (only if eligible)
    amount = 0
    if eligibility == "Layak":
        amount = int(reg_pipe.predict(X_input)[0])

    # Stage 3: Cluster
    X_cluster_input = km_scaler.transform(pd.DataFrame([raw_input])[cluster_feats])
    cluster_id = int(km_model.predict(X_cluster_input)[0])

    return {
        "status_kelayakan"         : eligibility,
        "probabilitas_layak"       : round(float(layak_prob), 4),
        "jumlah_beasiswa_prediksi" : amount,
        "cluster_id"               : cluster_id,
    }


# --- Demo Call ---
sample_student = {
    "IPK": 3.7, "Semester": 4, "Pendapatan_Orang_Tua": 2_500_000,
    "Jumlah_Tanggungan": 4, "Jumlah_Kegiatan_Relawan": 5,
    "Skor_Motivasi_Tertulis": 85, "Skor_Keaktifan_Kampus": 70,
    "Rekam_Ketidakhadiran": 3, "Skor_Literasi_Finansial": 60,
    "Jurusan": "Teknik Informatika", "Pernah_Mengulang": "Tidak",
    "Pekerjaan_Orang_Tua": "Petani", "Status_Tempat_Tinggal": "Kontrak",
    "Asal_Daerah": "3T", "Aktif_Organisasi": "Ya",
    "Pengalaman_Magang": "Tidak", "Surat_Rekomendasi": "Ada",
    "Pernah_Mendapat_Beasiswa": "Tidak", "Pernah_Melawan_Hukum": "Tidak",
}

prediction = predict_student(sample_student)
print("\n🎯 Inference Result:")
for k, v in prediction.items():
    print(f"   {k:35s}: {v}")
