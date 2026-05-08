# ============================================================
# GIT REPOSITORY GUIDE — ML Team (Separated from AI Eng Repo)
# ============================================================

# ──────────────────────────────────────────────────────────────
# RECOMMENDED REPOSITORY STRUCTURE
# ──────────────────────────────────────────────────────────────
#
# ml-beasiswa-repo/                   ← This repo (ML Team)
# │
# ├── data/
# │   ├── raw/
# │   │   └── dataset_kelayakan_beasiswa.csv
# │   └── processed/                  ← (gitignored — large files)
# │
# ├── notebooks/
# │   └── notebook_beasiswa_ml.ipynb  ← Jupyter version
# │
# ├── src/
# │   ├── __init__.py
# │   ├── preprocess.py               ← ColumnTransformer logic
# │   ├── train_classification.py
# │   ├── train_regression.py
# │   └── train_clustering.py
# │
# ├── exported_models/                ← gitignored (use DVC or GDrive)
# │   ├── model_classification.pkl
# │   ├── model_regression.pkl
# │   ├── model_kmeans.pkl
# │   ├── scaler_cluster.pkl
# │   ├── cluster_feature_names.pkl
# │   └── feature_config.pkl
# │
# ├── tests/
# │   └── test_inference.py
# │
# ├── requirements.txt
# ├── .gitignore
# └── README.md
#
# ai-eng-repo/                        ← Separate repo (AI Eng Team)
# ├── app/
# │   ├── main.py                     ← FastAPI app
# │   └── ml_utils.py                 ← loads .pkl files from ML team
# ├── models/                         ← .pkl files copied/downloaded here
# └── ...

# ──────────────────────────────────────────────────────────────
# STEP-BY-STEP GIT COMMANDS
# ──────────────────────────────────────────────────────────────

# 1. Initialize ML repo
git init ml-beasiswa-repo
cd ml-beasiswa-repo

# 2. Create folder structure
mkdir -p data/raw data/processed notebooks src tests exported_models

# 3. Copy dataset
cp /path/to/dataset_kelayakan_beasiswa.csv data/raw/

# 4. Copy notebook
cp /path/to/notebook_beasiswa_ml.py notebooks/

# 5. Create .gitignore
cat > .gitignore << 'EOF'
# Python
__pycache__/
*.pyc
.env
venv/
.venv/

# Data & Models (large files — use DVC or share via Google Drive)
data/processed/
exported_models/
*.pkl
*.joblib

# Jupyter checkpoints
.ipynb_checkpoints/

# OS
.DS_Store
EOF

# 6. Create requirements.txt
cat > requirements.txt << 'EOF'
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
imbalanced-learn>=0.11
matplotlib>=3.7
seaborn>=0.12
joblib>=1.3
jupytext>=1.15
EOF

# 7. Initial commit
git add .
git commit -m "feat: initial ML pipeline — classification, regression, clustering"

# 8. Connect to GitHub (create repo on GitHub first)
git remote add origin https://github.com/<your-username>/ml-beasiswa-repo.git
git branch -M main
git push -u origin main

# 9. Feature branch workflow (recommended)
git checkout -b feature/smote-tuning
# ... make changes ...
git add .
git commit -m "feat(clf): tune SMOTE k_neighbors and RF hyperparameters"
git push origin feature/smote-tuning
# Then open a Pull Request on GitHub

# ──────────────────────────────────────────────────────────────
# HANDOVER TO AI ENG — Share .pkl files
# ──────────────────────────────────────────────────────────────
# Option A: GitHub Release (attach exported_models/ as a zip)
#   git tag v1.0.0
#   git push origin v1.0.0
#   → Upload exported_models.zip in GitHub Releases

# Option B: Google Drive / shared folder
#   Upload exported_models/ to shared Drive
#   AI Eng downloads and places in ai-eng-repo/models/

# Option C: DVC (Data Version Control) — production best practice
#   pip install dvc
#   dvc init
#   dvc add exported_models/
#   git add exported_models.dvc .gitignore
#   git commit -m "dvc: track model artifacts"
#   dvc remote add -d myremote gdrive://<folder-id>
#   dvc push
