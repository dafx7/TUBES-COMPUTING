"""
FastAPI Integration Example — For AI Engineering Team
=====================================================
Drop this in ai-eng-repo/app/ml_utils.py

Usage:
    uvicorn main:app --reload
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import joblib, pandas as pd, os

# ── Load models once at startup (not per request) ──────────────
MODEL_DIR = os.getenv("MODEL_DIR", "./models")

clf_pipeline  = joblib.load(f"{MODEL_DIR}/model_classification.pkl")
reg_pipeline  = joblib.load(f"{MODEL_DIR}/model_regression.pkl")
km_model      = joblib.load(f"{MODEL_DIR}/model_kmeans.pkl")
km_scaler     = joblib.load(f"{MODEL_DIR}/scaler_cluster.pkl")
cluster_feats = joblib.load(f"{MODEL_DIR}/cluster_feature_names.pkl")
feat_config   = joblib.load(f"{MODEL_DIR}/feature_config.pkl")

app = FastAPI(title="Scholarship Eligibility API", version="1.0.0")

# ── Request Schema (mirrors ML feature_config) ─────────────────
class StudentInput(BaseModel):
    IPK                     : float = Field(..., ge=0.0, le=4.0)
    Semester                : int   = Field(..., ge=1, le=14)
    Pendapatan_Orang_Tua    : int
    Jumlah_Tanggungan       : int
    Jumlah_Kegiatan_Relawan : int
    Skor_Motivasi_Tertulis  : int   = Field(..., ge=0, le=100)
    Skor_Keaktifan_Kampus   : int   = Field(..., ge=0, le=100)
    Rekam_Ketidakhadiran    : int
    Skor_Literasi_Finansial : int   = Field(..., ge=0, le=100)
    Jurusan                 : str
    Pernah_Mengulang        : str
    Pekerjaan_Orang_Tua     : str
    Status_Tempat_Tinggal   : str
    Asal_Daerah             : str
    Aktif_Organisasi        : str
    Pengalaman_Magang       : str
    Surat_Rekomendasi       : str
    Pernah_Mendapat_Beasiswa: str
    Pernah_Melawan_Hukum    : str
    # NOTE: Jenis_Kelamin intentionally excluded by ML team (fairness)

class PredictionResponse(BaseModel):
    status_kelayakan          : str
    probabilitas_layak        : float
    jumlah_beasiswa_prediksi  : int
    cluster_id                : int
    cluster_label             : Optional[str] = None

# ── Endpoint ───────────────────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse)
def predict(student: StudentInput):
    try:
        data = student.model_dump()
        X = pd.DataFrame([data])[feat_config["all_features"]]

        # Stage 1: Eligibility
        eligibility = clf_pipeline.predict(X)[0]
        proba       = clf_pipeline.predict_proba(X)[0]
        layak_prob  = float(proba[list(clf_pipeline.classes_).index("Layak")])

        # Stage 2: Amount (only if eligible)
        amount = 0
        if eligibility == "Layak":
            amount = max(0, int(reg_pipeline.predict(X)[0]))

        # Stage 3: Cluster
        X_cl = km_scaler.transform(pd.DataFrame([data])[cluster_feats])
        cluster_id = int(km_model.predict(X_cl)[0])

        return PredictionResponse(
            status_kelayakan         = eligibility,
            probabilitas_layak       = round(layak_prob, 4),
            jumlah_beasiswa_prediksi = amount,
            cluster_id               = cluster_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": True}
