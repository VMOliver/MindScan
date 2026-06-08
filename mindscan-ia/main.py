"""
MindScan IA — FastAPI Backend
Equipe 03 · UNIT/PE · Prof. Jonathan Bandeira

Serve o modelo .pkl treinado via REST API.
Integra com o Streamlit frontend (app.py) e o HTML frontend (index-etapa2.html).

Rodar: uvicorn main:app --reload --port 8000
Docs:  http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
import logging

# ── Configuração ──────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mindscan")

app = FastAPI(
    title="MindScan IA — API",
    description="API de predição de risco de depressão em estudantes · Equipe 03 · UNIT/PE",
    version="2.0.0",
    contact={"name": "Equipe 03 · UNIT/PE"},
)

# CORS — libera acesso do HTML frontend e do Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Estado global do modelo ───────────────────────────────────────
MODEL_PATH = Path("modelo_depressao_equipe03.pkl")
model_package: Optional[dict] = None


# ── Eventos de ciclo de vida ──────────────────────────────────────
@app.on_event("startup")
def load_model():
    global model_package
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            model_package = pickle.load(f)
        logger.info(f"Modelo carregado: {model_package['model_name']}")
        logger.info(f"Métricas: {model_package.get('metrics', {})}")
    else:
        logger.warning(
            "Arquivo modelo_depressao_equipe03.pkl não encontrado. "
            "Execute o notebook Etapa 2 no Colab para gerar o modelo."
        )


# ── Schemas de entrada/saída ──────────────────────────────────────
class StudentProfile(BaseModel):
    gender: str               = Field(..., example="Male",               description="Gênero: Male | Female")
    age: float                = Field(..., ge=17, le=60, example=22,     description="Idade (17–60)")
    academic_pressure: float  = Field(..., ge=0,  le=5,  example=4.0,   description="Pressão acadêmica (0–5)")
    cgpa: float               = Field(..., ge=0,  le=10, example=6.5,   description="CGPA / CRA (0–10)")
    study_satisfaction: float = Field(..., ge=0,  le=5,  example=2.0,   description="Satisfação com estudos (0–5)")
    sleep_duration: str       = Field(..., example="5-6 hours",          description="Duração do sono")
    dietary: str              = Field(..., example="Unhealthy",           description="Hábitos alimentares: Healthy | Moderate | Unhealthy")
    work_hours: float         = Field(..., ge=0,  le=24, example=9.0,   description="Horas de estudo/trabalho por dia")
    financial_stress: float   = Field(..., ge=1,  le=5,  example=4.0,   description="Estresse financeiro (1–5)")
    family_history: str       = Field(..., example="Yes",                description="Histórico familiar: Yes | No")
    suicidal: str             = Field(..., example="Yes",                description="Pensamentos suicidas: Yes | No")


class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    risk_level: str
    risk_label_pt: str
    model_name: str
    model_metrics: dict
    top_risk_factors: list[str]


# ── Pré-processamento (replica exatamente o notebook) ─────────────
def preprocess(profile: StudentProfile, pkg: dict) -> pd.DataFrame:
    """
    Aplica o mesmo pipeline de pré-processamento do notebook:
    1. Mapeamento ordinal do sono
    2. Label Encoding de variáveis binárias (usando encoding_maps do .pkl)
    3. One-Hot Encoding de Dietary Habits
    4. Ordenação das features conforme feature_names do .pkl
    """
    sleep_map = pkg.get("sleep_map", {
        "Less than 5 hours": 1,
        "5-6 hours":         2,
        "7-8 hours":         3,
        "More than 8 hours": 4,
        "Others":            2,
    })

    # encoding_maps salvo no .pkl pelo notebook
    enc = pkg.get("encoding_maps", {
        "Gender":                                {"Female": 0, "Male": 1},
        "Have you ever had suicidal thoughts ?": {"No": 0, "Yes": 1},
        "Family History of Mental Illness":      {"No": 0, "Yes": 1},
    })

    row = {
        "Gender":              enc["Gender"].get(profile.gender, 0),
        "Age":                 profile.age,
        "Academic Pressure":   profile.academic_pressure,
        "CGPA":                profile.cgpa,
        "Study Satisfaction":  profile.study_satisfaction,
        "Sleep Duration":      sleep_map.get(profile.sleep_duration, 2),
        "Work/Study Hours":    profile.work_hours,
        "Financial Stress":    profile.financial_stress,
        "Have you ever had suicidal thoughts ?":
            enc["Have you ever had suicidal thoughts ?"].get(profile.suicidal, 0),
        "Family History of Mental Illness":
            enc["Family History of Mental Illness"].get(profile.family_history, 0),
        # One-Hot Dietary Habits (base = Healthy → todos zeros)
        "Dietary Habits_Moderate":  1 if profile.dietary == "Moderate"  else 0,
        "Dietary Habits_Others":    1 if profile.dietary == "Others"    else 0,
        "Dietary Habits_Unhealthy": 1 if profile.dietary == "Unhealthy" else 0,
    }

    df = pd.DataFrame([row])

    # Garante mesma ordem de colunas que no treino
    feature_names = pkg.get("feature_names", list(row.keys()))
    df = df.reindex(columns=feature_names, fill_value=0)

    return df


def get_top_risk_factors(profile: StudentProfile, prob: float) -> list[str]:
    """Retorna os principais fatores de risco identificados no perfil."""
    factors = []
    if profile.suicidal == "Yes":
        factors.append("Histórico de pensamentos suicidas")
    if profile.academic_pressure >= 4:
        factors.append(f"Pressão acadêmica elevada ({profile.academic_pressure}/5)")
    if profile.financial_stress >= 4:
        factors.append(f"Alto estresse financeiro ({profile.financial_stress}/5)")
    if profile.sleep_duration == "Less than 5 hours":
        factors.append("Sono insuficiente (< 5 horas)")
    if profile.family_history == "Yes":
        factors.append("Histórico familiar de doença mental")
    if profile.dietary == "Unhealthy":
        factors.append("Hábitos alimentares não saudáveis")
    if profile.study_satisfaction <= 1:
        factors.append(f"Baixa satisfação com estudos ({profile.study_satisfaction}/5)")
    if profile.work_hours >= 10:
        factors.append(f"Carga horária excessiva ({profile.work_hours}h/dia)")
    return factors[:5]


# ── Endpoints ─────────────────────────────────────────────────────
@app.get("/", tags=["Info"])
def root():
    return {
        "app": "MindScan IA API",
        "version": "2.0.0",
        "status": "online",
        "model_loaded": model_package is not None,
        "docs": "/docs",
        "predict_endpoint": "/predict",
    }


@app.get("/health", tags=["Info"])
def health():
    return {
        "status": "online",
        "model_loaded": model_package is not None,
        "model_name": model_package["model_name"] if model_package else None,  # Random Forest
        "metrics": model_package.get("metrics") if model_package else None,
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Predição"])
def predict(profile: StudentProfile):
    """
    Recebe o perfil de um estudante e retorna a predição do modelo treinado.

    - **prediction**: 0 = sem risco, 1 = propenso à depressão
    - **probability**: probabilidade de risco em % (0–100)
    - **risk_level**: HIGH_RISK | LOW_RISK
    """
    if model_package is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Modelo não carregado. Execute o notebook EQUIPE_03_Etapa2_Modelo.ipynb "
                "no Google Colab para gerar o arquivo modelo_depressao_equipe03.pkl "
                "e coloque-o na mesma pasta que este script."
            ),
        )

    try:
        X = preprocess(profile, model_package)

        if model_package.get("needs_scaling") and model_package.get("scaler"):
            X_scaled = model_package["scaler"].transform(X)
        else:
            X_scaled = X

        prob  = float(model_package["model"].predict_proba(X_scaled)[0][1])
        pred  = int(model_package["model"].predict(X_scaled)[0])

    except Exception as e:
        logger.error(f"Erro na predição: {e}")
        raise HTTPException(status_code=500, detail=f"Erro ao processar predição: {str(e)}")

    risk_level    = "HIGH_RISK"   if pred == 1 else "LOW_RISK"
    risk_label_pt = "RISCO ELEVADO" if pred == 1 else "SEM RISCO SIGNIFICATIVO"

    return PredictionResponse(
        prediction        = pred,
        probability       = round(prob * 100, 1),
        risk_level        = risk_level,
        risk_label_pt     = risk_label_pt,
        model_name        = model_package["model_name"],
        model_metrics     = model_package.get("metrics", {}),
        top_risk_factors  = get_top_risk_factors(profile, prob),
    )
