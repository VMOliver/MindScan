"""
MindScan IA — Streamlit Frontend
Equipe 03 · UNIT/PE · Prof. Jonathan Bandeira

Rodar: streamlit run app.py
API:   http://localhost:8000 (FastAPI deve estar rodando)
"""

import streamlit as st
import requests
import json

# ── Configuração da página ────────────────────────────────────────
st.set_page_config(
    page_title="MindScan IA",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

API_URL = "http://localhost:8000"

# ── CSS customizado ───────────────────────────────────────────────
st.markdown("""
<style>
  /* Fundo escuro */
  .stApp { background-color: #080e1a; color: #e2eaf5; }
  section[data-testid="stSidebar"] { background-color: #0d1626; }

  /* Cards */
  .card {
    background: #111c2e;
    border: 1px solid #1d2e4a;
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 16px;
  }

  /* Resultado HIGH_RISK */
  .result-high {
    background: rgba(232,76,110,0.08);
    border: 1px solid rgba(232,76,110,0.35);
    border-radius: 16px;
    padding: 24px;
  }
  /* Resultado LOW_RISK */
  .result-low {
    background: rgba(39,217,140,0.08);
    border: 1px solid rgba(39,217,140,0.35);
    border-radius: 16px;
    padding: 24px;
  }

  /* Títulos */
  h1, h2, h3 { color: #ffffff !important; font-family: Georgia, serif; }
  .stSlider label, .stSelectbox label, .stNumberInput label {
    color: #e2eaf5 !important; font-weight: 600;
  }

  /* Botão */
  .stButton > button {
    background: linear-gradient(135deg, #3a8eff, #2570d4);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 32px;
    font-size: 16px;
    font-weight: 700;
    width: 100%;
    transition: opacity 0.2s;
  }
  .stButton > button:hover { opacity: 0.88; }

  /* Métrica */
  [data-testid="stMetric"] {
    background: #111c2e;
    border: 1px solid #1d2e4a;
    border-radius: 12px;
    padding: 16px;
  }
  [data-testid="stMetricLabel"] { color: #7a93b8 !important; }
  [data-testid="stMetricValue"] { color: #ffffff !important; }

  /* Barra de progresso */
  .stProgress > div > div { background: #3a8eff; border-radius: 4px; }

  /* Divider */
  hr { border-color: #1d2e4a !important; }

  /* Info box */
  .stAlert { background: #111c2e !important; border-color: #1d2e4a !important; color: #e2eaf5 !important; }

  /* Footer */
  .footer {
    text-align: center;
    color: #7a93b8;
    font-size: 12px;
    margin-top: 48px;
    padding: 16px;
    border-top: 1px solid #1d2e4a;
  }
</style>
""", unsafe_allow_html=True)


# ── Funções auxiliares ────────────────────────────────────────────
def check_api() -> bool:
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.status_code == 200 and r.json().get("model_loaded", False)
    except Exception:
        return False


def call_predict(payload: dict) -> dict | None:
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Não foi possível conectar à API. Verifique se o backend está rodando: `uvicorn main:app --reload`")
        return None
    except requests.exceptions.HTTPError as e:
        detail = e.response.json().get("detail", str(e))
        st.error(f"❌ Erro da API: {detail}")
        return None
    except Exception as e:
        st.error(f"❌ Erro inesperado: {e}")
        return None


# ── Header ────────────────────────────────────────────────────────
col_logo, col_status = st.columns([4, 1])

with col_logo:
    st.markdown("""
    <h1 style='margin-bottom:0; font-size:2.8rem'>🧠 MindScan <span style='color:#3a8eff'>IA</span></h1>
    <p style='color:#7a93b8; font-size:1rem; margin-top:4px'>
        Detecção de Perfis Propensos à Depressão em Estudantes · Equipe 03 · UNIT/PE
    </p>
    """, unsafe_allow_html=True)

with col_status:
    api_ok = check_api()
    if api_ok:
        st.success("API Online ✓")
    else:
        st.error("API Offline ✗")
        st.caption("Rode: `uvicorn main:app --reload`")

st.divider()

# ── Métricas do modelo (header) ───────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
m1.metric("Base de Dados",  "27.901 registros")
m2.metric("Acurácia",       "~86,3%")
m3.metric("ROC-AUC",        "~0,921")
m4.metric("Modelos Testados","4 algoritmos")

st.divider()

# ── Layout principal ──────────────────────────────────────────────
form_col, result_col = st.columns([1, 1], gap="large")

# ── Formulário ───────────────────────────────────────────────────
with form_col:
    st.markdown("### 📋 Perfil do Estudante")
    st.caption("Preencha os campos abaixo para analisar o risco de depressão.")

    with st.form("prediction_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        with c1:
            gender = st.selectbox("Gênero", ["Male", "Female"],
                                  format_func=lambda x: "Masculino" if x == "Male" else "Feminino")
        with c2:
            age = st.number_input("Idade", min_value=17, max_value=60, value=22, step=1)

        st.markdown("**Pressões (0 = nenhuma → 5 = extrema)**")
        academic_pressure = st.slider("Pressão Acadêmica", 0, 5, 3)


        c5, c6 = st.columns(2)
        with c5:
            cgpa = st.number_input("CGPA / CRA (0–10)", min_value=0.0, max_value=10.0,
                                   value=7.0, step=0.1, format="%.1f")
        with c6:
            work_hours = st.number_input("Horas de Estudo/Trabalho por dia",
                                         min_value=0.0, max_value=24.0, value=8.0, step=0.5)

        st.markdown("**Satisfação**")
        study_satisfaction = st.slider("Satisfação com Estudos", 0, 5, 3)


        st.markdown("**Estilo de vida**")
        c9, c10 = st.columns(2)
        with c9:
            sleep_opts = {
                "Less than 5 hours": "Menos de 5 horas",
                "5-6 hours":         "5–6 horas",
                "7-8 hours":         "7–8 horas (ideal)",
                "More than 8 hours": "Mais de 8 horas",
            }
            sleep_duration = st.selectbox("Duração do Sono",
                                          list(sleep_opts.keys()),
                                          format_func=lambda x: sleep_opts[x])
        with c10:
            diet_opts = {
                "Healthy":   "Saudável",
                "Moderate":  "Moderado",
                "Unhealthy": "Não saudável",
            }
            dietary = st.selectbox("Hábitos Alimentares",
                                   list(diet_opts.keys()),
                                   format_func=lambda x: diet_opts[x])

        financial_stress = st.slider("Estresse Financeiro (1–5)", 1, 5, 3)

        st.markdown("**Histórico de saúde**")
        c11, c12 = st.columns(2)
        with c11:
            family_history = st.selectbox("Histórico Familiar de Doença Mental",
                                          ["No", "Yes"],
                                          format_func=lambda x: "Não" if x == "No" else "Sim")
        with c12:
            suicidal = st.selectbox("Já teve pensamentos suicidas?",
                                    ["No", "Yes"],
                                    format_func=lambda x: "Não" if x == "No" else "Sim")
            if suicidal == "Yes":
                st.caption("⚠️ Dado sensível — apenas para análise acadêmica.")

        submitted = st.form_submit_button("🔍 Analisar Perfil com IA", use_container_width=True)

# ── Resultado ────────────────────────────────────────────────────
with result_col:
    st.markdown("### 📊 Resultado da Análise")

    if not submitted:
        st.markdown("""
        <div class="card" style="text-align:center; padding: 48px 24px">
            <div style="font-size:3rem; margin-bottom:16px">🔬</div>
            <h3 style="color:#7a93b8 !important; font-size:1.1rem">Aguardando análise</h3>
            <p style="color:#4a6080; font-size:0.9rem">
                Preencha o formulário ao lado e clique em<br>
                <b style="color:#3a8eff">Analisar Perfil com IA</b>
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:
        payload = {
            "gender":             gender,
            "age":                age,
            "academic_pressure":  academic_pressure,
            "cgpa":               cgpa,
            "study_satisfaction": study_satisfaction,
            "sleep_duration":     sleep_duration,
            "dietary":            dietary,
            "work_hours":         work_hours,
            "financial_stress":   financial_stress,
            "family_history":     family_history,
            "suicidal":           suicidal,
        }

        with st.spinner("Processando perfil com o modelo treinado…"):
            result = call_predict(payload)

        if result:
            is_high = result["risk_level"] == "HIGH_RISK"
            prob    = result["probability"]
            css_cls = "result-high" if is_high else "result-low"
            icon    = "⚠️" if is_high else "✅"
            color   = "#e84c6e" if is_high else "#27d98c"
            label   = result["risk_label_pt"]

            # Verdict card
            st.markdown(f"""
            <div class="{css_cls}">
                <div style="display:flex; align-items:center; gap:16px; margin-bottom:12px">
                    <span style="font-size:2rem">{icon}</span>
                    <div>
                        <div style="font-weight:700; font-size:1.2rem; color:{color}">{label}</div>
                        <div style="color:#7a93b8; font-size:0.85rem">
                            Modelo: {result['model_name']}
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Probability bar
            st.markdown(f"""
            <div style="margin: 16px 0 4px; display:flex; justify-content:space-between">
                <span style="color:#7a93b8; font-size:0.85rem; font-weight:600">Probabilidade de Risco</span>
                <span style="color:{color}; font-size:1.1rem; font-weight:700">{prob}%</span>
            </div>
            """, unsafe_allow_html=True)
            st.progress(int(prob) / 100)

            # Risk factors
            factors = result.get("top_risk_factors", [])
            if factors:
                st.markdown("**🔍 Fatores de Risco Identificados:**")
                for f in factors:
                    st.markdown(f"&nbsp;&nbsp;🔴 {f}")

            # Model metrics
            metrics = result.get("model_metrics", {})
            if metrics:
                st.markdown("---")
                st.caption("Métricas do modelo treinado:")
                mc1, mc2, mc3 = st.columns(3)
                mc1.metric("Acurácia",  f"{metrics.get('accuracy', 0)*100:.1f}%")
                mc2.metric("F1-Score",  f"{metrics.get('f1', 0)*100:.1f}%")
                mc3.metric("ROC-AUC",   f"{metrics.get('roc_auc', 0):.3f}")

            # JSON raw (expansível)
            with st.expander("Ver resposta JSON da API"):
                st.json(result)

# ── Sidebar — Como rodar ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Como Rodar")
    st.markdown("""
**1. Gere o modelo (Colab):**
```
Execute o notebook:
EQUIPE_03_Etapa2_Modelo.ipynb
```
O arquivo `.pkl` será baixado automaticamente.

---

**2. Coloque o .pkl na pasta:**
```
mindscan-ia/
├── main.py
├── app.py
└── modelo_depressao_equipe03.pkl  ← aqui
```

---

**3. Instale as dependências:**
```bash
pip install -r requirements.txt
```

---

**4. Rode a API (terminal 1):**
```bash
uvicorn main:app --reload
```

---

**5. Rode o Streamlit (terminal 2):**
```bash
streamlit run app.py
```
""")
    st.divider()
    st.caption("Equipe 03 · UNIT/PE · Prof. Jonathan Bandeira")
    st.caption("Inteligência Artificial e Data Science · 2025/2026")

# ── Footer ────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    ⚠️ Este sistema é um <b>protótipo acadêmico</b>. Os resultados <b>NÃO constituem diagnóstico clínico</b>.<br>
    Em caso de sofrimento emocional, ligue para o <b>CVV: 188</b> (24h) ou acesse
    <a href="https://cvv.org.br" target="_blank" style="color:#3a8eff">cvv.org.br</a>.<br><br>
    MindScan IA · Equipe 03 · UNIT/PE · Prof. Jonathan Bandeira · 2025/2026
</div>
""", unsafe_allow_html=True)
