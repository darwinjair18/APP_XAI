"""
=============================================================================
TFM — Aplicación Web Interactiva de Explicabilidad (XAI)
       para detección de fraude en reclamaciones de seguros médicos
=============================================================================
Autor   : Darwin Guailla
Director: Amaya Carriba Pérez
UNIR    — Máster Universitario en Inteligencia Artificial

Prototipo de software (Capítulo 5 — Diseño y Desarrollo del Prototipo)
-----------------------------------------------------------------------
Aplicación desarrollada sobre Streamlit que integra:
  - Dos modelos de ML serializados (Random Forest y XGBoost).
  - Predicción individual de riesgo de fraude sobre reclamaciones.
  - Explicabilidad local (SHAP waterfall + LIME) y global (SHAP summary).

Requisitos de ejecución
-----------------------
    pip install streamlit pandas numpy scikit-learn xgboost shap lime \
                plotly matplotlib joblib
    streamlit run app.py

Estructura de archivos esperada (capa de datos)
-----------------------------------------------
    ./model_rf.joblib        Modelo Random Forest serializado
    ./model_xgb.joblib       Modelo XGBoost serializado
    ./feature_names.joblib   Lista de nombres de características
    ./X_test.csv             Conjunto de prueba (reclamaciones de ejemplo)
    ./y_test.csv             Etiquetas reales del conjunto de prueba

Implementa los requisitos funcionales RF-01 a RF-05 y los no funcionales
RNF-01 a RNF-04 especificados en el Capítulo 4.
=============================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
import warnings
warnings.filterwarnings('ignore')

# ─── Configuración de la página ───────────────────────────────────────────────
st.set_page_config(
    page_title="Detección de Fraude XAI — Seguros Médicos",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Estilos ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header { font-size: 1.9rem; font-weight: 700; color: #1f3864; margin-bottom: 0.2rem; }
    .sub-header  { font-size: 1.0rem; color: #555; margin-bottom: 1.5rem; }
    .pred-fraud  { background:#fdecea; border-left:6px solid #c0392b; padding:1rem 1.4rem; border-radius:6px; }
    .pred-legit  { background:#eafaf1; border-left:6px solid #1e7a4f; padding:1rem 1.4rem; border-radius:6px; }
    .metric-box  { background:#eaf2fb; padding:0.8rem; border-radius:6px; text-align:center; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
</style>
""", unsafe_allow_html=True)


# ─── Carga de artefactos (capa de datos) ──────────────────────────────────────
@st.cache_resource
def load_artifacts():
    """Carga los modelos serializados y los datos de prueba (RF-01)."""
    rf      = joblib.load("model_rf.joblib")
    xgb     = joblib.load("model_xgb.joblib")
    feats   = joblib.load("feature_names.joblib")
    X_test  = pd.read_csv("X_test.csv")
    y_test  = pd.read_csv("y_test.csv").squeeze()
    return rf, xgb, feats, X_test, y_test


@st.cache_resource
def build_shap_explainers(_rf, _xgb, X_test):
    """Construye los explicadores SHAP una sola vez (optimización RNF-02)."""
    expl_rf  = shap.TreeExplainer(_rf)
    expl_xgb = shap.TreeExplainer(_xgb)
    return expl_rf, expl_xgb


# Nombres legibles de las características para la interfaz
FEATURE_LABELS = {
    'InscClaimAmtReimbursed': 'Importe total reembolsado (USD)',
    'IPAnnualReimbursementAmt': 'Reembolso hospitalario anual (USD)',
    'IPAnnualDeductibleAmt': 'Deducible hospitalario anual (USD)',
    'OPAnnualReimbursementAmt': 'Reembolso ambulatorio anual (USD)',
    'OPAnnualDeductibleAmt': 'Deducible ambulatorio anual (USD)',
    'NumClaims': 'Número de reclamaciones',
    'NumUniqPhysicians': 'Médicos únicos',
    'NumUniqBeneficiaries': 'Beneficiarios únicos',
    'AvgClaimDuration': 'Duración media de reclamación (días)',
    'NumDiagnosisCodes': 'Número de códigos de diagnóstico',
    'NumProcedureCodes': 'Número de códigos de procedimiento',
}


def main():
    # ── Cabecera ──────────────────────────────────────────────────────────────
    st.markdown('<div class="main-header">🔍 Detección de Fraude en Seguros Médicos con IA Explicable</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Prototipo interactivo · Random Forest y XGBoost · Explicabilidad SHAP y LIME</div>',
                unsafe_allow_html=True)

    # ── Carga de artefactos ───────────────────────────────────────────────────
    try:
        rf, xgb, feats, X_test, y_test = load_artifacts()
        expl_rf, expl_xgb = build_shap_explainers(rf, xgb, X_test)
    except FileNotFoundError:
        st.error("No se encontraron los modelos serializados. "
                 "Ejecute primero el script de modelado (pipeline_ml_xai.py).")
        st.stop()

    # ── Barra lateral: selección de modelo y de reclamación ───────────────────
    st.sidebar.header("Configuración del análisis")

    model_choice = st.sidebar.radio(
        "Modelo de Aprendizaje Automático",
        ["Random Forest", "XGBoost"],
        help="Seleccione el modelo «caja negra» a explicar (RF-01)."
    )
    model     = rf if model_choice == "Random Forest" else xgb
    explainer = expl_rf if model_choice == "Random Forest" else expl_xgb

    st.sidebar.divider()

    input_mode = st.sidebar.radio(
        "Origen de la reclamación",
        ["Seleccionar del conjunto de prueba", "Introducir manualmente"],
        help="Modo de entrada de datos (RF-02)."
    )

    # ── Construcción del vector de entrada ────────────────────────────────────
    if input_mode == "Seleccionar del conjunto de prueba":
        idx = st.sidebar.number_input(
            "Índice de la reclamación",
            min_value=0, max_value=len(X_test) - 1, value=0, step=1
        )
        instance = X_test.iloc[[idx]].copy()
        true_label = int(y_test.iloc[idx])
    else:
        st.sidebar.caption("Introduzca los valores principales:")
        vals = {}
        for f in feats:
            default = float(X_test[f].median())
            if f in FEATURE_LABELS:
                vals[f] = st.sidebar.number_input(FEATURE_LABELS[f], value=default)
            else:
                vals[f] = default
        instance = pd.DataFrame([vals])[feats]
        true_label = None

    # ── Ejecución del análisis ────────────────────────────────────────────────
    if st.sidebar.button("Analizar reclamación", type="primary", use_container_width=True):
        run_analysis(model, model_choice, explainer, instance, feats, true_label, X_test)
    else:
        st.info("Configure el análisis en la barra lateral y pulse «Analizar reclamación».")
        render_global_section(model, model_choice, explainer, X_test, feats)


def run_analysis(model, model_choice, explainer, instance, feats, true_label, X_test):
    """Ejecuta predicción + explicabilidad local y global."""
    # ── Predicción (RF-02) ────────────────────────────────────────────────────
    pred  = int(model.predict(instance)[0])
    proba = float(model.predict_proba(instance)[0][1])

    st.subheader("Resultado de la predicción")
    col1, col2 = st.columns([2, 1])
    with col1:
        if pred == 1:
            st.markdown(f'<div class="pred-fraud"><b>⚠️ Reclamación potencialmente FRAUDULENTA</b><br>'
                        f'Probabilidad de fraude: <b>{proba:.1%}</b> · Modelo: {model_choice}</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="pred-legit"><b>✓ Reclamación clasificada como LEGÍTIMA</b><br>'
                        f'Probabilidad de fraude: <b>{proba:.1%}</b> · Modelo: {model_choice}</div>',
                        unsafe_allow_html=True)
    with col2:
        if true_label is not None:
            etiqueta = "Fraude" if true_label == 1 else "Legítima"
            acierto = "✓ Correcto" if true_label == pred else "✗ Discrepancia"
            st.metric("Etiqueta real", etiqueta, acierto)

    st.divider()

    # ── Explicabilidad local (RF-03) ──────────────────────────────────────────
    st.subheader("Explicabilidad local de la predicción")
    tab_shap, tab_lime = st.tabs(["SHAP (gráfico waterfall)", "LIME (factores influyentes)"])

    with tab_shap:
        st.caption("Descomposición aditiva de la predicción mediante valores SHAP (RF-03a).")
        render_shap_local(explainer, instance, feats, model_choice)

    with tab_lime:
        st.caption("Subconjunto de características más influyentes según LIME (RF-03b).")
        render_lime_local(model, X_test, instance, feats)

    st.divider()
    render_global_section(model, model_choice, explainer, X_test, feats)


def render_shap_local(explainer, instance, feats, model_choice):
    """Genera el gráfico waterfall SHAP para la instancia (RF-03a)."""
    try:
        sv = explainer(instance)
        vals = np.array(sv.values)
        base = sv.base_values
        # Clasificación binaria: seleccionar la clase positiva (fraude)
        if vals.ndim == 3:           # (n, features, classes)
            sv_inst = sv[0, :, 1]
        elif vals.ndim == 2 and vals.shape[0] == 1:   # (1, features)
            sv_inst = sv[0]
        else:
            sv_inst = sv[0]
        fig = plt.figure(figsize=(9, 5))
        shap.plots.waterfall(sv_inst, max_display=12, show=False)
        st.pyplot(fig, use_container_width=True)
        plt.close()
    except Exception as e:
        st.warning(f"No se pudo generar la explicación SHAP: {e}")


def render_lime_local(model, X_test, instance, feats):
    """Genera la explicación LIME para la instancia (RF-03b)."""
    try:
        import lime.lime_tabular
        lime_expl = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_test.values,
            feature_names=feats,
            class_names=['No Fraude', 'Fraude'],
            mode='classification',
            random_state=42,
        )
        exp = lime_expl.explain_instance(
            data_row=instance.iloc[0].values,
            predict_fn=model.predict_proba,
            num_features=10,
        )
        fig = exp.as_pyplot_figure()
        fig.set_size_inches(9, 5)
        st.pyplot(fig, use_container_width=True)
        plt.close()
    except Exception as e:
        st.warning(f"No se pudo generar la explicación LIME: {e}")


def render_global_section(model, model_choice, explainer, X_test, feats):
    """Explicabilidad global del modelo mediante SHAP summary (RF-04)."""
    st.subheader("Explicabilidad global del modelo")
    st.caption(f"Importancia general de las características para el modelo {model_choice} (RF-04). "
               "Calculada sobre una muestra del conjunto de prueba.")
    try:
        sample = X_test.sample(min(200, len(X_test)), random_state=42)
        sv = explainer.shap_values(sample)
        if isinstance(sv, list):
            sv_plot = sv[1]
        elif np.array(sv).ndim == 3:
            sv_plot = np.array(sv)[:, :, 1]
        else:
            sv_plot = sv
        fig = plt.figure(figsize=(9, 6))
        shap.summary_plot(sv_plot, sample, feature_names=feats, show=False, max_display=12)
        st.pyplot(fig, use_container_width=True)
        plt.close()
    except Exception as e:
        st.warning(f"No se pudo generar el resumen SHAP global: {e}")


if __name__ == "__main__":
    main()
