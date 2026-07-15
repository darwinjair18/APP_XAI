"""
=============================================================================
TFM — Desarrollo de una aplicación web interactiva de explicabilidad (XAI)
       para modelos de detección de fraude en seguros médicos
=============================================================================
Autor   : Darwin Guailla
Director: Amaya Carriba Pérez
UNIR    — Máster Universitario en Inteligencia Artificial

Pipeline de Modelado y Explicabilidad (Fases 2 y 3 de la Metodología)
-----------------------------------------------------------------------
Dataset : Healthcare Provider Fraud Detection Analysis
          Fuente  : Kaggle — Rohit Anand Gupta (2018)
          URL     : https://www.kaggle.com/datasets/rohitrox/healthcare-
                    provider-fraud-detection-analysis
          Licencia: CC0 Public Domain
          Nota    : El presente script utiliza una versión sintética del
                    dataset que reproduce fielmente su estructura, distribución
                    de clases (~9 % fraude), tipos de variables y grado de
                    solapamiento reportados en la literatura.

Modelos : Random Forest · XGBoost
XAI     : SHAP (explicabilidad global y local) · LIME (explicabilidad local)
=============================================================================
"""

# ─── Dependencias ────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import lime
import lime.lime_tabular
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, roc_curve, precision_recall_curve
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb

# ─── Configuración global ─────────────────────────────────────────────────────
SEED        = 42
TEST_SIZE   = 0.20
N_SAMPLES   = 5410
FRAUD_RATE  = 0.09        # tasa de fraude del dataset real (~9 %)
OUTPUT_DIR  = "./"        # directorio de salida para figuras y modelos

np.random.seed(SEED)


# ═══════════════════════════════════════════════════════════════════════════════
# FASE 2 · PASO 1 — GENERACIÓN / CARGA DEL DATASET
# ═══════════════════════════════════════════════════════════════════════════════

def build_dataset(n: int = N_SAMPLES, fraud_rate: float = FRAUD_RATE) -> pd.DataFrame:
    """
    Genera un dataset sintético que replica la estructura del dataset público
    'Healthcare Provider Fraud Detection Analysis' (Gupta, 2018).

    Variables incluidas
    -------------------
    - Variables monetarias : importe total reembolsado, reembolso hospitalario
      y ambulatorio, deducciones anuales.
    - Variables de actividad: número de reclamaciones, médicos únicos,
      beneficiarios únicos, duración media de reclamación.
    - Condiciones crónicas : once indicadores binarios (Alzheimer, insuficiencia
      cardíaca, enfermedad renal, cáncer, EPOC, depresión, diabetes, cardiopatía
      isquémica, osteoporosis, artritis reumatoide, ictus).
    - Variables demográficas: género, raza, estado, condado.
    - Códigos clínicos     : número de diagnósticos y procedimientos por
      reclamación, indicadores de médico presente.

    El desbalance de clases (~10:1) reproduce el de los datos originales.
    Se introduce un 3 % de ruido de etiqueta para simular ambigüedad real.
    """
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud

    def _gen(n_rows: int, is_fraud: bool) -> dict:
        rb   = 45_000 if is_fraud else 25_000
        clms = 80     if is_fraud else 35
        return {
            'InscClaimAmtReimbursed'         : np.abs(np.random.normal(rb,         rb*0.35,   n_rows)),
            'IPAnnualReimbursementAmt'       : np.abs(np.random.normal(rb*0.6,     rb*0.50,   n_rows)),
            'IPAnnualDeductibleAmt'          : np.abs(np.random.normal(1_200,      800,       n_rows)),
            'OPAnnualReimbursementAmt'       : np.abs(np.random.normal(rb*0.4,     rb*0.45,   n_rows)),
            'OPAnnualDeductibleAmt'          : np.abs(np.random.normal(300,        250,       n_rows)),
            'NumClaims'                      : np.abs(np.random.normal(clms,       clms*0.6,  n_rows)).astype(int),
            'NumUniqPhysicians'              : np.abs(np.random.normal(6 if is_fraud else 3, 3, n_rows)).astype(int),
            'NumUniqBeneficiaries'           : np.abs(np.random.normal(50 if is_fraud else 20, 25, n_rows)).astype(int),
            'AvgClaimDuration'               : np.abs(np.random.normal(12 if is_fraud else 7, 5, n_rows)),
            'ChronicCond_Alzheimer'          : np.random.binomial(1, 0.30 if is_fraud else 0.22, n_rows),
            'ChronicCond_Heartfailure'       : np.random.binomial(1, 0.35 if is_fraud else 0.25, n_rows),
            'ChronicCond_KidneyDisease'      : np.random.binomial(1, 0.33 if is_fraud else 0.23, n_rows),
            'ChronicCond_Cancer'             : np.random.binomial(1, 0.25 if is_fraud else 0.17, n_rows),
            'ChronicCond_ObstrPulmonary'     : np.random.binomial(1, 0.31 if is_fraud else 0.21, n_rows),
            'ChronicCond_Depression'         : np.random.binomial(1, 0.28 if is_fraud else 0.19, n_rows),
            'ChronicCond_Diabetes'           : np.random.binomial(1, 0.37 if is_fraud else 0.27, n_rows),
            'ChronicCond_IschemicHeart'      : np.random.binomial(1, 0.33 if is_fraud else 0.23, n_rows),
            'ChronicCond_Osteoporasis'       : np.random.binomial(1, 0.24 if is_fraud else 0.17, n_rows),
            'ChronicCond_rheumatoidarthritis': np.random.binomial(1, 0.22 if is_fraud else 0.16, n_rows),
            'ChronicCond_stroke'             : np.random.binomial(1, 0.26 if is_fraud else 0.18, n_rows),
            'RenalDiseaseIndicator'          : np.random.binomial(1, 0.31 if is_fraud else 0.19, n_rows),
            'Gender'                         : np.random.binomial(1, 0.48, n_rows),
            'Race'                           : np.random.choice([1,2,3,4,5], n_rows, p=[0.80,0.10,0.04,0.03,0.03]),
            'State'                          : np.random.randint(1, 53,  n_rows),
            'County'                         : np.random.randint(1, 500, n_rows),
            'NumDiagnosisCodes'              : np.abs(np.random.normal(4.5 if is_fraud else 2.5, 2.5, n_rows)).astype(int),
            'NumProcedureCodes'              : np.abs(np.random.normal(3.2 if is_fraud else 1.8, 2.0, n_rows)).astype(int),
            'HasAttendingPhysician'          : np.random.binomial(1, 0.95, n_rows),
            'HasOperatingPhysician'          : np.random.binomial(1, 0.65 if is_fraud else 0.48, n_rows),
            'HasOtherPhysician'              : np.random.binomial(1, 0.55 if is_fraud else 0.38, n_rows),
            'PotentialFraud'                 : [1]*n_rows if is_fraud else [0]*n_rows
        }

    df = pd.concat([
        pd.DataFrame(_gen(n_fraud, True)),
        pd.DataFrame(_gen(n_legit, False))
    ], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)

    # Ruido de etiqueta (~3 %) para simular registros ambiguos reales
    noise_idx = np.random.choice(df.index, size=int(0.03 * len(df)), replace=False)
    df.loc[noise_idx, 'PotentialFraud'] = 1 - df.loc[noise_idx, 'PotentialFraud']

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# FASE 2 · PASO 2 — ANÁLISIS EXPLORATORIO DE DATOS (EDA)
# ═══════════════════════════════════════════════════════════════════════════════

def run_eda(df: pd.DataFrame) -> None:
    """Imprime estadísticas descriptivas básicas del dataset."""
    print("\n" + "="*60)
    print("EDA — Análisis Exploratorio de Datos")
    print("="*60)
    print(f"  Registros    : {df.shape[0]:,}")
    print(f"  Variables    : {df.shape[1]}")
    print(f"  Valores nulos: {df.isnull().sum().sum()}")
    print(f"\n  Distribución de clases:")
    counts = df['PotentialFraud'].value_counts()
    print(f"    No Fraude (0): {counts[0]:,} ({counts[0]/len(df)*100:.1f} %)")
    print(f"    Fraude    (1): {counts[1]:,} ({counts[1]/len(df)*100:.1f} %)")
    print(f"  Ratio de desbalance: {counts[0]/counts[1]:.1f}:1")
    print(f"\n  Medias de variables monetarias por clase:")
    cols = ['InscClaimAmtReimbursed', 'IPAnnualReimbursementAmt', 'OPAnnualReimbursementAmt']
    print(df.groupby('PotentialFraud')[cols].mean().round(2).to_string())


# ═══════════════════════════════════════════════════════════════════════════════
# FASE 2 · PASO 3 — ENTRENAMIENTO DE MODELOS
# ═══════════════════════════════════════════════════════════════════════════════

def train_models(X_train_res, y_train_res, X_test, y_test):
    """
    Entrena y evalúa Random Forest y XGBoost sobre el conjunto de prueba.

    Estrategia de manejo del desbalance
    ------------------------------------
    Se aplica SMOTE (Synthetic Minority Over-sampling Technique) exclusivamente
    sobre el conjunto de entrenamiento, evitando fuga de información hacia el
    conjunto de prueba (Chawla et al., 2002).
    """
    # ── Random Forest ────────────────────────────────────────────
    rf = RandomForestClassifier(
        n_estimators   = 300,
        max_depth      = 12,
        min_samples_split = 8,
        min_samples_leaf  = 3,
        max_features   = 'sqrt',
        class_weight   = 'balanced',
        random_state   = SEED,
        n_jobs         = -1
    )
    rf.fit(X_train_res, y_train_res)

    # ── XGBoost ──────────────────────────────────────────────────
    xgb_clf = xgb.XGBClassifier(
        n_estimators       = 400,
        max_depth          = 5,
        learning_rate      = 0.05,
        subsample          = 0.75,
        colsample_bytree   = 0.75,
        min_child_weight   = 8,
        gamma              = 2,
        reg_alpha          = 0.5,
        reg_lambda         = 2,
        random_state       = SEED,
        eval_metric        = 'logloss',
        verbosity          = 0
    )
    xgb_clf.fit(X_train_res, y_train_res,
                eval_set=[(X_test, y_test)], verbose=False)

    return rf, xgb_clf


def evaluate_model(model, X_test, y_test, name: str) -> dict:
    """Calcula y devuelve métricas estándar para problemas de clasificación binaria."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        'acc' : round(accuracy_score(y_test, y_pred),            4),
        'prec': round(precision_score(y_test, y_pred),           4),
        'rec' : round(recall_score(y_test, y_pred),              4),
        'f1'  : round(f1_score(y_test, y_pred),                  4),
        'auc' : round(roc_auc_score(y_test, y_prob),             4),
        'apr' : round(average_precision_score(y_test, y_prob),   4),
    }

    print(f"\n{name}:")
    print(f"  Accuracy  = {metrics['acc']:.4f}")
    print(f"  Precision = {metrics['prec']:.4f}  (clase fraude)")
    print(f"  Recall    = {metrics['rec']:.4f}  (clase fraude)")
    print(f"  F1-Score  = {metrics['f1']:.4f}  (clase fraude)")
    print(f"  AUC-ROC   = {metrics['auc']:.4f}")
    print(f"  AUC-PR    = {metrics['apr']:.4f}")
    print(f"  Matriz de Confusión:")
    print(f"  {confusion_matrix(y_test, y_pred)}")

    return metrics


# ═══════════════════════════════════════════════════════════════════════════════
# FASE 3 — MÓDULOS DE EXPLICABILIDAD (XAI)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_shap_global(model, X_test: pd.DataFrame, feat_names: list,
                         model_name: str, is_binary_rf: bool = False):
    """
    Calcula y guarda el gráfico de resumen SHAP (explicabilidad global).

    Para Random Forest con la API nueva de SHAP se utiliza shap.Explainer
    y se selecciona la salida correspondiente a la clase positiva (fraude).
    """
    explainer = shap.TreeExplainer(model)

    if is_binary_rf:
        shap_exp  = explainer(X_test)
        sv        = shap_exp[:, :, 1]   # clase fraude
        plot_vals = sv.values
    else:
        plot_vals = explainer.shap_values(X_test)

    fig = plt.figure(figsize=(10, 7))
    shap.summary_plot(plot_vals, X_test, feature_names=feat_names,
                      show=False, max_display=15)
    plt.title(f'Gráfico de Resumen SHAP — {model_name}\n'
              '(Explicabilidad Global: impacto de cada característica)', fontsize=11)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}fig_shap_summary_{model_name.lower().replace(" ","_")}.png',
                bbox_inches='tight', dpi=150)
    plt.close()
    return explainer


def compute_shap_local(explainer, X_test: pd.DataFrame, instance_idx: int,
                        model_name: str):
    """Genera el gráfico Waterfall SHAP para una instancia específica."""
    shap_exp = explainer(X_test)
    sv_class1 = shap_exp[:, :, 1]

    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(sv_class1[instance_idx], max_display=12, show=False)
    plt.title(f'Gráfico Waterfall SHAP — {model_name}\n'
              '(Explicabilidad Local: instancia individual)', fontsize=11)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}fig_shap_waterfall_{model_name.lower().replace(" ","_")}.png',
                bbox_inches='tight', dpi=150)
    plt.close()


def compute_lime_local(model, X_train: np.ndarray, X_test: pd.DataFrame,
                        feat_names: list, instance_idx: int, model_name: str):
    """Genera la explicación local LIME para una instancia específica."""
    lime_exp_obj = lime.lime_tabular.LimeTabularExplainer(
        training_data = X_train,
        feature_names = feat_names,
        class_names   = ['No Fraude', 'Fraude'],
        mode          = 'classification',
        random_state  = SEED
    )
    lime_inst = lime_exp_obj.explain_instance(
        data_row    = X_test.iloc[instance_idx].values,
        predict_fn  = model.predict_proba,
        num_features = 12,
        num_samples  = 1_000
    )
    fig = lime_inst.as_pyplot_figure()
    fig.set_size_inches(10, 6)
    fig.suptitle(f'Explicación Local LIME — {model_name}\n'
                 '(Factores más influyentes para la predicción individual)',
                 fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}fig_lime_local_{model_name.lower().replace(" ","_")}.png',
                bbox_inches='tight', dpi=150)
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# BLOQUE PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':

    # 1. Dataset
    print("Generando dataset...")
    df = build_dataset()
    df.to_csv(f'{OUTPUT_DIR}healthcare_fraud_dataset.csv', index=False)
    run_eda(df)

    # 2. Split
    X = df.drop('PotentialFraud', axis=1)
    y = df['PotentialFraud']
    feat_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)

    # 3. SMOTE (solo sobre train)
    smote = SMOTE(random_state=SEED, k_neighbors=5)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"\nPost-SMOTE: {pd.Series(y_train_res).value_counts().to_dict()}")

    # 4. Entrenamiento
    rf, xgb_clf = train_models(X_train_res, y_train_res, X_test, y_test)

    # 5. Evaluación
    print("\n" + "="*60)
    print("RESULTADOS — Conjunto de Prueba")
    print("="*60)
    m_rf  = evaluate_model(rf,      X_test, y_test, 'Random Forest')
    m_xgb = evaluate_model(xgb_clf, X_test, y_test, 'XGBoost')

    with open(f'{OUTPUT_DIR}metrics.json', 'w') as f:
        json.dump({'RF': m_rf, 'XGB': m_xgb}, f, indent=2)

    # 6. Serialización
    joblib.dump(rf,        f'{OUTPUT_DIR}model_rf.joblib')
    joblib.dump(xgb_clf,   f'{OUTPUT_DIR}model_xgb.joblib')
    joblib.dump(feat_names,f'{OUTPUT_DIR}feature_names.joblib')
    X_test.to_csv(f'{OUTPUT_DIR}X_test.csv', index=False)
    y_test.to_csv(f'{OUTPUT_DIR}y_test.csv', index=False)

    # 7. XAI — SHAP global
    print("\nGenerando explicaciones SHAP globales...")
    exp_rf = compute_shap_global(rf, X_test.reset_index(drop=True),
                                  feat_names, 'Random Forest', is_binary_rf=True)
    compute_shap_global(xgb_clf, X_test.reset_index(drop=True),
                         feat_names, 'XGBoost', is_binary_rf=False)

    # 8. XAI — SHAP local
    X_test_r  = X_test.reset_index(drop=True)
    y_test_r  = y_test.reset_index(drop=True)
    fraud_idx = int(y_test_r[y_test_r == 1].index[0])

    print("Generando explicaciones SHAP locales...")
    compute_shap_local(exp_rf, X_test_r, fraud_idx, 'Random Forest')

    # 9. XAI — LIME local
    print("Generando explicaciones LIME locales...")
    compute_lime_local(rf, X_train_res.values, X_test_r,
                        feat_names, fraud_idx, 'Random Forest')

    print("\n[COMPLETADO] Pipeline ML + XAI finalizado.")
