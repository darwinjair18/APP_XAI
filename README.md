# Prototipo Web XAI — Detección de Fraude en Seguros Médicos

Trabajo de Fin de Máster · Máster Universitario en Inteligencia Artificial (UNIR)
Autor: Darwin Guailla · Director: Amaya Carriba Pérez

Aplicación web interactiva que integra modelos de Aprendizaje Automático
(Random Forest y XGBoost) con técnicas de Inteligencia Artificial Explicable
(SHAP y LIME) para la detección de fraude en reclamaciones de seguros médicos.

## Contenido del paquete

```
pipeline_ml_xai.py     Pipeline reproducible de modelado y explicabilidad
app.py                 Aplicación web Streamlit (prototipo)
model_rf.joblib        Modelo Random Forest entrenado y serializado
model_xgb.joblib       Modelo XGBoost entrenado y serializado
feature_names.joblib   Lista de nombres de las características
X_test.csv             Conjunto de prueba (reclamaciones de ejemplo)
y_test.csv             Etiquetas reales del conjunto de prueba
requirements.txt       Dependencias del proyecto
```

## Requisitos

- Python 3.10 o superior.
- Las dependencias listadas en `requirements.txt`.

## Instalación

```bash
pip install -r requirements.txt
```

## Ejecución

### 1. Reproducir el pipeline de modelado (opcional)

Genera el dataset, entrena ambos modelos, evalúa su rendimiento y produce
las figuras de explicabilidad:

```bash
python pipeline_ml_xai.py
```

### 2. Lanzar la aplicación web

```bash
streamlit run app.py
```

La aplicación se abrirá en el navegador (por defecto, http://localhost:8501).

## Funcionalidades (mapeo con los requisitos del Capítulo 4)

| Requisito | Funcionalidad |
|-----------|---------------|
| RF-01 | Carga de los modelos Random Forest y XGBoost serializados. |
| RF-02 | Predicción individual de riesgo de fraude con probabilidad asociada. |
| RF-03a | Explicación local SHAP (gráfico waterfall). |
| RF-03b | Explicación local LIME (factores más influyentes). |
| RF-04 | Explicabilidad global mediante gráfico de resumen SHAP. |
| RF-05 | Interfaz interactiva con selección de modelo y reclamación. |
| RNF-01 | Interfaz orientada a expertos del dominio, no a científicos de datos. |
| RNF-02 | Cálculo optimizado de explicaciones mediante caché de explicadores. |
| RNF-04 | Arquitectura modular (predicción y explicabilidad desacopladas). |

## Notas sobre el conjunto de datos

El prototipo se sustenta sobre una versión del dataset *Healthcare Provider
Fraud Detection Analysis* (Gupta, 2018), disponible públicamente en Kaggle bajo
licencia CC0. Las etiquetas de fraude se asignan a nivel de proveedor sanitario.
