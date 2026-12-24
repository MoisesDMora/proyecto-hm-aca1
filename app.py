import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Configuración inicial de la página
st.set_page_config(page_title="Simulador H&amp;M - ACA 1", layout="wide")

st.title("🛒 Predicción del Perfil de Cliente - H&amp;M")
st.markdown("Aplicación interactiva para predecir el **Grupo de Edad** de un cliente según su comportamiento de compra utilizando el modelo de **Árbol de Decisión**.")

# Cargar el modelo y escalador exportados
@st.cache_resource
def load_assets():
    model = joblib.load('best_model.joblib')
    scaler = joblib.load('scaler.joblib')
    return model, scaler

model, scaler = load_assets()

# Formulario de entrada en el panel lateral (Sidebar)
st.sidebar.header("📊 Atributos del Cliente")
total_transactions = st.sidebar.number_input("Total de Compras Realizadas", min_value=1, max_value=500, value=15)
total_spent = st.sidebar.number_input("Gasto Total Acumulado ($)", min_value=0.0, max_value=10000.0, value=350.0)
avg_price = st.sidebar.number_input("Precio Promedio por Prenda ($)", min_value=0.0, max_value=500.0, value=23.3)

active_opt = st.sidebar.selectbox("¿Cliente Activo en Plataforma?", ["Sí", "No"], index=0)
active = 1 if active_opt == "Sí" else 0

fn_opt = st.sidebar.selectbox("¿Suscrito a Fashion News (FN)?", ["Sí", "No"], index=1)
fn = 1 if fn_opt == "Sí" else 0

# Botón de predicción
if st.sidebar.button("🔮 Predecir Grupo de Edad"):
    input_data = pd.DataFrame([[fn, active, total_transactions, total_spent, avg_price]],
                              columns=['fn', 'active', 'total_transactions', 'total_spent', 'avg_price'])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    probabilities = model.predict_proba(input_scaled)

    label_map = {0: "Joven (&lt;25 años)", 1: "Adulto (25-50 años)", 2: "Senior (&gt;50 años)"}

    st.success(f"🎯 **Categoría Predicha:** {label_map[prediction[0]]}")
                                                 
    st.subheader("📈 Probabilidad por Rango de Edad")
    prob_df = pd.DataFrame({
        'Rango de Edad': ["Joven (<25)", "Adulto (25-50)", "Senior (>50)"],
        'Probabilidad (%)': [round(p * 100, 2) for p in probabilities[0]]
    })
    st.dataframe(prob_df, use_container_width=True)
        
# Sección explicativa de los modelos (Requisito ACA 1)
with st.expander("📊 Ver Comparación de Algoritmos Entrenados (ACA N° 1)"):
    st.markdown("Resultados obtenidos tras entrenar y comparar **3 modelos** con más de 1.3 millones de registros:")
    metrics_data = pd.DataFrame({
        "Modelo": ["Regresión Logística (Clásico 1)", "Árbol de Decisión (Clásico 2 - Seleccionado)", "Red Neuronal MLP (Deep Learning)"],
        "Accuracy": [0.4886, 0.4909, 0.4894],
        "Precision": [0.4376, 0.4474, 0.4568],
        "Recall": [0.4886, 0.4909, 0.4894],
        "F1-Score": [0.3290, 0.3536, 0.3395],
        "Tiempo Entrenam. (s)": [3.29, 1.95, 26.26]
    })
    st.dataframe(metrics_data, use_container_width=True)