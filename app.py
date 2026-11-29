import streamlit as st
import os
from co2_pinn import train_and_save_model, load_model_and_scalers
import numpy as np
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dat.xlsx"
MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = MODELS_DIR / "best_model.pth"
SCALER_X_PATH = MODELS_DIR / "scaler_X.pkl"
SCALER_C_PATH = MODELS_DIR / "scaler_C.pkl"

st.title("PINN Application")

# Sidebar
st.sidebar.header("Model Control")

train_clicked = st.sidebar.button("Train Model")

model = None
scaler_X = None
scaler_C = None

# ✅ If user wants to train or model does not exist
# ✅ If user wants to train or model does not exist
if train_clicked or not (
    MODEL_PATH.exists()
    and SCALER_X_PATH.exists()
    and SCALER_C_PATH.exists()
):
    with st.spinner("Training model... Please wait."):
        train_and_save_model(csv_path=str(DATA_PATH)) # فرض بر این است که این تابع فایل‌ها را می‌سازد
    st.success("✅ Model trained and saved.")
    
    # اضافه کردن این خط برای لود شدن مدل بلافاصله بعد از آموزش
    model, scaler_X, scaler_C = load_model_and_scalers(
        model_path=str(MODEL_PATH),
        scaler_x_path=str(SCALER_X_PATH),
        scaler_c_path=str(SCALER_C_PATH),
    ) 

# ✅ Only load when files exist (no ugly error)
else:
    model, scaler_X, scaler_C = load_model_and_scalers(
        model_path=str(MODEL_PATH),
        scaler_x_path=str(SCALER_X_PATH),
        scaler_c_path=str(SCALER_C_PATH),
    )
    st.success("✅ Model loaded successfully.")

# =========================
# Inference Section
# =========================
if model is not None:
    st.subheader("Prediction")

    df = pd.read_excel(
        DATA_PATH,
        sheet_name="WholeData"
    )

    # فقط IL هایی که مدل رویشان آموزش دیده
    df = df[
        df["IL"].isin([
            "[BMIM][PF6]",
            "[BMIM][BF4]"
        ])
    ]
    selected_il = st.selectbox(
        "Select Ionic Liquid",
        ["[BMIM][PF6]", "[BMIM][BF4]"]
    )
    
    selected_df = df[
        df["IL"] == selected_il
    ]

    P_min = float(selected_df["P"].min())
    P_max = float(selected_df["P"].max())

    T_min = float(selected_df["T"].min())
    T_max = float(selected_df["T"].max())

    if selected_il == "[BMIM][PF6]":
        il_value = 0
    else:
        il_value = 1

    P = st.number_input(
        "Pressure (bar)",
        min_value=P_min,
        max_value=P_max,
        value=P_min
    )
    
    T = st.number_input(
        "Temperature (K)",
        min_value=T_min,
        max_value=T_max,
        value=float(selected_df["T"].mean())
    )

    if st.button("Predict"):
        if selected_il == "[BMIM][PF6]":
            il_features = [1, 0]
        else:
            il_features = [0, 1]
        
        X = np.array([[
            il_features[0],
            il_features[1],
            T,
            P
        ]])
        X_scaled = scaler_X.transform(X)

        with torch.no_grad():
            C_scaled = F.softplus(
                model(
                    torch.tensor(X_scaled, dtype=torch.float32)
                )
            )
        C = scaler_C.inverse_transform(C_scaled.numpy())
        st.metric(
            "CO₂ Solubility (mole fraction)",
            float(C[0, 0])
        )
        P_plot = np.linspace(1, 20, 100)

        if selected_il == "[BMIM][PF6]":
            il_plot = [
                np.ones_like(P_plot),
                np.zeros_like(P_plot)
            ]
        else:
            il_plot = [
                np.zeros_like(P_plot),
                np.ones_like(P_plot)
            ]

        X_plot = np.column_stack([
            il_plot[0],
            il_plot[1],
            np.full_like(P_plot, T),
            P_plot
        ])

        X_plot_scaled = scaler_X.transform(X_plot)

        with torch.no_grad():
            C_plot_scaled = F.softplus(
                model(
                    torch.tensor(X_plot_scaled, dtype=torch.float32)
                )
            ).numpy()
        C_plot = scaler_C.inverse_transform(C_plot_scaled)

        fig, ax = plt.subplots()

        ax.plot(P_plot, C_plot)

        ax.set_xlabel("Pressure")
        ax.set_ylabel("Solubility")
        ax.set_title("Prediction Curve")

        st.pyplot(fig)
    st.info(
        "This model is designed for low-pressure CO₂ solubility prediction."
    )
    st.warning(
        "Model is validated only for low-pressure regime and selected ionic liquids."
    )
if not DATA_PATH.exists():
    st.error(f"❌ فایل داده پیدا نشد: {DATA_PATH}")
    st.stop()