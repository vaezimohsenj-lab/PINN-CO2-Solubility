import streamlit as st 
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import os
import joblib
import matplotlib.pyplot as plt 
from sklearn.metrics import mean_absolute_error, r2_score
import torch.nn.functional as F
from sklearn.metrics import mean_squared_error
torch.manual_seed(42)
np.random.seed(42)
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dat.xlsx"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR.mkdir(exist_ok=True)  # اگر پوشه models نبود بسازد
RESULTS_DIR.mkdir(exist_ok=True)  # اگر پوشه results نبود بسازد

# --- Model Definition ---
class PINN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(PINN, self).__init__()
        self.layer_1 = nn.Linear(input_dim, hidden_dim)
        self.layer_2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer_out = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.Tanh() # Tanh activation for smoother scientific regression

    def forward(self, x):
        x = self.layer_1(x)
        x = self.activation(x)
        x = self.layer_2(x)
        x = self.activation(x)
        x = self.layer_out(x)
        return x

# --- Physics Loss ---
def physics_loss(model, X_tensor):

    # فعال کردن گرادیان روی ورودی‌ها
    X_phys = X_tensor.clone().detach().requires_grad_(True)

    # پیش‌بینی مستقیم C
    # Softplus ensures positive solubility predictions
    C_pred = F.softplus(model(X_phys))

    # محاسبه گرادیان‌ها
    gradients = torch.autograd.grad(
        outputs=C_pred,
        inputs=X_phys,
        grad_outputs=torch.ones_like(C_pred),
        create_graph=True
    )[0]

    # Pressure column (P) is index 3
    dC_dP = gradients[:, 3:4]
    
    # اگر مشتق منفی شود جریمه بده
    loss_phys = torch.mean(torch.relu(-dC_dP) ** 2)

    return loss_phys

# --- Data Preparation ---

 # Loads experimental CO₂ solubility data,
 # filters selected ionic liquids,
 # scales features and target values,
 # and splits data into train/validation/test sets.
 # Parameters:
 # csv_path : str
# Path to dataset file
 # Returns:
# Training, validation, and test tensors
# along with fitted scalers
def prepare_data(csv_path):
    
    df = pd.read_excel(
        csv_path,
        sheet_name="WholeData"
    )

    df = df[["IL", "T", "P", "C"]]
    
    df = df[
        df["IL"].isin([
            "[BMIM][PF6]",
            "[BMIM][BF4]"
        ])
    ]
    
    labels = df["IL"]

    # One-hot encoding for IL
    df = pd.get_dummies(df, columns=["IL"])

    
    
    X = df[
        [
            "IL_[BMIM][PF6]",
            "IL_[BMIM][BF4]",
            "T",
            "P"
        ]
    ].values

    C = df["C"].values.reshape(-1, 1)
    
    # Scale features and target
    scaler_X = MinMaxScaler()
    scaler_C = MinMaxScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    C_scaled = scaler_C.fit_transform(C)
    
    # Convert to PyTorch tensors
    X_t = torch.tensor(X_scaled, dtype=torch.float32)
    C_t = torch.tensor(C_scaled, dtype=torch.float32)
    
    # Split data
    # Using a small split for demonstration; adjust as needed

    X_train_val, X_test, C_train_val, C_test, labels_train_val, labels_test = train_test_split(
    X_t,
    C_t,
    labels,
    test_size=0.15,
    random_state=42,
    stratify=labels
    )

    X_train, X_val, C_train, C_val, labels_train, labels_val = train_test_split(
        X_train_val,
        C_train_val,
        labels_train_val,
        test_size=0.1765,
        random_state=42,
        stratify=labels_train_val
    )
    
    # Return scaled tensors AND the scalers
    return (
        X_train,
        C_train,
        X_val,
        C_val,
        X_test,
        C_test,
        scaler_X,
        scaler_C
    )

# --- Model Training ---
# Function to train the model and return scalers and model

def train_and_save_model(csv_path="dat.xlsx", epochs=3000, lambda_phys=1.0):
    if csv_path is None:
        csv_path = DATA_PATH
    csv_path = str(csv_path)
    (
        X_train_t,
        C_train_t,
        X_val_t,
        C_val_t,
        X_test_t,
        C_test_t,
        scaler_X,
        scaler_C
    ) = prepare_data(csv_path)

    input_dim = X_train_t.shape[1]
    hidden_dim = 64
    output_dim = C_train_t.shape[1]

    model = PINN(input_dim, hidden_dim, output_dim)
    optimizer = optim.Adam(model.parameters(), lr=0.0005)   # نرخ یادگیری نصف شده پیشنهادی
    criterion = nn.MSELoss()

    train_losses, val_losses, val_epochs = [], [], []
    best_val_loss = float('inf')

    patience = 10

    counter = 0

    for epoch in range(epochs):
        optimizer.zero_grad()

        # پیش‌بینی C و محاسبه loss
        C_pred_train = F.softplus(model(X_train_t))

        loss_data = criterion(C_pred_train, C_train_t)
        loss_phys = physics_loss(model, X_train_t)
        loss = loss_data + lambda_phys * loss_phys

        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

        if (epoch + 1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                C_pred_val = F.softplus(model(X_val_t))
                val_loss_data = criterion(C_pred_val, C_val_t)

            val_loss_phys = physics_loss(model, X_val_t)

            total_val_loss = (
                val_loss_data +
                lambda_phys * val_loss_phys
            )

            if total_val_loss.item() < best_val_loss:

                best_val_loss = total_val_loss.item()

                counter = 0

                torch.save(
                    model.state_dict(),
                    MODELS_DIR / "best_model.pth"
                )

            else:
            
                counter += 1
            if counter >= patience:

                print("⛔ Early stopping activated.")

                break

            val_losses.append(total_val_loss.item())
            val_epochs.append(epoch + 1)
            print(
                f'Epoch {epoch+1}/{epochs} | '
                f'Train Loss: {loss.item():.6f} | '
                f'Validation Loss: {total_val_loss.item():.6f}'
            )
            model.train()

    print("✅ Training completed successfully")

    if os.path.exists(MODELS_DIR /"best_model.pth"):
        model.load_state_dict(
            torch.load(MODELS_DIR /"best_model.pth")
        )
    
    model.eval()

    with torch.no_grad():
        C_pred_test = F.softplus(
            model(X_test_t)
        ).numpy()

    C_real_test_scaled = C_test_t.numpy()

    C_real_test = scaler_C.inverse_transform(
        C_real_test_scaled
    )

    C_pred_test = scaler_C.inverse_transform(
        C_pred_test
    )

    mae = mean_absolute_error(
        C_real_test,
        C_pred_test
    )

    r2 = r2_score(
        C_real_test,
        C_pred_test
    )

    print("MAE:", mae)
    print("R2:", r2)

    st.write(f"MAE: {mae:.6f}")
    st.write(f"R² Score: {r2:.6f}")
    rmse = np.sqrt(
        mean_squared_error(
            C_real_test,
            C_pred_test
        )
    )

    print("RMSE:", rmse)

    st.write(f"RMSE: {rmse:.6f}")

    fig1, ax1 = plt.subplots(figsize=(6,6))

    ax1.scatter(C_real_test, C_pred_test, alpha=0.7)

    min_val = min(C_real_test.min(), C_pred_test.min())
    max_val = max(C_real_test.max(), C_pred_test.max())

    ax1.plot(
        [min_val, max_val],
        [min_val, max_val],
        'r--'
    )

    ax1.set_xlabel("Real C")
    ax1.set_ylabel("Predicted C")
    ax1.set_title("Predicted vs Real")

    st.pyplot(fig1)
    fig1.savefig(
        RESULTS_DIR / "predicted_vs_real.png",
        dpi=300,
        bbox_inches="tight"
    )
    residuals = C_real_test - C_pred_test

    fig3, ax3 = plt.subplots(figsize=(8,5))
    
    ax3.scatter(C_real_test, residuals)
    
    ax3.axhline(0, linestyle='--')
    
    ax3.set_xlabel("Real C")
    ax3.set_ylabel("Residual")
    ax3.set_title("Residual Analysis")
    
    st.pyplot(fig3)

    fig3.savefig(
        RESULTS_DIR / "residual_plot.png",
        dpi=300,
        bbox_inches="tight"
    )
    P_range = np.linspace(1, 20, 100)

    T_fixed = 298.0

    # One-hot encoding representation for [BMIM][PF6]
    X_plot = np.column_stack([
        np.ones_like(P_range),
        np.zeros_like(P_range),
        np.full_like(P_range, T_fixed),
        P_range
    ])

    X_plot_scaled = scaler_X.transform(X_plot)

    with torch.no_grad():
        C_plot_scaled = F.softplus(
            model(
                torch.tensor(X_plot_scaled, dtype=torch.float32)
            )
        ).numpy()

    C_plot = scaler_C.inverse_transform(C_plot_scaled)

    fig2, ax2 = plt.subplots(figsize=(8,5))

    ax2.plot(P_range, C_plot)

    ax2.set_xlabel("Pressure")
    ax2.set_ylabel("Solubility")
    ax2.set_title("Solubility vs Pressure")

    st.pyplot(fig2)
    P_range = np.linspace(1, 20, 100)

    T_fixed = 298

    X_pf6 = np.column_stack([
        np.ones_like(P_range),
        np.zeros_like(P_range),
        np.full_like(P_range, T_fixed),
        P_range
    ])

    X_bf4 = np.column_stack([
        np.zeros_like(P_range),
        np.ones_like(P_range),
        np.full_like(P_range, T_fixed),
        P_range
    ])

    X_pf6_scaled = scaler_X.transform(X_pf6)
    X_bf4_scaled = scaler_X.transform(X_bf4)

    with torch.no_grad():

        C_pf6 = F.softplus(
            model(torch.tensor(X_pf6_scaled, dtype=torch.float32))
        ).numpy()

        C_bf4 = F.softplus(
            model(torch.tensor(X_bf4_scaled, dtype=torch.float32))
        ).numpy()

    C_pf6 = scaler_C.inverse_transform(C_pf6)
    C_bf4 = scaler_C.inverse_transform(C_bf4)

    fig_compare, ax_compare = plt.subplots(figsize=(8,5))

    ax_compare.plot(P_range, C_pf6, label='[BMIM][PF6]')
    ax_compare.plot(P_range, C_bf4, label='[BMIM][BF4]')

    ax_compare.set_xlabel("Pressure (bar)")
    ax_compare.set_ylabel("CO₂ Solubility")
    ax_compare.set_title(
        "Comparison of CO₂ Solubility in Different Ionic Liquids"
    )

    ax_compare.legend()

    st.pyplot(fig_compare)
    fig_compare.savefig(
        RESULTS_DIR / "comparison_plot.png",
        dpi=300,
        bbox_inches="tight"
    )
    # =========================
    # Experimental vs Prediction
    # =========================

    df_plot = pd.read_excel(
        csv_path,
        sheet_name="WholeData"
    )

    df_plot = df_plot[
        df_plot["IL"] == "[BMIM][PF6]"
    ]

    T_fixed = 298

    df_plot = df_plot[
        np.abs(df_plot["T"] - T_fixed) < 5
    ]

    P_real = df_plot["P"].values
    C_real = df_plot["C"].values

    P_model = np.linspace(
        P_real.min(),
        P_real.max(),
        100
    )

    X_model = np.column_stack([
        np.ones_like(P_model),
        np.zeros_like(P_model),
        np.full_like(P_model, T_fixed),
        P_model
    ])

    X_model_scaled = scaler_X.transform(X_model)

    with torch.no_grad():

        C_model_scaled = F.softplus(
            model(
                torch.tensor(
                    X_model_scaled,
                    dtype=torch.float32
                )
            )
        ).numpy()

    C_model = scaler_C.inverse_transform(
        C_model_scaled
    )

    fig_exp, ax_exp = plt.subplots(figsize=(8,5))

    ax_exp.scatter(
        P_real,
        C_real,
        label="Experimental Data"
    )

    ax_exp.plot(
        P_model,
        C_model,
        label="PINN Prediction"
    )

    ax_exp.set_xlabel("Pressure (bar)")
    ax_exp.set_ylabel("CO₂ Solubility")

    ax_exp.set_title(
        "Experimental vs PINN Prediction"
    )

    ax_exp.legend()

    st.pyplot(fig_exp)

    fig_exp.savefig(
        RESULTS_DIR / "experimental_vs_prediction.png",
        dpi=300,
        bbox_inches="tight"
    )
    # رسم نمودار (مانند قبل)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(range(1, len(train_losses) + 1), train_losses, label='Train Loss', color='blue')
    ax.plot(
        val_epochs,
        val_losses,
        label='Validation Loss',
        color='red'
    )
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training and Validation Loss Over Epochs')
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)
    fig.savefig(RESULTS_DIR / 'loss_plot.png', dpi=150, bbox_inches='tight')
    fig2.savefig(RESULTS_DIR / "solubility_vs_pressure.png", dpi=300, bbox_inches="tight")
    # Save fitted scalers for future inference
    
    joblib.dump(scaler_X, MODELS_DIR / "scaler_X.pkl")
    joblib.dump(scaler_C, MODELS_DIR / "scaler_C.pkl")

    return model, scaler_X, scaler_C

# --- Function to load model and scalers ---
def load_model_and_scalers(
    model_path=None,
    scaler_x_path=None,
    scaler_c_path=None,
    hidden_dim=64
):
    if model_path is None:
        model_path = MODELS_DIR / "best_model.pth"
    if scaler_x_path is None:
        scaler_x_path = MODELS_DIR / "scaler_X.pkl"
    if scaler_c_path is None:
        scaler_c_path = MODELS_DIR / "scaler_C.pkl"

    if not (os.path.exists(model_path)
            and os.path.exists(scaler_x_path)
            and os.path.exists(scaler_c_path)):
        raise FileNotFoundError("Model or scaler files not found.")

    scaler_X = joblib.load(scaler_x_path)
    scaler_C = joblib.load(scaler_c_path)

    # ✅ Robust dimension detection
    input_dim = scaler_X.n_features_in_
    output_dim = scaler_C.n_features_in_ if scaler_C.n_features_in_ is not None else 1

    model = PINN(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim
        )


    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    return model, scaler_X, scaler_C


# --- Main execution block for training (if run directly) ---
if __name__ == "__main__":
    # This block will run only if the script is executed directly
    # It's useful for initial training and saving
    print("Starting initial model training...")
    # train_and_save_model("dat.xlsx") # Uncomment to train initially
    # print("Initial training complete and model/scalers saved.")
    
    # Example of loading and predicting (for testing the load function)
    # model, sx, sc = load_model_and_scalers()
    # if model and sx and sc:
    #     # Example prediction (scaled input)
    #     X_example_scaled = sx.transform([[298, 50]]) 
    #     X_example_t = torch.tensor(X_example_scaled, dtype=torch.float32)
    #     with torch.no_grad():
    #         C_example_scaled = model(X_example_t).numpy()
    #     C_example = sc.inverse_transform(C_example_scaled)[0][0]
    #     print(f"Example prediction for T=298, P=50: {C_example:.5f}")
    pass # Keep this pass if you don't want it to auto-train when run directly
