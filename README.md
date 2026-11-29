# Physics-Informed Neural Network (PINN) for CO₂ Solubility Prediction in Ionic Liquids

A Physics-Informed Neural Network that predicts the solubility of carbon dioxide (CO₂) in two common ionic liquids: **[BMIM][PF₆]** and **[BMIM][BF₄]**.

The model is trained on experimental data and is constrained by a physical law (Henry’s law – solubility increases with pressure), making the predictions more physically consistent.

---

## Features

- Physics-Informed loss (data loss + physics residual based on Henry’s law)
- Support for two ionic liquids: `[BMIM][PF6]` and `[BMIM][BF4]`
- Interactive Streamlit web application for training and prediction
- Pre-trained model included (`best_model.pth`)
- High accuracy on test set (R² ≈ 0.98)
- Visualization of training loss, predictions vs. experimental data, residuals, etc.

---

## Project Structure
