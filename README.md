# CO₂ Solubility Prediction in Ionic Liquids Using Physics-Informed Neural Networks

A Python-based project exploring the application of Physics-Informed Neural Networks (PINNs) to predict carbon dioxide (CO₂) solubility in selected ionic liquids.

The project combines experimental data, neural network modeling, and a physics-based monotonicity constraint to investigate pressure-dependent CO₂ solubility.

> **Project status:** Research and development / Experimental implementation

## Overview

The solubility of carbon dioxide in ionic liquids is relevant to carbon capture and separation processes. Predicting this property under different temperature and pressure conditions can help investigate the behavior of ionic liquids.

This project explores a Physics-Informed Neural Network (PINN) approach for predicting CO₂ solubility using temperature, pressure, and ionic-liquid identity as input features.

The current implementation focuses on two ionic liquids:

- `[BMIM][PF6]`
- `[BMIM][BF4]`

The model is implemented using PyTorch, while Streamlit provides an interactive interface for training and prediction.

## Methodology

### Input and output variables

The model uses four input features:

| Feature          | Description                             |
| ---------------- | --------------------------------------- |
| IL `[BMIM][PF6]` | One-hot encoded ionic-liquid identifier |
| IL `[BMIM][BF4]` | One-hot encoded ionic-liquid identifier |
| Temperature (T)  | Temperature in Kelvin                   |
| Pressure (P)     | Pressure in bar                         |

The output is CO₂ solubility, represented as a mole fraction.

### Neural network architecture

The current model is a fully connected feed-forward neural network with:

- Input layer: 4 features
- Hidden layers: 2 fully connected layers
- Hidden layer width: 64 neurons
- Hidden activation: Tanh
- Output activation: Softplus

The Softplus output activation is used to encourage non-negative predictions.

### Physics-informed constraint

In addition to the data-fitting loss, the model includes a physics-based penalty related to the pressure dependence of CO₂ solubility.

The current implementation penalizes negative values of the predicted solubility derivative with respect to pressure:

\[
\mathcal{L}\_{physics}
=
\operatorname{mean}
\left[
\max\left(0,-\frac{\partial C}{\partial P}\right)^2
\right]
\]

The total training loss is:

\[
\mathcal{L}_{total}
=
\mathcal{L}_{data}

- \lambda*{physics}\mathcal{L}*{physics}
  \]

where:

- \(\mathcal{L}\_{data}\) is the mean squared error (MSE).
- \(\mathcal{L}\_{physics}\) penalizes negative pressure derivatives.
- \(\lambda\_{physics}\) controls the contribution of the physics-based penalty.

This constraint represents a modeling assumption for the pressure regime considered. Its validity and usefulness should be evaluated against experimental behavior and unconstrained baseline models.

## Data

The application expects an Excel dataset at:

`data/dat.xlsx`

The workbook must contain a sheet named `WholeData` with the following columns:

| Column | Description             |
| ------ | ----------------------- |
| `IL`   | Ionic-liquid identifier |
| `T`    | Temperature             |
| `P`    | Pressure                |
| `C`    | CO₂ solubility          |

Only the two ionic liquids listed above are currently selected during data preparation.

**Dataset attribution:**
The dataset used in this project was obtained directly from the corresponding
authors of the following publication:

Ali, M., Sarwar, T., Mubarak, N. M., Karri, R. R., Mazari, S. A., Ghalib, L.,
& Bibi, A. (2024). _Prediction of CO2 solubility in Ionic liquids for CO2
capture using deep learning models._ Scientific Reports, 14, 14730.
https://doi.org/10.1038/s41598-024-65499-y

The original article is published open access under a Creative Commons
Attribution 4.0 International License (CC BY 4.0). According to the article's
Data availability statement, the datasets are available from the corresponding
author upon reasonable request; in this project, the data were kindly provided
by the authors for research use. Users of this repository should cite the
original publication and comply with the authors' data-use terms. This project
does not redistribute the original dataset unless permitted by the data owners.

## Training and evaluation

The dataset is divided into:

- Training set
- Validation set
- Test set

The current implementation uses a random split with a fixed `random_state` and stratification by ionic-liquid identity.

The model is trained using the Adam optimizer and Mean Squared Error (MSE), together with the physics-based penalty.

The following evaluation metrics are calculated on the test set:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of determination (\(R^2\))

The training script also generates diagnostic plots, including:

- Predicted vs. experimental values
- Residual analysis
- Solubility vs. pressure
- Comparison between the selected ionic liquids
- Experimental data vs. model prediction
- Training and validation loss curves

## Project structure

```text
CO2-PINN/
│
├── app.py
├── co2_pinn.py
├── requirements.txt
├── README.md
│
├── data/
│   └── dat.xlsx
│
├── models/
│   ├── best_model.pth
│   ├── scaler_X.pkl
│   └── scaler_C.pkl
│
└── results/
    ├── predicted_vs_real.png
    ├── residual_plot.png
    ├── comparison_plot.png
    ├── experimental_vs_prediction.png
    ├── solubility_vs_pressure.png
    └── loss_plot.png
```

The `models/` and `results/` directories are created by the training script. Model files and plots are generated during training.

## Installation

Clone the repository:

```bash
git clone https://github.com/vaezimohsenj-lab/CO2-PINN.git
cd CO2-PINN
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Make sure the dataset is placed at:

```text
data/dat.xlsx
```

## Running the application

Launch the Streamlit application:

```bash
streamlit run app.py
```

The application provides:

1. Model training through the sidebar.
2. Loading of a previously trained model.
3. Selection of one of the supported ionic liquids.
4. Temperature and pressure inputs within the available dataset ranges.
5. CO₂ solubility prediction.
6. A pressure-dependent prediction curve.

## Current limitations

This implementation is an exploratory research project and should not be considered a fully validated thermodynamic model.

Current limitations include:

- Only two ionic liquids are included.
- The physics-informed constraint currently focuses on monotonicity with respect to pressure.
- The physical constraint and its weighting require further investigation.
- Performance should be compared against data-driven baseline models.
- Generalization to unseen ionic liquids and conditions has not been established.
- Further validation against independent experimental data is needed.

## Future work

Potential directions for further development include:

- Comparing PINNs with standard neural networks trained without physics-based constraints.
- Investigating the influence of the physics-loss weighting parameter.
- Improving data preprocessing and validation strategies.
- Evaluating generalization across different temperature and pressure ranges.
- Exploring additional physical constraints.
- Extending the model to more ionic liquids.
- Improving reproducibility and model evaluation.

## Technologies

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Motivation

This project is part of my independent learning in computational physics, scientific machine learning, and physics-informed neural networks.

My goal is to explore how physical knowledge can be incorporated into machine learning models to improve scientific prediction and modeling.
