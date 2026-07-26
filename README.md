# PGCB-Electricity-Forecasting-DIU
Machine Learning and Deep Learning pipeline for hourly electricity demand forecasting using the PGCB dataset.
# ⚡ PGCB Electricity Forecasting

Machine Learning and Deep Learning pipeline for **hourly electricity demand forecasting** using the **PGCB (Power Grid Company of Bangladesh) Hourly Generation Dataset**.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Latest-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 📖 Overview

This project develops a complete forecasting pipeline for predicting **next-hour electricity demand** using machine learning and deep learning models.

The workflow includes:

* Data preprocessing
* Exploratory Data Analysis (EDA)
* Feature engineering
* Model training and evaluation
* Forecast visualization
* Confidence interval estimation
* Anomaly detection
* Export of results for Streamlit dashboard integration

---

## 🚀 Features

* 📊 Exploratory Data Analysis (EDA)
* 🧹 Automatic data cleaning
* 📈 Time-series feature engineering
* 🌳 Random Forest forecasting
* ⚡ XGBoost forecasting
* 🧠 LSTM neural network forecasting
* 📉 Model comparison (MAE, RMSE, MAPE)
* 📌 Automatic best-model selection
* 📍 Anomaly detection
* 📤 CSV & JSON export for dashboard deployment

---

## 📂 Dataset

**Source:** PGCB Hourly Generation Dataset (Bangladesh)

The dataset includes hourly records of:

* Electricity Demand
* Total Generation
* Gas Generation
* Coal Generation
* Hydro Generation
* Solar Generation
* Wind Generation
* Imported Power
* Load Shedding

---

## ⚙️ Workflow

```text
Raw Dataset
      │
      ▼
Data Cleaning
      │
      ▼
Exploratory Data Analysis
      │
      ▼
Feature Engineering
      │
      ▼
Train / Validation / Test Split
      │
      ▼
Random Forest
      │
      ├──────────────┐
      ▼              │
XGBoost              │
      │              │
      ▼              │
LSTM                 │
      └──────────────┘
             │
             ▼
Performance Evaluation
             │
             ▼
Forecast Generation
             │
             ▼
Confidence Interval
             │
             ▼
Anomaly Detection
             │
             ▼
CSV Export for Dashboard
```

---

## 🤖 Models

The following forecasting models are implemented:

* Naïve Baseline
* Random Forest Regressor
* XGBoost Regressor
* Long Short-Term Memory (LSTM)

Evaluation metrics:

* Mean Absolute Error (MAE)
* Root Mean Square Error (RMSE)
* Mean Absolute Percentage Error (MAPE)

---

## 📊 Generated Outputs

The pipeline exports:

| File                            | Description              |
| ------------------------------- | ------------------------ |
| `pgcb_dashboard_data.csv`       | Clean hourly dataset     |
| `pgcb_dashboard_data_daily.csv` | Daily aggregated dataset |
| `pgcb_forecast_results.csv`     | Forecast results         |
| `pgcb_model_metrics.csv`        | Performance metrics      |
| `pgcb_meta.json`                | Dashboard metadata       |

---

## 💻 Installation

Clone the repository:

```bash
git clone https://github.com/Mostafizur-Rahman-1296/PGCB-Electricity-Forecasting5.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run

```bash
python forecasting_pipeline.py
```

Or execute the notebook directly in **Google Colab**.

---

## 🛠 Technologies

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* TensorFlow / Keras
* Plotly
* Matplotlib
* Seaborn
* Google Colab

---

## 📈 Applications

* Electricity Demand Forecasting
* Smart Grid Analytics
* Energy Management Systems
* Load Prediction
* AI for Energy Systems

---

## 📄 License

This project is licensed under the **MIT License**.

---

## 👤 Author

**Mostafizur Rahman**

Department of Biomedical Engineering
Chittagong University of Engineering & Technology (CUET)

GitHub: https://github.com/Mostafizur-Rahman-1296

---

## ⭐ If you find this project useful, consider giving it a star!
