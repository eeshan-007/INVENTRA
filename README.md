# INVENTRA – Inventory & Demand Intelligence Platform

An intelligent inventory management and demand forecasting platform designed to help businesses make data-driven decisions, anticipate product demand, monitor stock levels, and optimise replenishment.

## Overview

INVENTRA combines demand forecasting, inventory monitoring, and analytics in a unified web application.

Users can upload datasets, process transaction records, generate demand forecasts, monitor inventory health, and calculate replenishment recommendations through an interactive dashboard.

## Key Features

- **Dynamic Dataset Management:** Upload, validate, preview, and activate Excel or CSV datasets.
- **Demand Forecasting:** Train forecasting models and generate 30-day product-level demand predictions.
- **Inventory Management:** Monitor current stock, daily forecast demand, and stock coverage.
- **Stock Alerts:** Identify products with high stockout risk or requiring replenishment.
- **Replenishment Recommendations:** Calculate recommended order quantities using demand and lead-time information.
- **Analytics Dashboard:** Visualise predicted demand and identify high-demand products.
- **Stock Updates:** Modify inventory quantities and maintain adjustment history.

## Technology Stack

### Frontend
- React
- Vite
- JavaScript
- CSS

### Backend
- Python
- FastAPI
- Pandas
- NumPy
- Scikit-learn

### Data and Machine Learning
- Random Forest Regression
- Time-series demand analysis
- Feature engineering
- Inventory forecasting and replenishment calculations

## Application Architecture

```text
INVENTRA/
│
├── backend/
│   ├── main.py
│   ├── dataset_manager.py
│   ├── improved_product_selection.py
│   ├── inventory_management.py
│   └── services/
│       └── direct_forecast_service.py
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── services/
│   │   ├── App.jsx
│   │   └── App.css
│   └── package.json
│
├── data/
├── docs/
├── models/
├── notebooks/
├── tests/
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd INVENTRA
```

### 2. Set up the Python environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install backend dependencies:

```bash
pip install -r requirements.txt
```

### 3. Start the backend

From the project root:

```bash
python -m uvicorn backend.main:app --reload
```

Backend API:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 4. Start the frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend:

`http://localhost:5173`

## Dataset Workflow

1. Upload an Excel or CSV transaction dataset.
2. Validate the required columns and clean the records.
3. Preview dataset statistics.
4. Activate the processed dataset.
5. Select products for forecasting.
6. Retrain the forecasting model.
7. Generate a 30-day demand forecast.
8. Recalculate inventory recommendations.

The application preserves existing inventory inputs for matching products and requires missing stock and lead-time information rather than inventing values.

## Project Objective

The objective of INVENTRA is to demonstrate how machine learning and data-driven analytics can support inventory planning, demand prediction, stock monitoring, and replenishment decisions.

## Future Scope

- Support for completely unrelated product catalogues.
- Advanced forecasting model comparisons.
- Automated supplier integration.
- Cloud deployment and database integration.
- More comprehensive model evaluation and monitoring.

## Author

**Eeshan Bhattacharya**

GitHub: https://github.com/eeshan-007
## Application Screenshots

### 1. Dashboard
![INVENTRA Dashboard](docs/screenshots/dashboard.jpeg)

### 2. Inventory Management
![Inventory Management](docs/screenshots/inventory_management.jpeg)

### 3. Demand Forecast
![Demand Forecast](docs/screenshots/demand_forecast.jpeg)

### 4. Stock Alerts
![Stock Alerts](docs/screenshots/stock_alerts.jpeg)

### 5. Analytics
![Analytics](docs/screenshots/analytics.jpeg)

### 6. Settings
![Settings](docs/screenshots/settings.jpeg)