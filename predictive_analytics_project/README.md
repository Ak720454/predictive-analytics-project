# Predictive Analytics Using Historical Data

A complete academic project that forecasts future monthly sales using Linear Regression, time trend, and yearly seasonal features.

## Structure
```text
predictive_analytics_project/
├── app.py
├── requirements.txt
├── README.md
├── data/historical_sales.csv
├── src/train_model.py
├── models/
└── outputs/
```

## Run
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Do not use the VS Code Code Runner button for Streamlit.

## Dataset
72 monthly observations from January 2020 to December 2025 with Date, Sales, and Orders. The included dataset is synthetic for academic demonstration.

## Method
The model uses TimeIndex, MonthSin and MonthCos. The first 80% of observations are used for training and the final 20% for chronological testing.

## Evaluation
MAE, RMSE and R² are displayed in the dashboard.
