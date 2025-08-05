# Accident Injury Risk Classification

End-to-end pipeline for predicting injury risk from accident data.

## Structure

- `notebooks/` — EDA and modeling walkthroughs
- `src/`       — data loading, model pipeline, evaluation  
- `tests/`     — unit tests for loader and model  
- `accidents.csv` — raw data

## Quickstart

1. `pip install -r requirements.txt`  
2. `pytest`  
3. Launch `notebooks/0_eda.ipynb` then `1_modeling.ipynb`

## What’s inside

- **EDA**: pivot tables and bar charts of accident counts and severity by weather/traffic  
- **Modeling**: Naive Bayes and kNN pipelines with `GridSearchCV` (ROC-AUC)  
- **Evaluation**: ROC curves and confusion matrices  
- **Tests**: ensure no missing features & correct prediction shapes
