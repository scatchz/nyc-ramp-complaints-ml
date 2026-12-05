# Predicting temporary repair feasibility for NYC pedestrian ramp complaints

When a broken pedestrian ramp is reported in New York City, the Department of Transportation (DOT) decides whether it can be fixed quickly with a temporary repair or has to wait for full reconstruction. This project predicts that decision (Yes / No) using only information available when the complaint is received.

**Streamlit app**: https://nyc-ramp-complaints.streamlit.app/

## Dataset

- **Name:** Pedestrian Ramp Complaints, NYC Department of Transportation
- **Source:** NYC Open Data, https://data.cityofnewyork.us/Transportation/Pedestrian-Ramp-Complaints/jagj-gttd
- **Download:** https://data.cityofnewyork.us/api/views/jagj-gttd/rows.csv?accessType=DOWNLOAD
- **Version used:** downloaded on 3 December 2026, 6,643 rows and 15 columns (complaints from September 2018 to November 2026)
- **Licence:** NYC Open Data Terms of Use (no specific licence is named on the dataset page)

## Project structure

```
├── data/
│   ├── Pedestrian_Ramp_Complaints_20261204.csv   raw data
│   └── clean_ramp_complaints.csv                 cleaned data (created by the notebook)
├── app.ipynb                EDA, data preparation, modelling and evaluation
├── streamlit_app.py                                        Streamlit app
├── model.pkl                                     final trained model (created by the notebook)
├── requirements.txt
├── LICENSE
└── README.md
```

## Setup

Requires Python 3.15.

1. Clone the repository:
   ```
   git clone https://github.com/scatchz/nyc-ramp-complaints-ml.git
   cd nyc-ramp-complaints-ml
   ```
2. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate          (Windows)
   source venv/bin/activate       (Mac / Linux)
   ```
3. Install the packages:
   ```
   pip install -r requirements.txt
   ```

## How to run

**Notebook:** open `app.ipynb` in Jupyter or VS Code and run all cells (about 5 minutes, mostly the grid search). It creates `model.pkl` and `data/clean_ramp_complaints.csv`.

**Streamlit app:**
```
streamlit run streamlit_app.py
```
The app opens at http://localhost:8501 and has five pages:

- **Data exploration:** charts of the complaints with a borough filter
- **Preprocessing:** cleaning steps, removed columns, new features and the data split
- **Model training:** train a model with your own preprocessing choices and hyperparameters
- **Evaluation:** the final model on the test set (metrics, confusion matrix, ROC curve, feature importance)
- **Prediction:** enter a new complaint and get a prediction

**Docker:**

The app can also run in a Docker container, with the same Python and package versions as above:

```
docker build -t nyc-ramp-app .
docker run -p 8501:8501 nyc-ramp-app
```

Then open http://localhost:8501 in the browser.

## Method

- Cleaning: removed rows without an outcome, duplicates and contradicting records, fixed invalid values, and removed leakage columns that are only filled in after the decision
- Feature engineering: complaint source, number of corners in the complaint, earlier complaints at the corner, date features, street type flags
- Train / test split by complaint (80 / 20), so corners from the same complaint are never in both sets; 5-fold grouped cross-validation on the training set for validation
- Models: Logistic Regression, Decision Tree, Random Forest and Gradient Boosting, tuned with GridSearchCV (ROC-AUC)

## Results (test set)

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Baseline (most frequent class) | 0.499 | 0.000 | 0.500 |
| Logistic Regression | 0.669 | 0.679 | 0.716 |
| Decision Tree | 0.690 | 0.704 | 0.721 |
| **Random Forest (final model)** | **0.685** | **0.699** | **0.755** |
| Gradient Boosting | 0.687 | 0.701 | 0.752 |

The most important features are the number of corners in the complaint, the year and the complaint source. A check on 2025-2026 complaints showed that the share of feasible repairs dropped in recent years, so the model would need regular retraining if it were used in practice.

## Licence

The code in this repository is released under the MIT Licence (see `LICENSE`). The data belongs to NYC Open Data and is used under its Terms of Use.