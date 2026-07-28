# Task 18 – Admin Console & Review Queue

## Overview

This project implements **Recommendation Explainability** for PlaceMux. It generates clear, human-readable explanations for recommendation decisions based on match scores and recommendation status. The solution includes preprocessing, explainability generation, model training, evaluation, and an end-to-end demo.

---

## Features

- Recommendation data preprocessing
- Explainable recommendation generation
- Plain-English decision explanations
- Random Forest baseline model
- Model evaluation
- End-to-end explainability demo

---

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

---

## Dataset

The dataset contains:

- Student ID
- Student Name
- Skills
- Job Role
- Match Score
- Recommendation Status

---

## Workflow

```
Recommendation Data
        │
        ▼
Preprocessing
        │
        ▼
Explainability Engine
        │
        ▼
Model Training
        │
        ▼
Evaluation
        │
        ▼
Prediction & Explanation
```

---

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- False Positive Rate

---

## Run

```bash
pip install -r requirements.txt

python src/preprocess.py
python src/explainability.py
python src/train.py
python src/evaluate.py
python app.py
```

---

## Outputs

- models/model.pkl
- models/label_encoder.pkl
- outputs/explainable_recommendations.csv

---

## Project Status

- Explainability implemented
- Recommendation explanations generated
- Model trained
- Model evaluated
- End-to-end demo completed

---

## Author

**Amar Jaiswal**