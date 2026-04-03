# Resume Screening ML Project

An end-to-end Machine Learning project that classifies resumes into job categories using Natural Language Processing (NLP).

---

## Features

* Resume classification into 24 job categories
* Text preprocessing and cleaning
* TF-IDF feature extraction
* Machine Learning model (Logistic Regression)
* Top-3 job predictions with probabilities
* Model saving using pickle (.pkl)

---

## Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* NLP (TF-IDF)
* Joblib
* Matplotlib, Seaborn

---

## Project Structure

```
Resume-Screening/
│
├── data/
│   └── resumes_clean.csv
│
├── models/
│   ├── model.pkl
│   └── tfidf.pkl
│
├── src/
│   ├── train.py
│   └── predict.py
│
├── preprocessing/
│   └── clean_data.py
│
└── README.md
```

---

## How It Works

1. Clean resume text
2. Convert text → numerical vectors using TF-IDF
3. Train classification model
4. Predict job category from new resume
5. Output top-3 predictions with confidence scores

---

## Model Performance

* Accuracy: ~64%
* Multi-class classification (24 categories)
* Handles real-world resume data

---

## Challenges Faced

* Class imbalance (some categories had very few samples)
* Overlapping skills across job roles
* Low confidence predictions due to many classes

---

## Future Improvements

* Use BERT / Transformer models for better understanding
* Reduce class imbalance
* Build a web app (Streamlit)
* Add resume upload (PDF)

---

##  Author

Built by Tharun Dubbaka

---

##  Why This Project?

This project demonstrates:

* End-to-end ML pipeline
* NLP techniques
* Real-world problem solving
* Model evaluation & improvement

---

## Status

- Completed baseline model
-  Working on UI + deployment
