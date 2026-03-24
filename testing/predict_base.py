import joblib

# Load model + vectorizer
model = joblib.load("models/model.pkl")
tfidf = joblib.load("models/tfidf.pkl")

# Sample resume
resume_text = """
Software Engineer with strong experience in Python, Machine Learning, and Deep Learning.
Skilled in building predictive models, data preprocessing, feature engineering, and model evaluation.

Worked on projects involving Natural Language Processing (NLP), sentiment analysis, and recommendation systems.
Hands-on experience with TensorFlow, PyTorch, Scikit-learn, Pandas, NumPy, and Matplotlib.

Developed and deployed machine learning models using Flask APIs.
Experience with SQL databases, data analysis, and visualization tools.

Participated in hackathons and built end-to-end data science projects.
Strong understanding of algorithms, data structures, and software engineering principles.

Education:
Bachelor's degree in Computer Science.

Skills:
Python, Machine Learning, Deep Learning, NLP, Data Science, SQL, APIs, Git, Linux.
"""

# Transform
X = tfidf.transform([resume_text])

# Predict probabilities
probs = model.predict_proba(X)[0]

# Get top 3 predictions
top3_idx = probs.argsort()[-3:][::-1]

labels = model.classes_

print("\nTop 3 Predictions:\n")

for i in top3_idx:
    print(f"{labels[i]} → {round(probs[i]*100, 2)}%")