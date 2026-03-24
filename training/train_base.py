import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Load cleaned dataset
df = pd.read_csv("C:\\Users\\dubba\\OneDrive\\Desktop\\Major projects\\Resume screening\\data\\cleaned_resumes.csv")

# Features
tfidf = TfidfVectorizer(max_features=5000,ngram_range=(1,2))
X = tfidf.fit_transform(df["Resume"])

y = df["Category"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LogisticRegression(max_iter=1000,class_weight="balanced")
model.fit(X_train, y_train)

# Evaluation
preds = model.predict(X_test)
print(classification_report(y_test, preds))

# Save model
joblib.dump(model, "C:\\Users\\dubba\\OneDrive\\Desktop\\Major projects\\Resume screening\\models\\model.pkl")
joblib.dump(tfidf, "C:\\Users\\dubba\\OneDrive\\Desktop\\Major projects\\Resume screening\\models\\tfidf.pkl")

print("Model saved!")