import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

#Load dataset
data = pd.read_csv("Model/Dataset.csv")

X= data["text"]
Y= data["label"]

#Text > numbers
vectorizer = TfidfVectorizer()
X_vectorized= vectorizer.fit_transform(X)

#Train model 
model = LogisticRegression()
model.fit(X_vectorized,Y)

#save_model
joblib.dump(model,"Model/issue_model.pkl")
joblib.dump(vectorizer,"Model/vectorizer.pkl")

print("model train successfully")


