from fastapi import FastAPI
import joblib

app= FastAPI()
issues=[]

# @app.get("/")
# def home():
#     return{"message":"FastAPI is working"}

# @app.get("/issues")
# def get_issues():
#     return issues

# @app.post("/issues")
# def create_issue(title:str,description:str):
#     issue={
#         "title":title,
#         "description": description
#     }
#     issues.append(issue)
#     return{"message": "Issue Created","issue":issue}

model = joblib.load("Model/issue_model.pkl")
vectorizer = joblib.load("Model/vectorizer.pkl")

@app.get("/")
def home():
    return ("message:" "AI Issue tracker is running")

@app.post("/predict")
def Predict_issue(text:str):
    text_vector=  vectorizer.transform([text])
    prediction = model.predict(text_vector)
    probabilities = model.predict_proba(text_vector)
    classes = model.classes_
    result={}
    for label ,prob in zip(classes,probabilities[0]):
        result[label]= float(prob)

        return {
            "prediction": prediction[0],
            "probabilities": result
        }
            
        




    return {"issue_type": prediction[0]}

