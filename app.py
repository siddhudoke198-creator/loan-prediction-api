from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()
model = joblib.load("loan.joblib")

class Loan(BaseModel):
    Gender: str
    Married: str
    Dependents: str
    Education: str
    Self_Employed: str
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float
    Credit_History: float
    Property_Area: str



@app.post("/predict")
def predict(data: Loan):
    prediction = model.predict(pd.DataFrame([data.model_dump()]))[0]
    return {
        "prediction": int(prediction),
        "result": "APPROVED" if prediction == 1 else "NoT APPROVED"
    }