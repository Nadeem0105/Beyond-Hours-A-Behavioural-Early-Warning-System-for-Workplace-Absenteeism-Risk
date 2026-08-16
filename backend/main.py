from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI(title="Beyond Hours API")

# Allow requests from our Next.js frontend (which will run on port 3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model on startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')
try:
    model_pipeline = joblib.load(MODEL_PATH)
except Exception as e:
    model_pipeline = None
    print(f"Error loading model: {e}")

# Define the expected input schema
class EmployeeData(BaseModel):
    Reason_Group: str
    Month_of_absence: str
    Day_of_the_week: str
    Seasons: str
    Disciplinary_failure: str
    Education: str
    Social_drinker: str
    Social_smoker: str
    Transportation_expense: float
    Distance_from_Residence_to_Work: float
    Service_time: float
    Age: float
    Work_load_Average_day: float
    Hit_target: float
    Weight: float
    Height: float
    Body_mass_index: float

@app.get("/")
def read_root():
    return {"message": "Beyond Hours ML API is running"}

@app.post("/predict")
def predict_risk(data: EmployeeData):
    if model_pipeline is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")
    
    # Convert Pydantic object to Pandas DataFrame matching the model's expected features
    input_dict = data.dict()
    # Fix the naming for pandas dataframe to exactly match the training data
    input_dict['Month of absence'] = input_dict.pop('Month_of_absence')
    input_dict['Day of the week'] = input_dict.pop('Day_of_the_week')
    input_dict['Disciplinary failure'] = input_dict.pop('Disciplinary_failure')
    input_dict['Social drinker'] = input_dict.pop('Social_drinker')
    input_dict['Social smoker'] = input_dict.pop('Social_smoker')
    input_dict['Transportation expense'] = input_dict.pop('Transportation_expense')
    input_dict['Distance from Residence to Work'] = input_dict.pop('Distance_from_Residence_to_Work')
    input_dict['Service time'] = input_dict.pop('Service_time')
    input_dict['Work_load_Average_day'] = input_dict.pop('Work_load_Average_day')
    input_dict['Hit target'] = input_dict.pop('Hit_target')
    input_dict['Body mass index'] = input_dict.pop('Body_mass_index')

    df_input = pd.DataFrame([input_dict])
    
    try:
        prediction = model_pipeline.predict(df_input)
        risk_tier = prediction[0]
        return {"risk_tier": risk_tier}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
