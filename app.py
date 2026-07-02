import yfinance as yf
import pandas as pd
import numpy as np
import import_ipynb
import StockDataEDA
import importlib
importlib.reload(StockDataEDA)
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
# Then re-import the class:
from StockDataEDA import StockDataEDA
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import import_ipynb
import Method
import importlib
importlib.reload(Method)
import pickle
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from Method import MyMethods
app = FastAPI()
# Then re-import the class:


# NIFTY 50 ticker on Yahoo Finance
ticker = "^NSEI"

# Download last 10 years of daily OHLCV data
nifty = yf.download("^NSEI", period="10d")
niftyBase = nifty[['Open', 'High', 'Low', 'Close', 'Volume']]
nifty = niftyBase.reset_index().copy()
nifty.columns = nifty.columns.get_level_values(0)

nifty = MyMethods.calculate_cpr(nifty)

nifty = MyMethods.calculate_camarilla_h3_l3(nifty)

nifty=MyMethods.calculate_pivot_width_relation(nifty)

nifty=MyMethods.calculate_pivot_relationship(nifty)
nifty=MyMethods.calculate_Camrilla_relationship(nifty)
nifty=MyMethods.calculate_camrilla_width_relation(nifty)
newopen=nifty["Open"].iloc[-1]
tc=nifty["TC"].iloc[-1]
bc=nifty["BC"].iloc[-1]

nifty=MyMethods.create_next_day_trend(nifty)
pivot_relation=nifty["pivot_relation"].iloc[-1]
pivot_width_relation=nifty["pivot_width_relation"].iloc[-1]
Camrilla_pivot_relation=nifty['Camrilla_pivot_relation'].iloc[-1]
camrilla_width_relation=nifty['camrilla_width_relation'].iloc[-1]
Next_Open_CPR_Relation=MyMethods.cpr_next_open_relation(tc,bc,newopen)
print(Next_Open_CPR_Relation)
# Pivot_Next_Open_Relation=nifty["pivot_relation"].iloc[-1].astype(str) + " | " +Next_Open_CPR_Relation + " | " +nifty["pivot_width_relation"].iloc[-1].astype(str),
# print(Pivot_Next_Open_Relation)


categorical_features = [
    "pivot_relation",
    "pivot_width_relation",
    "Camrilla_pivot_relation",
    "camrilla_width_relation",
    "Next_Open_CPR_Relation"
]

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("feature_encoders.pkl", "rb") as f:
    feature_encoders = pickle.load(f)

with open("target_encoder.pkl", "rb") as f:
    target_encoder = pickle.load(f)

print("Model loaded successfully!")

input_df=pd.DataFrame([{
    "pivot_relation":pivot_relation,
    "pivot_width_relation":pivot_width_relation,
    "Camrilla_pivot_relation":Camrilla_pivot_relation,
    "camrilla_width_relation":camrilla_width_relation,
    "Next_Open_CPR_Relation":Next_Open_CPR_Relation
                       }])


for col in categorical_features:
    input_df[col] =feature_encoders[col].transform(
        input_df[col].astype(str).values.ravel()
    )



def predicttrend():
    pred = model.predict(input_df)
# Convert back to original label
    pred_label = target_encoder.inverse_transform(pred)

    return("Predicted Trend:", int(pred_label[0]))
@app.get("/", response_class=HTMLResponse)
def dashboard():

    todaysTrend = predicttrend()


    html_content = f"""
    <html>
        <head>
            <title>NSE ML Dashboard</title>
            <style>
                body {{
                    font-family: Arial;
                    margin: 20px;
                }}
            </style>
        </head>
        <body>
            <h2>NSE ML Prediction Dashboard</h2>
            {todaysTrend}
        </body>
    </html>
    """

    return HTMLResponse(content=html_content)
