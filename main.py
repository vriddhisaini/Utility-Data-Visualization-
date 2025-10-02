import warnings
from sklearn.exceptions import InconsistentVersionWarning
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib
import os

# Load models
active_model = joblib.load("active_model.pkl")
reactive_model = joblib.load("reactive_model.pkl")

# Input schema
class Features(BaseModel):
    Voltage: float
    Global_intensity: float
    Sub_metering_1: float
    Sub_metering_2: float
    Sub_metering_3: float
    actual_value: float = None  # Optional

# Initialize FastAPI
app = FastAPI()
TEMP_DIR = "temp_plots"
os.makedirs(TEMP_DIR, exist_ok=True)

@app.get("/")
def home():
    return {"message": "Energy Prediction API is running"}

@app.post("/predict/{mode}")
def predict(mode: str, data: Features):
    X = [[
        data.Voltage,
        data.Global_intensity,
        data.Sub_metering_1,
        data.Sub_metering_2,
        data.Sub_metering_3
    ]]

    if mode == "active":
        prediction = active_model.predict(X)[0]
        prediction_type = "Global Active Power"
    elif mode == "reactive":
        prediction = reactive_model.predict(X)[0]
        prediction_type = "Global Reactive Power"
    else:
        return {"error": "Invalid mode. Use 'active' or 'reactive'."}

    # --- Plot 1: Input vs Prediction ---
    labels = ['Voltage', 'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
    values = [data.Voltage, data.Global_intensity, data.Sub_metering_1, data.Sub_metering_2, data.Sub_metering_3]

    plt.figure(figsize=(8,5))
    plt.bar(labels, values, alpha=0.7, label="Input")
    plt.axhline(y=prediction, color='r', linestyle='--', label=f"Prediction ({prediction_type})")
    plt.ylabel("kW / Units")
    plt.title(f"Input vs Prediction - {prediction_type}")
    plt.legend()
    plot1_filename = os.path.join(TEMP_DIR, f"{mode}_input_vs_pred.png")
    plt.savefig(plot1_filename)
    plt.close()

    response = {
        "prediction_type": prediction_type,
        "prediction_value": f"{prediction:.3f} kW",
        "plot_input_vs_prediction": f"http://127.0.0.1:8000/plot/input_vs_pred/{mode}"
    }

    # --- Plot 2: Prediction vs Actual (optional) ---
    if data.actual_value is not None:
        plt.figure(figsize=(5,5))
        plt.bar(['Predicted', 'Actual'], [prediction, data.actual_value], color=['red','green'], alpha=0.7)
        plt.ylabel("kW")
        plt.title(f"Prediction vs Actual - {prediction_type}")
        plot2_filename = os.path.join(TEMP_DIR, f"{mode}_pred_vs_actual.png")
        plt.savefig(plot2_filename)
        plt.close()
        response["plot_prediction_vs_actual"] = f"http://127.0.0.1:8000/plot/pred_vs_actual/{mode}"
        response["actual_value"] = f"{data.actual_value:.3f} kW"
        response["difference"] = f"{abs(prediction - data.actual_value):.3f} kW"

    return response

# Serve plots
@app.get("/plot/input_vs_pred/{mode}")
def get_plot_input_vs_pred(mode: str):
    filename = os.path.join(TEMP_DIR, f"{mode}_input_vs_pred.png")
    if os.path.exists(filename):
        return FileResponse(filename)
    else:
        return {"error": "Plot not found"}

@app.get("/plot/pred_vs_actual/{mode}")
def get_plot_pred_vs_actual(mode: str):
    filename = os.path.join(TEMP_DIR, f"{mode}_pred_vs_actual.png")
    if os.path.exists(filename):
        return FileResponse(filename)
    else:
        return {"error": "Plot not found"}
