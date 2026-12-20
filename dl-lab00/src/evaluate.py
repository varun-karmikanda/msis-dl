import numpy as np
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from configs.config import METRICS_PATH
import json

def evaluate_model(model, X_test, y_test, y_pred):    
    
    metrics = {
        "mse": mean_squared_error(y_test, y_pred),
        "rmse": float((np.sqrt(mean_squared_error(y_test, y_pred)))),
        "mae": mean_absolute_error(y_test, y_pred),
        "r2": r2_score(y_test, y_pred)
    }
    
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)