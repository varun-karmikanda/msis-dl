from src.model import build_model
import pickle
from pathlib import Path

def train(X_train, y_train):
    PATH = Path(__file__).resolve().parent.parent
    MODEL_PATH = PATH / "models" / "model.pkl"
    model = build_model()
    model.fit(X_train, y_train)
    
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    return model