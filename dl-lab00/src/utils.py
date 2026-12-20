from configs.config import MODEL_PATH
import pickle
from pathlib import Path

def load_model(re_train):
    if Path(MODEL_PATH).exists() and not re_train:
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)

def save_model(model):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)