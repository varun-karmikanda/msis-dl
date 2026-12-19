from src.model import build_model
import pickle
from configs.config import MODEL_PATH

def train(X_train, y_train):
    model = build_model()
    model.fit(X_train, y_train)
    
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    return model