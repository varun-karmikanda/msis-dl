from src.model import build_model
from src.utils import save_model, load_model

def train(X_train, y_train, re_train=False):
    load_model(re_train)
    
    model = build_model()
    model.fit(X_train, y_train)
    
    save_model(model)
    return model