from src.model import build_model
from src.utils import save_model, load_model

def train(X_train, y_train, regressor=None, re_train=False):
    model = load_model(re_train)
    if model is not None:
        return model
    
    model = build_model(regressor)
    model.fit(X_train, y_train)
    
    save_model(model)
    return model