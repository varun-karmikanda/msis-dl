from pathlib import Path
from src.data import load_data, split_data
from src.train import train
from src.evaluate import evaluate_model
from configs.config import DATA_PATH
from src.visualization import visualize
from sklearn.linear_model import RidgeCV, LassoCV

if __name__ == "__main__":    
    X, y = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
    
    linear_model = train(X_train, y_train, re_train=True)
    # linear_model = train(X_train, y_train, RidgeCV(alphas=[0.01, 0.1, 1, 10, 100]), re_train=True)
    # linear_model = train(X_train, y_train, LassoCV(alphas=[0.01, 0.1, 1, 10, 100]), re_train=True)
    y_pred = linear_model.predict(X_test)
    
    evaluate_model(linear_model, X_test, y_test, y_pred)    
    visualize(X_test, y_test, y_pred)