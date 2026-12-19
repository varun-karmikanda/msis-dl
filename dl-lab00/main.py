from src.data import get_data, split_data
from src.train import train
from src.evaluate import evaluate_model

if __name__ == "__main__":
    dataset = get_data()
    
    data = dataset.drop(columns=dataset.columns[0])
    
    X = data[[data.columns[0]]]
    y = data[[data.columns[1]]]
    
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
    
    linear_model = train(X_train, y_train)
    metrics = evaluate_model(linear_model, X_test, y_test)
    print(metrics)