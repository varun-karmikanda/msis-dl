from src.data import get_data
from src.train import split_data

if __name__ == "__main__":
    dataset = get_data()
    
    data = dataset.drop(columns=dataset.columns[0])
    # print(data.head())
    
    X = data[[data.columns[0]]]
    y = data[[data.columns[1]]]
    
    # print(X.head())
    # print(y.head())
    
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
    