from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

def get_data(file_name="income_data.csv"):
    PROJECT_PATH = Path(__file__).resolve().parent.parent
    DATA_FILE_PATH = PROJECT_PATH / "data" / file_name

    data = pd.read_csv(DATA_FILE_PATH)
    return data


def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)