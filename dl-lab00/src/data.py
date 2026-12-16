from pathlib import Path
import pandas as pd

def get_data(file_name="income_data.csv"):
    PROJECT_PATH = Path(__file__).resolve().parent.parent
    DATA_FILE_PATH = PROJECT_PATH / "data" / file_name

    data = pd.read_csv(DATA_FILE_PATH)
    return data

