from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

def build_model(regressor=None):
    if regressor is None:
        regressor = LinearRegression()
    
    pipeline = make_pipeline(StandardScaler(), regressor)
    return pipeline