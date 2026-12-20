import matplotlib.pyplot as plt
from configs.config import PLOT_PATH

def visualize(X_test, y_test, y_pred):
    plt.scatter(X_test, y_test, color="skyblue", label="Actual data")
    plt.plot(X_test, y_pred, color="lightcoral", label="Regression line")
    plt.legend()
    plt.xlabel("Income")
    plt.ylabel("Happiness")
    plt.grid()
    
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(PLOT_PATH, dpi=300)
    plt.close()