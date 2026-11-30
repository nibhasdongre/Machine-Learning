import time
import numpy as np
from sklearn.linear_model import LinearRegression, SGDRegressor
from setup_data import load_and_split_data, evaluate_model

from multiple_linear_regression import MultipleLinearRegression
from batch_gradient_descent import BatchGradientDescent
from stochastic_gradient_descent import StochasticGradientDescent
from mini_batch_gradient_descent import MiniBatchGradientDescent


def run_benchmark():
    # 1. Load and scale data once so every model sees the exact same split
    X_Tr, X_Te, Y_Tr, Y_Te = load_and_split_data()

    # 2. Define all models to compare in a dictionary
    models = {
        "Custom OLS (Closed-Form)": MultipleLinearRegression(),
        "Sklearn LinearRegression": LinearRegression(),
        "Custom Batch GD": BatchGradientDescent(epochs=500, learning_rate=0.05),
        "Custom Mini-Batch GD": MiniBatchGradientDescent(epochs=50, learning_rate=0.01, batch_size=64),
        "Custom Stochastic GD": StochasticGradientDescent(epochs=30, learning_rate=0.0001),
        "Sklearn SGDRegressor": SGDRegressor(max_iter=1000, eta0=0.001, random_state=88),
    }

    results = []

    # 3. Train, time, and evaluate every model uniformly
    for name, model in models.items():
        start_time = time.perf_counter()

        # Pass 1D Y to sklearn models, 2D Y to custom models (if not reshaped internally)
        if "Sklearn" in name:
            model.fit(X_Tr, Y_Tr.ravel())
            Y_Pred = model.predict(X_Te)
        else:
            model.fit(X_Tr, Y_Tr.reshape(-1, 1))
            Y_Pred = model.predict(X_Te).ravel()

        elapsed_time = time.perf_counter() - start_time
        mse, r2 = evaluate_model(Y_Te, Y_Pred)

        results.append((name, mse, r2, elapsed_time))

    # 4. Print a clean, aligned comparison table
    print("\n" + "=" * 72)
    print(f"{'Model Name':<28} | {'MSE':<10} | {'R2 Score':<10} | {'Time (s)':<10}")
    print("=" * 72)
    for name, mse, r2, elapsed in results:
        print(f"{name:<28} | {mse:<10.4f} | {r2:<10.4f} | {elapsed:<10.4f}")
    print("=" * 72)


if __name__ == "__main__":
    run_benchmark()
