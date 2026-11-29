import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error

df = pd.read_csv("MT1003_F26_Project_Dataset.csv")

train_df = df[df["split"] == "train"].copy()
test_df = df[df["split"] == "test"].copy()

X_train = train_df[["brightness_pct", "cpu_usage_pct"]].to_numpy(dtype=float) / 100.0
X_test = test_df[["brightness_pct", "cpu_usage_pct"]].to_numpy(dtype=float) / 100.0
y_train = train_df["battery_drain_pct_per_hour"].to_numpy(dtype=float).reshape(-1, 1)
y_test = test_df["battery_drain_pct_per_hour"].to_numpy(dtype=float).reshape(-1, 1)

# Standardize y using training targets only (prevents leakage).
y_scaler = StandardScaler()
y_train_scaled = y_scaler.fit_transform(y_train).ravel()

model = MLPRegressor(
    hidden_layer_sizes=(2,),
    activation="tanh",
    solver="sgd",
    learning_rate="constant",
    learning_rate_init=0.01,
    max_iter=5000,
    random_state=42,
    tol=1e-7,
    n_iter_no_change=500,
    momentum=0.9,
    nesterovs_momentum=True,
    batch_size=32,
    shuffle=True,
    alpha=0.0001,
    early_stopping=False
)
model.fit(X_train, y_train_scaled)

train_pred = y_scaler.inverse_transform(model.predict(X_train).reshape(-1, 1)).ravel()
test_pred = y_scaler.inverse_transform(model.predict(X_test).reshape(-1, 1)).ravel()

train_rmse = np.sqrt(mean_squared_error(y_train.ravel(), train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test.ravel(), test_pred))

print("Train rows:", len(train_df), "Test rows:", len(test_df))
print("scikit-learn:", __import__("sklearn").__version__)
print("n_iter_:", model.n_iter_)
print("loss_:", model.loss_, "(MSE on standardized target)")
print("Training RMSE (%/hr):", train_rmse)
print("Test RMSE (%/hr):", test_rmse)

plt.plot(range(1, len(model.loss_curve_) + 1), model.loss_curve_)
plt.xlabel("Iteration (epoch number)")
plt.ylabel("Training loss (MSE on standardized target, dimensionless)")
plt.title("Training Loss vs. Iterations — 2–2–1 tanh Neural Network")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("MT1003_training_loss.png", dpi=200)
plt.show()

test_results = test_df[["sample_id", "brightness_pct", "cpu_usage_pct"]].copy()
test_results["actual_y"] = y_test.ravel()
test_results["predicted_y_hat"] = test_pred
test_results["residual_error"] = test_results["actual_y"] - test_results["predicted_y_hat"]
print(test_results.head(10).round(4).to_string(index=False))
