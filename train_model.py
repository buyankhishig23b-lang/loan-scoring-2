import pickle
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

rng = np.random.default_rng(42)
n = 2000

salary = rng.uniform(300_000, 5_000_000, n)
employed = rng.integers(0, 2, n).astype(float)
years_worked = rng.uniform(0, 30, n)

# Synthetic score: higher salary/tenure/employment → higher score
score = (
    300
    + (salary / 5_000_000) * 300
    + employed * 100
    + (years_worked / 30) * 150
    + rng.normal(0, 30, n)
)
score = np.clip(score, 0, 850)

X = np.column_stack([salary, employed, years_worked])
y = score

model = GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=42)
model.fit(X, y)

with open("loan_scoring_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved to loan_scoring_model.pkl")
print(f"Sample prediction: {model.predict([[1_500_000, 1, 5]])[0]:.1f}")
