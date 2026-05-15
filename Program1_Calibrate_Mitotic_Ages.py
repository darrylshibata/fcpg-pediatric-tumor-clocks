import pandas as pd
import numpy as np

# Load input CSV with columns: 'age' (years) and 'drift' (|β - 0.5|)
df = pd.read_csv("age_drift.4.csv")  # Adjust path if needed

# Convert clinical age at diagnosis to days (assuming 365.25 days/year)
df['diagnosis_age_days'] = df['age'] * 365.25

# Define a grid of epsilon (ε) values to test
epsilon_values = np.linspace(0.001, 0.01, 500)

# Lists to store values that pass biological constraints
valid_epsilons = []
valid_mses = []
valid_min_t = []
valid_min_start = []

# Loop through each candidate ε value
for eps in epsilon_values:
    # Step 1: Estimate mitotic age (t) from observed drift
    # Using: Drift(t) = 0.5 * (1 - 2ε)^t  ⇒  t = log(drift/0.5) / log(1 - 2ε)
    t = np.log(df['drift'] / 0.5) / np.log(1 - 2 * eps)

    # Step 2: Estimate start time of tumor growth
    # Assuming 1 division per day: start_day = diagnosis_day - t
    start_day = df['diagnosis_age_days'] - t

    # Step 3: Apply biological constraints
    if (t >= 30).all() and (start_day >= -120).all():
        # Step 4: Compute predicted drift using diagnosis age as mitotic age
        # This represents the expected drift assuming 1 division per day
        t_assumed = df['diagnosis_age_days']
        predicted_drift = 0.5 * (1 - 2 * eps) ** t_assumed

        # Step 5: Compute mean squared error between predicted and observed drift
        mse = np.mean((df['drift'] - predicted_drift) ** 2)

        # Store results for valid ε values
        valid_epsilons.append(eps)
        valid_mses.append(mse)
        valid_min_t.append(t.min())
        valid_min_start.append(start_day.min())

# Step 6: Identify best ε (with minimum MSE among biologically valid candidates)
if valid_epsilons:
    best_index = np.argmin(valid_mses)
    best_epsilon = valid_epsilons[best_index]
    best_mse = valid_mses[best_index]
    best_min_t = valid_min_t[best_index]
    best_min_start = valid_min_start[best_index]

    # Final report
    print(f"✅ Best ε (min MSE with constraints): {best_epsilon:.5f}")
    print(f"   - MSE: {best_mse:.6f}")
    print(f"   - Min mitotic age: {best_min_t:.2f} divisions")
    print(f"   - Earliest tumor start: {best_min_start:.2f} days before birth")
    print(f"   - Total tumors analyzed: {len(df)}")
else:
    print("❌ No ε values satisfied all biological constraints.")
