import pandas as pd
import numpy as np

# Load input CSV (replace with your actual file path)
file_path = "GSE190931_forMarkov7-25fCpGsite_est_DRIFT.csv"
df = pd.read_csv(file_path, header=None)

# Extract mitotic ages (row 0, columns 1+)
t_values = df.iloc[0, 1:].astype(float).values

# Extract CpG IDs (column 0, row 3+)
cpg_ids = df.iloc[3:, 0].values

# Extract drift matrix (rows 3+, columns 1+)
drift_matrix = df.iloc[3:, 1:].astype(float).values

# Define ε grid: 0.0001 to 0.01, step 0.0001
epsilon_grid = np.arange(0.0001, 0.0101, 0.0001)

# Store results
results = []

# For each CpG site
for cpg_id, drift_values in zip(cpg_ids, drift_matrix):
    # Filter to valid values (exclude NA)
    valid_mask = ~np.isnan(drift_values) & ~np.isnan(t_values)
    if valid_mask.sum() < 3:
        continue  # Skip CpGs with too few valid samples

    t_valid = t_values[valid_mask]
    drift_valid = drift_values[valid_mask]

    best_epsilon = None
    best_mse = np.inf

    # Fit ε by minimizing mean squared error
    for epsilon in epsilon_grid:
        predicted_drift = 0.5 * (1 - 2 * epsilon) ** t_valid
        mse = np.mean((drift_valid - predicted_drift) ** 2)
        if mse < best_mse:
            best_mse = mse
            best_epsilon = epsilon

    results.append((cpg_id, best_epsilon, best_mse))

# Save results to CSV
results_df = pd.DataFrame(results, columns=["CpG_ID", "Best_Epsilon", "MSE"])
results_df.to_csv("CpG_Epsilon_Estimates.csv", index=False)
