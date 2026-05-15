import pandas as pd
import numpy as np
import os
import shutil
import zipfile
import subprocess
from pathlib import Path

# --- Configuration ---
WORKING_DIR = Path(".")
RUNSAMPLES_FILE = WORKING_DIR / "runsamples.csv"
LOOKUP_TEMPLATE_FILE = WORKING_DIR / "lookup5_table_Xonly.csv"
CELLNUMBER_ZIP = WORKING_DIR / "standard_cellnumber_templates.zip"
SIM_SCRIPT = WORKING_DIR / "tumor_growth_simulation_latest.py"
NUM_RUNS_PER_TUMOR = 5
SUMMARY_OUTPUT = WORKING_DIR / "simulation_summary_all_tumors_AML_HP_prob.csv"

# --- Step 1: Unzip standard cellnumber templates ---
with zipfile.ZipFile(CELLNUMBER_ZIP, 'r') as zip_ref:
    zip_ref.extractall(WORKING_DIR)

# --- Step 2: Load inputs ---
runsamples_df = pd.read_csv(RUNSAMPLES_FILE, header=None)
lookup_template = pd.read_csv(LOOKUP_TEMPLATE_FILE)

tumor_names = runsamples_df.iloc[2, 1:].dropna().values
mitotic_ages = runsamples_df.iloc[0, 1:].dropna().astype(float).values
cpg_values = runsamples_df.iloc[4:, 1:].replace(["NA", "", " "], np.nan).astype(float).values
cpg_ids = runsamples_df.iloc[4:, 0].values

summary_rows = []

# --- Step 3: Filter valid template files ---
template_files = list(WORKING_DIR.glob("cellnumber_*.csv"))
template_ages = []
valid_templates = []

for f in template_files:
    parts = f.stem.split("_")
    if len(parts) == 2 and parts[1].isdigit():
        template_ages.append(int(parts[1]))
        valid_templates.append(f)

# --- Step 4: Run simulations ---
for i, tumor in enumerate(tumor_names):
    age = mitotic_ages[i]
    if len(template_ages) == 0:
        print("No valid templates found!")
        break

    closest_age = min(template_ages, key=lambda x: abs(x - age))
    closest_template = next(f for f in valid_templates if f.stem.endswith(str(closest_age)))

    # Copy selected template
    shutil.copy(closest_template, WORKING_DIR / "cellnumber_table.csv")

    # Build tumor-specific lookup table with new initialization logic
    tumor_cpg_vals = cpg_values[:, i]

    array1 = []
    for val in tumor_cpg_vals:
        if np.isnan(val):
            array1.append(np.random.randint(0, 2))
        elif val < 0.4:
            array1.append(0)
        elif val > 0.6:
            array1.append(1)
        else:
            array1.append(1 if np.random.rand() < val else 0)

    lookup_df = lookup_template.copy()
    lookup_df["array1"] = array1
    lookup_df.to_csv(WORKING_DIR / "lookup5_table_Xonly.csv", index=False)

    # Run sim 5x
    for run in range(1, NUM_RUNS_PER_TUMOR + 1):
        out_file = WORKING_DIR / "sumlineage_arrays.csv"
        if out_file.exists():
            out_file.unlink()

        print(f"Running simulation for {tumor}, Run {run}")
        subprocess.run(["python", SIM_SCRIPT.name], cwd=WORKING_DIR)

        if out_file.exists():
            result_df = pd.read_csv(out_file)
            result_row = result_df.iloc[-1].copy()
            result_row["Tumor"] = tumor
            result_row["Run"] = run
            summary_rows.append(result_row)

            # ✅ Append result to disk after every run
            pd.DataFrame([result_row]).to_csv(
                SUMMARY_OUTPUT,
                mode="a",
                header=not SUMMARY_OUTPUT.exists(),
                index=False
            )

print(f"\n✅ Simulations complete. Results saved to: {SUMMARY_OUTPUT}")
