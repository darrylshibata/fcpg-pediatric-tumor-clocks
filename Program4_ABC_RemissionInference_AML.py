import numpy as np
import pandas as pd
import csv
import random
import pickle
import os
import argparse

def simulate_relapse(initial_array1_list, lookup_table_file, latency=0.0, total_divisions=35, M=1.0, final_target=16384):
    with open(lookup_table_file, 'r') as file:
        reader = csv.reader(file)
        next(reader)
        row = next(reader)
        p0_1 = np.array([float(row[2])])
        p1_0 = np.array([float(row[3])])

    n1 = int(total_divisions * latency)
    n2 = total_divisions - n1
    n1M = int(n1 * M)

    # LATENCY PHASE (1 cell, flipping only)
    latency_cells = list(initial_array1_list)
    for _ in range(n1M):
        new_cells = []
        for array1 in latency_cells:
            new_array1 = np.copy(array1)
            rand0to1 = np.random.rand(len(array1))
            rand1to0 = np.random.rand(len(array1))
            new_array1[(new_array1 == 0) & (rand0to1 < p0_1)] = 2
            new_array1[(new_array1 == 1) & (rand1to0 < p1_0)] = 0
            new_array1[new_array1 == 2] = 1
            new_cells.append(new_array1)
        latency_cells = new_cells

    mother_cells = latency_cells

    # GROWTH PHASE
    exp_growth_rounds = 0
    growth_rounds = n2
    stochastic_rounds = max(0, growth_rounds - exp_growth_rounds)

    # Step 1: first 3 rounds of strict exponential doubling
    for _ in range(min(exp_growth_rounds, growth_rounds)):
        daughter_cells = []
        for array1 in mother_cells:
            for _ in range(2):  # always 2 daughters
                new_array1 = np.copy(array1)
                rand0to1 = np.random.rand(len(array1))
                rand1to0 = np.random.rand(len(array1))
                new_array1[(new_array1 == 0) & (rand0to1 < p0_1)] = 2
                new_array1[(new_array1 == 1) & (rand1to0 < p1_0)] = 0
                new_array1[new_array1 == 2] = 1
                daughter_cells.append(new_array1)
        mother_cells = daughter_cells

    # Step 2: stochastic expansion
    if stochastic_rounds > 0:
        start_size = len(mother_cells)
        X = (final_target / start_size) ** (1 / stochastic_rounds)
        prob_two_daughters = X - 1

        for _ in range(stochastic_rounds):
            daughter_cells = []
            for array1 in mother_cells:
                # Always one daughter
                for _ in range(1):
                    new_array1 = np.copy(array1)
                    rand0to1 = np.random.rand(len(array1))
                    rand1to0 = np.random.rand(len(array1))
                    new_array1[(new_array1 == 0) & (rand0to1 < p0_1)] = 2
                    new_array1[(new_array1 == 1) & (rand1to0 < p1_0)] = 0
                    new_array1[new_array1 == 2] = 1
                    daughter_cells.append(new_array1)

                # Optional second daughter
                if np.random.rand() < prob_two_daughters:
                    new_array1 = np.copy(array1)
                    rand0to1 = np.random.rand(len(array1))
                    rand1to0 = np.random.rand(len(array1))
                    new_array1[(new_array1 == 0) & (rand0to1 < p0_1)] = 2
                    new_array1[(new_array1 == 1) & (rand1to0 < p1_0)] = 0
                    new_array1[new_array1 == 2] = 1
                    daughter_cells.append(new_array1)

            mother_cells = daughter_cells

    return mother_cells

def compute_abc_distance(sim_methylation, target_beta):
    sim_means = np.nanmean(sim_methylation, axis=0)
    average_drift = np.nanmean(np.abs(sim_means - 0.5))
    average_methylation = np.nanmean(sim_means)
    target_drift = np.abs(target_beta - 0.5)
    sim_drift = np.abs(sim_means - 0.5)
    drift_error = np.linalg.norm(sim_drift - target_drift)
    mask = ~np.isnan(sim_means) & ~np.isnan(target_beta)
    pearson_r = np.corrcoef(sim_means[mask], target_beta[mask])[0, 1] if np.any(mask) else np.nan
    return average_drift, drift_error, pearson_r, average_methylation, sim_means

def safe_append_to_csv(output_file, lock_file, rows):
    with open(output_file, "a", newline='') as f:
        writer = csv.writer(f)
        writer.writerows(rows)

def calculate_flip_percentages(sim_dx, sim_rel):
    flips = {}
    valid = ~np.isnan(sim_dx) & ~np.isnan(sim_rel)
    total = np.sum(valid)
    if total == 0:
        for high, low in [(0.9, 0.1), (0.8, 0.2), (0.7, 0.3), (0.6, 0.4)]:
            flips[f"Flip_Pct_{high}_{low}"] = np.nan
        return flips
    for high, low in [(0.9, 0.1), (0.8, 0.2), (0.7, 0.3), (0.6, 0.4)]:
        flip_mask = ((sim_dx >= high) & (sim_rel <= low)) | ((sim_dx <= low) & (sim_rel >= high))
        flip_count = np.sum(flip_mask & valid)
        flips[f"Flip_Pct_{high}_{low}"] = 100.0 * flip_count / total
    return flips

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--matrix_pkl', required=True)
    parser.add_argument('--input_csv', required=True)
    parser.add_argument('--lookup_table', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--end', type=int, required=True)
    parser.add_argument('--cpu_id', type=int, required=True)
    args = parser.parse_args()

    with open(args.matrix_pkl, 'rb') as f:
        methylation_matrix = pickle.load(f)
    methylation_matrix = (methylation_matrix >= 0.5).astype(np.int8)
    sim_primary_matrix = methylation_matrix.T

    data_df = pd.read_csv(args.input_csv, index_col=0, sep=None, engine="python", na_values=["", " ", "NA"])
    target_primary = data_df.iloc[:, 0].values
    target_relapse = data_df.iloc[:, 1].values

    os.makedirs(args.output_dir, exist_ok=True)
    summary_file = os.path.join(args.output_dir, "abc_summary.csv")
    lock_file = summary_file + ".lock"

    if not os.path.exists(summary_file):
        with open(summary_file, "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "RemissionSize", "RemissionDivisions", "FinalPopSize",
                "AverageDrift", "DriftError", "PearsonR_simR_dataR", "Bucket",
                "AverageMethylation", "Pearson_Primary_vs_RealPrimary", "Pearson_simP_simR",
                "LineageIndices", "Flip_Pct_0.9_0.1", "Flip_Pct_0.8_0.2",
                "Flip_Pct_0.7_0.3", "Flip_Pct_0.6_0.4", "Latency", "M",
            ])

    sim_primary_mean = np.nanmean(sim_primary_matrix, axis=0)
    mask = ~np.isnan(sim_primary_mean) & ~np.isnan(target_primary)
    pearson_primary_vs_real = np.corrcoef(sim_primary_mean[mask], target_primary[mask])[0, 1] if np.any(mask) else np.nan

    results = []
    remission_sizes = [16]
    efs_df = pd.read_csv("EFS.csv")
    cancer_name = os.path.splitext(os.path.basename(args.input_csv))[0]
    fixed_n = int(dict(zip(efs_df["Cancer"], efs_df["EFS time (days)"]))[cancer_name])
    division_choices = [fixed_n]
    latency_interval = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.825, 0.85, 0.875, 0.9, 0.925, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]
    M_values = [0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    for i in range(args.start, args.end + 1):
        try:
            num_cells = random.choice(remission_sizes)
            sampled_indices = random.sample(range(sim_primary_matrix.shape[0]), num_cells)
            sampled_cells = [sim_primary_matrix[j] for j in sampled_indices]
            remission_divisions = random.choice(division_choices)
            latency = random.choice(latency_interval)

            M = random.choice(M_values)
            relapse_population = simulate_relapse(
                sampled_cells,
                args.lookup_table,
                latency=latency,
                total_divisions=remission_divisions,
                M=M,
                final_target=16384
            )

            avg_drift, drift_error, pearson_r, avg_methyl, sim_relapse_mean = compute_abc_distance(relapse_population, target_relapse)
            mask = ~np.isnan(sim_primary_mean) & ~np.isnan(sim_relapse_mean)
            pearson_primary_vs_relapse = np.corrcoef(sim_primary_mean[mask], sim_relapse_mean[mask])[0, 1] if np.any(mask) else np.nan
            sim_dx = np.nanmean(np.stack(sampled_cells), axis=0)
            flip_data = calculate_flip_percentages(sim_dx, sim_relapse_mean)
            lineage_str = ",".join(map(str, sampled_indices))

            results.append((
                num_cells, remission_divisions, len(relapse_population),
                avg_drift, drift_error, pearson_r, "1.0",
                avg_methyl, pearson_primary_vs_real, pearson_primary_vs_relapse,
                lineage_str,
                flip_data["Flip_Pct_0.9_0.1"],
                flip_data["Flip_Pct_0.8_0.2"],
                flip_data["Flip_Pct_0.7_0.3"],
                flip_data["Flip_Pct_0.6_0.4"],
                latency,
                M,
            ))

            if i % 100 == 0 or i == args.end:
                safe_append_to_csv(summary_file, lock_file, results)
                results = []

        except Exception as e:
            print(f"[CPU {args.cpu_id} ERROR] Simulation {i} failed: {e}")

    print(f"[CPU {args.cpu_id}] Simulations {args.start}-{args.end} complete.")

if __name__ == "__main__":
    main()
