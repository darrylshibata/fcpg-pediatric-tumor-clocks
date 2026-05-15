
import csv
import random
import numpy as np

# --------------------------
# Load the cell number table (tumor growth plan)
# Each row: division number, desired population, and number of q, r, s outcomes
# --------------------------
def read_cellnumber_table(cellnumber_table_file):
    cellnumber_table = []
    with open(cellnumber_table_file, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            division = int(row['division'])
            desired_population = int(row['desired_population'])
            q = int(row['q'])
            r = int(row['r'])
            s = int(row['s'])
            cellnumber_table.append((division, desired_population, q, r, s))
    return cellnumber_table

# --------------------------
# Load the initial state of the first cell (from lookup table)
# Includes lineage array, binary array1, and mutation probabilities p0_1, p1_0
# --------------------------
def read_lookup_table(lookup_table_file):
    lineage_values = []
    array1_values = []
    p0_1_values = []
    p1_0_values = []
    with open(lookup_table_file, 'r') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header
        for row in reader:
            lineage_values.append(int(row[0]))
            array1_values.append(int(row[1]))
            p0_1_values.append(float(row[2]))
            p1_0_values.append(float(row[3]))
    return (lineage_values, array1_values, p0_1_values, p1_0_values)

# --------------------------
# Generate and shuffle cell fate outcomes (q: one daughter, r: two daughters, s: no daughter)
# --------------------------
def shuffle_qrs_pool(q, r, s):
    qrs_pool = ['q'] * q + ['r'] * r + ['s'] * s
    random.shuffle(qrs_pool)
    return qrs_pool

# --------------------------
# Perform cell division and mutation for one generation
# --------------------------
def cell_division(mother_cells, qrs_pool, cellnumber_table, division):
    daughter_cells = []
    for mother_cell in mother_cells:
        lineage_array = mother_cell[0]
        array1 = mother_cell[1]
        p0_1 = mother_cell[2]
        p1_0 = mother_cell[3]
        marker = qrs_pool.pop(0)

        if marker in ['q', 'r']:
            num_daughters = 1 if marker == 'q' else 2
            for i in range(num_daughters):
                daughter_lineage_array = np.copy(lineage_array)
                division_number = cellnumber_table[division][0]
                if division_number >= len(daughter_lineage_array):
                    extension = np.zeros(division_number - len(daughter_lineage_array) + 1, dtype=int)
                    daughter_lineage_array = np.concatenate((daughter_lineage_array, extension))
                daughter_lineage_array[division_number] = 1 if i == 0 else 2

                daughter_array1 = np.copy(array1)
                rand_0to1 = np.random.rand(len(daughter_array1))
                rand_1to0 = np.random.rand(len(daughter_array1))

                daughter_array1[(daughter_array1 == 0) & (rand_0to1 < p0_1)] = 2
                daughter_array1[(daughter_array1 == 1) & (rand_1to0 < p1_0)] = 0
                daughter_array1[daughter_array1 == 2] = 1

                daughter_cells.append((daughter_lineage_array, daughter_array1, p0_1, p1_0))
    return daughter_cells

# --------------------------
# Calculate average methylation levels and metrics across CpGs
# Includes: variance and 'DriftScore' (avg distance from 0.5)
# --------------------------
def calculate_and_write_average_bit_values(rows, run):
    num_bits = len(rows[0][2].split(','))
    num_cells = len(rows)
    array1_bit_sums = [0] * num_bits

    for row in rows:
        array1 = parse_bit_array(row[2])
        for i, bit in enumerate(array1):
            array1_bit_sums[i] += bit

    average_array1_bit_values = [bit_sum / num_cells for bit_sum in array1_bit_sums]
    variance = np.var(average_array1_bit_values)
    drift_score = np.mean([abs(x - 0.5) for x in average_array1_bit_values])

    with open('sumlineage_arrays.csv', 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        if run == 1:
            writer.writerow(['Run'] + [f'bit{i+1}' for i in range(len(average_array1_bit_values))] + ['Variance', 'DriftScore'])
        writer.writerow([f'Run{run}'] + [str(bit_value) for bit_value in average_array1_bit_values] + [str(variance), str(drift_score)])

# --------------------------
# Main simulation loop
# --------------------------
def main():
    num_runs = 1    # variable set from 1 to more
    last_run_lineage_arrays = None
    write_frequency = 1000 # variable to write during intervals, set to large number to not use
    write_final_lineages = False  # Set to True to write full final cell output, or False to not write

    for run in range(1, num_runs + 1):
        print(f"Start of Run {run}")

        cellnumber_table_file = 'cellnumber_table.csv'
        cellnumber_table = read_cellnumber_table(cellnumber_table_file)

        lookup_table_file = 'lookup5_table_Xonly.csv'
        lineage_values, array1_values, p0_1_values, p1_0_values = read_lookup_table(lookup_table_file)

        mother_lineage_array = np.array(lineage_values, dtype=int)
        array1 = np.array(array1_values, dtype=int)
        p0_1 = np.array(p0_1_values, dtype=float)
        p1_0 = np.array(p1_0_values, dtype=float)
        mother_cells = [(mother_lineage_array, array1, p0_1, p1_0)]

        division_counter = 0

        for division, desired_population, q, r, s in cellnumber_table:
            division_counter += 1
            print(f"Division {division}, Number of mother cells: {len(mother_cells)}")
            qrs_pool = shuffle_qrs_pool(q, r, s)
            daughter_cells = cell_division(mother_cells, qrs_pool, cellnumber_table, division)
            mother_cells = daughter_cells

            if division_counter % write_frequency == 0 or division == cellnumber_table[-1][0]:
                rows = [[f'Daughter Cell {i+1}', ','.join(map(str, lineage)), ','.join(map(str, array1))] for i, (lineage, array1, _, _) in enumerate(mother_cells)]
                calculate_and_write_average_bit_values(rows, run)

        if run == num_runs:
            last_run_lineage_arrays = mother_cells

        print(f"End of Run {run}")

    if write_final_lineages:
        with open('last_run_lineage_arrays.csv', 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Daughter Cell', 'Lineage Array', 'Array1'])
            for i, (lineage, array1, _, _) in enumerate(last_run_lineage_arrays):
                writer.writerow([f'Daughter Cell {i+1}', ','.join(map(str, lineage)), ','.join(map(str, array1))])

# --------------------------
# Parse comma-separated bit string into integer list
# --------------------------
def parse_bit_array(array_string):
    return [int(bit) for bit in array_string.split(',')]

if __name__ == "__main__":
    main()
