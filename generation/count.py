"""Print the atom-count distribution of a prepared DiffCSP dataset."""

from collections import Counter
import csv
import os


dataset_name = "conductor_20"


def get_pN(name=dataset_name):
    from pymatgen.core import Structure

    csv_path = os.path.join("data", name, "data_materials.csv")
    counts = Counter()
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            crystal = Structure.from_str(row["cif"], fmt="cif")
            num_atoms = len(crystal)
            counts[num_atoms] += 1

    total_count = sum(counts.values())
    p_list = []
    for num_atoms in range(max(counts) + 1):
        p_list.append(counts[num_atoms] / total_count)
    return p_list


def main():
    print(get_pN(dataset_name))


if __name__ == "__main__":
    main()
