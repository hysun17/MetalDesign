"""Convert CIFs into the training files used by DiffCSP."""

import argparse
import copy
import csv
import math
import os
import random
HEADER = (",Unnamed: 0,material_id,formation_energy_per_atom,band_gap,"
          "pretty_formula,e_above_hull,elements,cif,spacegroup.number,"
          "spacegroup.number.conv,cif.conv").split(",")


def convert(cif_dir, max_atoms=20):
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter

    rows = []
    # Keep the original directory order before splitting the dataset.
    for name in os.listdir(cif_dir):
        try:
            path = os.path.join(cif_dir, name)
            crystal = Structure.from_file(path)
            if len(crystal) > max_atoms:
                print(f"Skip {name}: {len(crystal)} atoms")
                continue
            cif_text = str(CifWriter(crystal))
            rows.append([len(rows), random.random(), name, 0, 0,
                         crystal.composition.reduced_formula, 0,
                         str([str(element) for element in crystal.elements]),
                         cif_text, 0, 0, cif_text])
        except Exception as error:
            print(f"Error processing {name}: {error}")
    return rows


def save_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL)
        writer.writerow(HEADER)
        for index, row in enumerate(rows):
            record = copy.deepcopy(row)
            record[0] = index
            writer.writerow(record)


def split_data(rows):
    """Retain the original overlapping training files, not a held-out split."""
    test = list(rows[:1000])
    val = list(rows[:1000])
    train = list(rows) * max(1, math.ceil(10000 / len(rows)))
    for items in (test, val, train):
        random.shuffle(items)
    return {"test": test, "val": val, "train": train}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cif_dir", required=True, help="Directory containing CIF files")
    parser.add_argument("--dataset_name", required=True, help="Name of the dataset")
    args = parser.parse_args()
    rows = convert(args.cif_dir)
    output_dir = os.path.join(os.getcwd(), "data", args.dataset_name)
    os.makedirs(output_dir, exist_ok=True)
    save_csv(os.path.join(output_dir, "data_materials.csv"), rows)
    for name, values in split_data(rows).items():
        save_csv(os.path.join(output_dir, f"{name}.csv"), values)
    print("The original train/val/test files overlap; they are not a held-out evaluation split.")


if __name__ == "__main__":
    main()
