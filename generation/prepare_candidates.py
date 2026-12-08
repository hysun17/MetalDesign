"""Export generated structures to CIF, excluding configured MP formulas."""

import os
import pickle


pt_dir = "/path/to/generated_results"
step2_dir = "/path/to/cifs"
mp_project = "/path/to/mpid_formula.pkl"  # Set to None to skip MP formula exclusion.
gen_pt = os.path.join(pt_dir, "eval_gen.pt")


def reference_formulas(path):
    with open(path, "rb") as handle:
        return set(pickle.load(handle).values())


def export(pt_path, output, formulas=None):
    import torch
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.cif import CifWriter

    gen_data = torch.load(pt_path)
    os.makedirs(output, exist_ok=True)
    formulas = formulas or set()
    idx_start = 0
    kept = 0
    for index, count in enumerate(gen_data["num_atoms"]):
        count = int(count)
        idx_end = idx_start + count
        atom_types_onehot = gen_data["atom_types"][idx_start:idx_end]
        numbers = (atom_types_onehot.argmax(dim=1) + 1).tolist()
        lengths, angles = gen_data["lengths"][index], gen_data["angles"][index]
        crystal = Structure(Lattice.from_parameters(*(lengths.tolist() + angles.tolist())),
                            numbers, gen_data["frac_coords"][idx_start:idx_end].numpy(),
                            coords_are_cartesian=False)
        idx_start = idx_end
        formula = crystal.composition.reduced_formula
        if formula not in formulas:
            CifWriter(crystal).write_file(os.path.join(output, f"formula_{formula}_{index}.cif"))
            kept += 1
    return kept


def main():
    formulas = reference_formulas(mp_project) if mp_project else None
    print(export(gen_pt, step2_dir, formulas))


if __name__ == "__main__":
    main()
