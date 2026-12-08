"""Collect prediction and DFT results for both spin settings."""
import csv
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.analyze import checked_gap
from scripts.graph import read_scf_summary


BASE_PATH = "/path/to"
GROUPS = ["results"]


def material_dirs(results_root):
    for name in sorted(os.listdir(results_root)):
        root = os.path.join(results_root, name)
        if os.path.isdir(root) and any(os.path.isdir(os.path.join(root, spin)) for spin in ("soc", "nonsoc")):
            yield root


def band_value(directory):
    try:
        return checked_gap(directory), "valid"
    except (OSError, EOFError, ValueError, KeyError) as error:
        return "", str(error)


def collect(results_root):
    for root in material_dirs(results_root):
        material_id = os.path.basename(root)
        row = dict(id=material_id, source=os.path.abspath(root), dft_source=os.path.abspath(root))

        for spin, prefix in (("soc", "SOC"), ("nonsoc", "nonSOC")):
            predict_dir = os.path.join(root, spin, "predict")
            calculate_dir = os.path.join(root, spin, "calculate")

            prediction, prediction_status = band_value(predict_dir)
            dft_value, dft_status = band_value(calculate_dir)
            row[f"{prefix}_prediction_eV"] = prediction
            row[f"{prefix}_prediction_status"] = prediction_status
            row[f"{prefix}_DFT_path_eV"] = dft_value
            row[f"{prefix}_DFT_path_status"] = dft_status

            # SCF convergence and usable bands are separate results.
            try:
                scf, limit = read_scf_summary(root, spin)
            except (OSError, ValueError) as error:
                scf = {"status": str(error), "iterations": None, "normally_finished": False}
                limit = None
            scf_status = scf["status"]
            status_prefix = "" if spin == "soc" else "nonSOC_"
            row[status_prefix + "SCF_graph_limit"] = limit if limit is not None else ""
            row[status_prefix + "SCF_status"] = scf_status
            row[status_prefix + "SCF_iterations"] = scf["iterations"] if scf["iterations"] is not None else ""

            if scf_status != "converged":
                status = scf_status
            elif scf["iterations"] is None:
                status = "missing_scf_iterations"
            elif limit is not None and scf["iterations"] > limit:
                status = "above_scf_graph_limit"
            elif prediction != "" and dft_value != "":
                status = "paired"
            else:
                status = "; ".join(reason for reason in (prediction_status, dft_status)
                                   if reason != "valid")
            row[status_prefix + "pair_status"] = status
        yield row


def main():
    for group in GROUPS:
        results_root = os.path.join(BASE_PATH, group)
        if not os.path.isdir(results_root):
            print(f"Skip missing directory: {results_root}")
            continue
        rows = list(collect(results_root))
        if not rows:
            print(f"No material directories found: {results_root}")
            continue
        output_dir = os.path.join(BASE_PATH, "collections", os.path.basename(os.path.normpath(group)))
        os.makedirs(output_dir, exist_ok=True)
        output = os.path.join(output_dir, "collected.tsv")
        with open(output, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0], delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Collected {len(rows)} materials: {output}")


if __name__ == "__main__":
    main()
