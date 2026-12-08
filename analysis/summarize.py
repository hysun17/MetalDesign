"""Summarize collected results or the manuscript's frozen SOC table."""

import argparse
import csv
import json
import math
import os
from statistics import mean
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ARCHIVED_SCF_LIMIT = 200


def read_rows(path, *required):
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if missing := ({"id", *required} - set(reader.fieldnames or ())):
            raise ValueError(f"{path} lacks columns: {', '.join(sorted(missing))}")
        rows = {}
        for row in reader:
            material_id = row.get("id")
            if None in row or None in row.values() or not material_id or material_id in rows:
                raise ValueError(f"Malformed or duplicate material at {path}:{reader.line_num}")
            rows[material_id] = row
    if not rows:
        raise ValueError(f"No rows: {path}")
    return rows


def finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite numeric value: {text!r}")
    return value


def optional_value(row, field):
    return finite(row[field]) if row[field] else None


def summarize(candidates, phonons=None, formation=None, spin="soc"):
    rows = read_rows(candidates, "SOC_prediction_eV", "SCF_iterations", "SOC_DFT_path_eV")
    collected = "SCF_status" in next(iter(rows.values()))
    if spin not in ("soc", "nonsoc") or (spin == "nonsoc" and not collected):
        raise ValueError("nonSOC summaries require a four-route collected table")
    if not collected and "SCF_mesh_delta_eV" not in next(iter(rows.values())):
        raise ValueError("An archived table needs SCF_mesh_delta_eV; collected tables need SCF_status")
    deferred_key = "deferred_above_graph_limit" if collected else "deferred_over_200_steps"
    totals = dict.fromkeys(("valid_predictions", "predicted_metals", "converged_DFT",
                           "paired", "paired_predicted_metals", "paired_DFT_metals",
                           "both_metallic", "converged_without_prediction",
                           deferred_key, "other_missing_path"), 0)
    errors, both = [], set()
    for material_id, row in rows.items():
        if spin == "nonsoc":
            row = dict(row)
            row["SOC_prediction_eV"] = row["nonSOC_prediction_eV"]
            row["SOC_DFT_path_eV"] = row["nonSOC_DFT_path_eV"]
            for key in ("SCF_status", "SCF_iterations", "SCF_graph_limit", "pair_status"):
                row[key] = row["nonSOC_" + key]
        if collected:
            hard_limit = float(row["SCF_graph_limit"]) if row["SCF_graph_limit"] else None
        else:
            hard_limit = ARCHIVED_SCF_LIMIT
        pred = optional_value(row, "SOC_prediction_eV")
        dft = optional_value(row, "SOC_DFT_path_eV")
        converged = row["SCF_status"] == "converged" if collected else optional_value(row, "SCF_mesh_delta_eV") is not None
        if collected and row["pair_status"] != "paired":
            dft = None
        steps = int(row["SCF_iterations"]) if row["SCF_iterations"] else None
        if (pred is None or not converged or steps is None or hard_limit is None
                or steps > hard_limit):
            dft = None
        totals["valid_predictions"] += pred is not None
        totals["predicted_metals"] += pred is not None and pred < 0
        if converged:
            totals["converged_DFT"] += 1
        if dft is None:
            if converged:
                if pred is None:
                    totals["converged_without_prediction"] += 1
                elif steps is not None and hard_limit is not None and steps > hard_limit:
                    totals[deferred_key] += 1
                else:
                    totals["other_missing_path"] += 1
            continue
        totals["paired"] += 1
        totals["paired_predicted_metals"] += pred < 0
        totals["paired_DFT_metals"] += dft < 0
        errors.append(abs(pred - dft))
        if pred < 0 and dft < 0:
            both.add(material_id)
    totals.update(retained=len(rows), both_metallic=len(both),
                  all_pairs_MAE_eV=mean(errors) if errors else None)
    if formation is not None and phonons is None:
        raise ValueError("Formation-energy counts require the corresponding phonon table")
    if phonons is not None:
        mode_rows = read_rows(phonons, "status", "min_THz")
        minima = {material_id: finite(row["min_THz"]) for material_id, row in mode_rows.items()
                  if material_id in rows and row["status"] == "complete"}
        relaxed = {material_id for material_id in both & minima.keys() if minima[material_id] >= -0.1}
        strict = {material_id for material_id in relaxed if minima[material_id] >= -0.001}
        totals["phonons"] = {
            "complete": len(minima), "complete_both_metallic": len(both & minima.keys()),
            "path_minimum_at_least_minus_0.1_THz": len(relaxed),
            "path_minimum_at_least_minus_0.001_THz": len(strict)
        }
        if formation is not None:
            energy_rows = read_rows(formation, "status", "Ef_eV_per_atom")
            energies = {}
            for material_id, row in energy_rows.items():
                if material_id not in relaxed or row["status"] != "calculated":
                    continue
                energies[material_id] = finite(row["Ef_eV_per_atom"])
            totals["formation_energy"] = {
                "calculated": len(energies),
                "negative": sum(value < 0 for value in energies.values()),
                "strict_phonons_calculated": len(strict & energies.keys()),
                "strict_phonons_negative": sum(energies[material_id] < 0 for material_id in strict & energies.keys())
            }
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", help="Audited candidate TSV")
    parser.add_argument("--phonons", help="Optional PhononBench audit TSV")
    parser.add_argument("--formation", help="Optional formation-energy TSV")
    parser.add_argument("--spin", choices=("soc", "nonsoc"), default="soc")
    options = parser.parse_args()
    print(json.dumps(summarize(options.candidates, options.phonons, options.formation, options.spin), indent=2))
