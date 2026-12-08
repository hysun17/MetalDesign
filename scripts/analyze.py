"""Calculate bands and signed Delta from existing graphs and Hamiltonians."""
import argparse
import os
import subprocess
import sys

if not __package__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.calculate import check_iterations
from scripts.extract_gap import extract_gap, read_gap
from scripts.graph import read_scf_summary
from scripts.predict import existing_prediction
from shared.band_data import read_band_data
from shared.runtime import ROOT, TEMPLATES, load_yaml, require_file, run_calculation, write_yaml

HAMGNN_ROOT = "/path/to/HamGNN"
BAND_CAL = os.path.join(ROOT, "third_party/hamgnn/utils_openmx/band_cal.py")


def calculate_bands(graph_file, output_dir, structure_name, hamiltonian=None, soc=True, timeout=None, env=None):
    graph_file = os.path.abspath(require_file(graph_file))
    output_dir = os.path.abspath(output_dir)
    bands = os.path.join(output_dir, "band_structure")
    if hamiltonian is not None:
        hamiltonian = os.path.abspath(require_file(hamiltonian))
    config = load_yaml(os.path.join(TEMPLATES, "band_cal.yaml"))
    config.update(graph_data_path=str(graph_file),
                  hamiltonian_path=str(hamiltonian) if hamiltonian else None,
                  save_dir=str(bands), strcture_name=structure_name, soc_switch=soc)
    # Default to an automatic path when auto_mode is a template placeholder.
    if not isinstance(config["auto_mode"], bool):
        config["auto_mode"] = True
    config_path = write_yaml(os.path.join(output_dir, "band_cal.yaml"), config)
    # Run band_cal in its own process; the batch handles several materials concurrently.
    band_file = os.path.join(bands, "band_1.dat")
    for path in (band_file, os.path.join(output_dir, "gap.txt")):
        if os.path.exists(path):
            os.remove(path)
    env = dict(env or {})
    env["PYTHONPATH"] = os.path.abspath(HAMGNN_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    try:
        run_calculation([sys.executable, BAND_CAL, "--config", config_path],
                        output_dir, os.path.join(output_dir, "band.log"), timeout=timeout,
                        extra_env=env)
    except BaseException:
        if os.path.exists(band_file):
            os.remove(band_file)
        raise
    return require_file(band_file)


def checked_gap(directory):
    value = read_gap(os.path.join(directory, "band.log"))
    filename = require_file(os.path.join(directory, "band_structure/band_1.dat"))
    bands, _, _ = read_band_data(filename)
    if not bands:
        raise ValueError(f"Missing bands: {filename}")
    return value


def bands_complete(root, spin, task):
    directory = os.path.join(root, spin, task)
    if not os.path.isfile(os.path.join(directory, "band.log")):
        return False
    try:
        checked_gap(directory)
    except (OSError, ValueError, KeyError, EOFError):
        return False
    if task == "calculate":
        result, limit = read_scf_summary(root, spin)
        check_iterations(result, limit)
    extract_gap(os.path.join(directory, "band.log"))
    return True


def analyze(material_dir, spin, task, timeout=None, env=None):
    root = os.path.abspath(material_dir)
    if bands_complete(root, spin, task):
        return root
    graph_file = require_file(os.path.join(root, spin, task, "graph_data.npz"))
    hamiltonian = None
    directory = os.path.join(root, spin, task)
    if task == "predict":
        hamiltonian = existing_prediction(root, spin)
    else:
        result, limit = read_scf_summary(root, spin)
        check_iterations(result, limit)

    calculate_bands(graph_file, directory, os.path.basename(root), hamiltonian, spin == "soc",
                    timeout=timeout, env=env)
    checked_gap(directory)
    extract_gap(os.path.join(directory, "band.log"))
    return root


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="%(prog)s material_dir soc_on is_dft_mode\n"
              "       %(prog)s band_cal.yaml [is_dft_mode]")
    parser.add_argument("input", help="Material directory, or a prepared band_cal.yaml")
    # SOC flag: 0 = non-SOC, 1 = SOC. DFT flag: 0 = prediction, 1 = DFT.
    parser.add_argument("flags", nargs="*", type=int,
                        help="Directory: SOC then DFT flags; YAML: DFT flag only (default: 0). "
                             "SOC: 0 = non-SOC, 1 = SOC. DFT: 0 = prediction, 1 = DFT.")
    args = parser.parse_args()
    if any(flag not in (0, 1) for flag in args.flags):
        parser.error("SOC and DFT flags must be 0 or 1")
    if os.path.isdir(args.input):
        if len(args.flags) != 2:
            parser.error("Specify soc_on and is_dft_mode for a material directory")
        soc_on, is_dft_mode = args.flags
        analyze(args.input, "soc" if soc_on else "nonsoc",
                "calculate" if is_dft_mode else "predict")
    else:
        if len(args.flags) > 1:
            parser.error("A config file accepts only is_dft_mode; SOC is set in YAML")
        is_dft_mode = args.flags[0] if args.flags else 0
        # DFT uses the graph Hamiltonian; prediction uses hamiltonian.npy.
        if not is_dft_mode and not os.path.exists("hamiltonian.npy"):
            raise FileNotFoundError("hamiltonian.npy not found in the current directory")
        env = os.environ.copy()
        env["PYTHONPATH"] = os.path.abspath(HAMGNN_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        with open("band.log", "w", encoding="utf-8") as log:
            subprocess.run([sys.executable, BAND_CAL, "--config", args.input], stdout=log,
                           stderr=subprocess.STDOUT, check=True, env=env)


if __name__ == "__main__":
    main()
