"""Predict a Hamiltonian using existing graphs."""
import argparse
import os
import sys

if not __package__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.runtime import TEMPLATES, load_yaml, require_file, run_calculation, write_yaml

HAMGNN_ROOT = "/path/to/HamGNN"
PREDICTOR_SCRIPT = os.path.join(HAMGNN_ROOT, "Uni-HamGNN/Uni-HamiltonianPredictor.py")


def predict(root, spin="soc", timeout=None, env=None):
    root = os.path.abspath(root)
    nonsoc_graph = require_file(os.path.join(root, "nonsoc/predict/graph_data.npz"))
    soc_graph = require_file(os.path.join(root, "soc/predict/graph_data.npz")) if spin == "soc" else None
    output_dir = os.path.join(root, spin, "predict")
    hamiltonian = os.path.join(output_dir, "hamiltonian.npy")
    config = load_yaml(os.path.join(TEMPLATES, "input.yaml"))
    config.update(non_soc_data_dir=nonsoc_graph,
                  soc_data_dir=soc_graph if soc_graph else "",
                  output_dir=output_dir)
    input_file = write_yaml(os.path.join(output_dir, "input.yaml"), config)
    if os.path.exists(hamiltonian):
        os.remove(hamiltonian)
    try:
        run_predictor(input_file, output_dir, timeout=timeout, env=env)
    except BaseException:
        if os.path.exists(hamiltonian):
            os.remove(hamiltonian)
        raise
    return require_file(hamiltonian)


def existing_prediction(root, spin):
    return require_file(os.path.join(root, spin, "predict/hamiltonian.npy"))


def run_prediction(material_dir, spin, timeout=None, env=None):
    root = os.path.abspath(material_dir)
    hamiltonian = os.path.join(root, spin, "predict/hamiltonian.npy")
    if not os.path.isfile(hamiltonian) or not os.path.getsize(hamiltonian):
        predict(root, spin, timeout=timeout, env=env)
    return existing_prediction(root, spin)


def run_predictor(config_file, work_dir=None, timeout=None, env=None):
    config_file = require_file(os.path.abspath(config_file))
    work_dir = os.path.abspath(work_dir) if work_dir is not None else os.getcwd()
    env = dict(env or {})
    env["PYTHONPATH"] = os.path.abspath(HAMGNN_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    run_calculation([sys.executable, PREDICTOR_SCRIPT, "--config", config_file],
                    work_dir, os.path.join(work_dir, "predictor.log"), timeout=timeout, extra_env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Material directory, or a prepared input.yaml")
    # SOC flag: 0 = non-SOC, 1 = SOC. Omit it when using input.yaml.
    parser.add_argument("soc_on", nargs="?", type=int, choices=(0, 1),
                        help="Material directory: 0 = non-SOC, 1 = SOC; omit for input.yaml")
    args = parser.parse_args()
    if args.soc_on is None:
        run_predictor(args.input)
    else:
        run_prediction(args.input, "soc" if args.soc_on else "nonsoc")


if __name__ == "__main__":
    main()
