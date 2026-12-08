"""Run SOC and non-SOC prediction and DFT for one CIF."""
import argparse
import os

from scripts.analyze import analyze, bands_complete
from scripts.calculate import calculate
from scripts.graph import prepare_graph
from scripts.predict import run_prediction
from scripts.prepare import convert_input, prepare
from shared.workspace import open_material

RES_DIR = "/path/to/results"
TIMEOUT = 21600


def needs_graph(root, spin, task):
    graph = os.path.join(root, spin, task, "graph_data.npz")
    return not os.path.isfile(graph) or not os.path.getsize(graph)


def run_process(cif_file, results_root=RES_DIR):
    root = open_material(cif_file, results_root)
    material_name = os.path.basename(root)
    env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    failed = False
    nonsoc_graph_failed = False

    for spin in ("nonsoc", "soc"):
        dat_file = os.path.join(root, spin, f"{material_name}.dat")
        inputs_failed = False

        # Prediction: prepare inputs, build graphs, predict, then calculate bands.
        try:
            if not bands_complete(root, spin, "predict"):
                if spin == "nonsoc":
                    nonsoc_graph_failed = True
                if needs_graph(root, spin, "predict"):
                    inputs_failed = True
                    prepare(root, spin, timeout=TIMEOUT, env=env)
                    inputs_failed = False
                prepare_graph(dat_file, timeout=TIMEOUT, env=env)
                if spin == "nonsoc":
                    nonsoc_graph_failed = False
                else:
                    hamiltonian = os.path.join(root, spin, "predict", "hamiltonian.npy")
                    if not os.path.isfile(hamiltonian) or not os.path.getsize(hamiltonian):
                        # SOC inference also reads the non-SOC prediction graph.
                        if nonsoc_graph_failed:
                            raise RuntimeError("Non-SOC prediction graph preparation failed")
                        if needs_graph(root, "nonsoc", "predict"):
                            prepare(root, "nonsoc", timeout=TIMEOUT, env=env)
                            prepare_graph(os.path.join(root, "nonsoc", f"{material_name}.dat"),
                                          timeout=TIMEOUT, env=env)
                run_prediction(root, spin, timeout=TIMEOUT, env=env)
                analyze(root, spin, "predict", timeout=TIMEOUT, env=env)
        except Exception as error:
            failed = True
            print(f"[FAIL] {material_name}/{spin}/predict: {error}", flush=True)

        # DFT: reuse a completed SCF and graph, or finish the missing steps.
        try:
            if not bands_complete(root, spin, "calculate"):
                if needs_graph(root, spin, "calculate"):
                    if not os.path.isfile(dat_file) or not os.path.getsize(dat_file):
                        if inputs_failed:
                            raise RuntimeError("OpenMX input preparation failed")
                        inputs_failed = True
                        convert_input(os.path.join(root, f"{material_name}.cif"),
                                      os.path.dirname(dat_file), timeout=TIMEOUT, env=env)
                        inputs_failed = False
                    calculate(dat_file, timeout=TIMEOUT, env=env)
                prepare_graph(dat_file, dft=True, timeout=TIMEOUT, env=env)
                analyze(root, spin, "calculate", timeout=TIMEOUT, env=env)
        except Exception as error:
            failed = True
            if spin == "nonsoc" and inputs_failed:
                nonsoc_graph_failed = True
            print(f"[FAIL] {material_name}/{spin}/calculate: {error}", flush=True)

    if failed:
        raise RuntimeError(f"{material_name}: one or more calculation branches failed")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif_file")
    parser.add_argument("results_root", nargs="?", default=RES_DIR)
    args = parser.parse_args()
    try:
        print(run_process(args.cif_file, args.results_root))
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
