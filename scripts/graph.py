"""Build a prediction or DFT graph from existing OpenMX outputs."""
import argparse
import os
import sys

if not __package__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.calculate import check_iterations, check_scf, read_dft_scf
from scripts.prepare import check_soc
from shared.runtime import TEMPLATES, load_yaml, require_file, run_calculation, write_yaml

HAMGNN_ROOT = "/path/to/HamGNN"
READ_OPENMX = os.path.join(HAMGNN_ROOT, "utils_openmx/openmx_postprocess/read_openmx")
GRAPH_DATA_GEN = "graph_data_gen"


def scf_graph_limit(default=None):
    # This extraction limit is separate from the SCF convergence criterion.
    if default is None:
        return load_yaml(os.path.join(TEMPLATES, "graph_data_gen.yaml"))["max_SCF_skip"]
    return default


def generate_graph(dat_file, dft=False, output=None, scf=None, timeout=None, env=None):
    dat_file = os.path.abspath(dat_file)
    work_dir = os.path.dirname(dat_file)
    file_name = os.path.basename(dat_file)
    file_base = os.path.splitext(file_name)[0]
    read_openmx_path = os.path.abspath(READ_OPENMX)
    soc_on = check_soc(dat_file)
    if dft:
        mode_name = "calculate"
        scfout_name = f"{file_base}.scfout"
    else:
        mode_name = "predict"
        scfout_name = "overlap.scfout"
        require_file(os.path.join(work_dir, scfout_name))
    if output:
        graph_dir = os.path.abspath(output)
    else:
        graph_dir = os.path.join(work_dir, mode_name)
    config = load_yaml(os.path.join(TEMPLATES, "graph_data_gen.yaml"))
    config["max_SCF_skip"] = scf_graph_limit(config["max_SCF_skip"])
    if dft:
        check_iterations(scf or check_scf(dat_file), config["max_SCF_skip"])

    config.update(graph_data_save_path=graph_dir, read_openmx_path=read_openmx_path,
                  scfout_paths=work_dir, dat_file_name=file_name,
                  std_file_name=f"{file_base}.std" if dft else None,
                  scfout_file_name=scfout_name, soc_switch=soc_on)
    config_path = write_yaml(os.path.join(graph_dir, "graph_data_gen.yaml"), config)
    graph_file = os.path.join(graph_dir, "graph_data.npz")
    for filename in (os.path.join(graph_dir, "HS.json"), graph_file):
        if os.path.exists(filename):
            os.remove(filename)
    try:
        run_calculation([GRAPH_DATA_GEN, "--config", config_path],
                        graph_dir, os.path.join(graph_dir, "graph_data_gen.log"),
                        timeout=timeout, extra_env=env)
    except BaseException:
        if os.path.exists(graph_file):
            os.remove(graph_file)
        raise
    return require_file(graph_file)


def read_scf_summary(material_dir, spin, dat_file=None):
    # Read convergence from the OpenMX log and the extraction limit from its config.
    work_dir = os.path.join(material_dir, spin)
    calculate_dir = os.path.join(work_dir, "calculate")
    config_file = os.path.join(calculate_dir, "graph_data_gen.yaml")
    config = load_yaml(config_file) if os.path.exists(config_file) else {}
    limit = scf_graph_limit(config.get("max_SCF_skip"))
    if dat_file is not None:
        std_file = os.path.splitext(dat_file)[0] + ".std"
        scfout_file = os.path.splitext(dat_file)[0] + ".scfout"
    elif config.get("std_file_name"):
        std_file = os.path.join(work_dir, config["std_file_name"])
        scfout_file = os.path.join(work_dir, config["scfout_file_name"])
    else:
        std_file = os.path.join(work_dir, f"{os.path.basename(os.path.normpath(material_dir))}.std")
        scfout_file = os.path.splitext(std_file)[0] + ".scfout"
    result = read_dft_scf(scfout_file, std_file, require_matrix=False)
    return result, limit


def prepare_graph(dat_file, dft=False, timeout=None, env=None):
    dat_file = os.path.abspath(dat_file)
    work_dir = os.path.dirname(dat_file)
    material_dir = os.path.dirname(work_dir)
    spin = os.path.basename(work_dir)
    mode_name = "calculate" if dft else "predict"
    graph_dir = os.path.join(work_dir, mode_name)
    graph_file = os.path.join(graph_dir, "graph_data.npz")
    existing = os.path.isfile(graph_file) and os.path.getsize(graph_file)

    scf = None
    if dft:
        if existing:
            scf, limit = read_scf_summary(material_dir, spin, dat_file=dat_file)
        else:
            scf = check_scf(dat_file)
            limit = scf_graph_limit()
        check_iterations(scf, limit)

    if not existing:
        os.makedirs(graph_dir, exist_ok=True)
        generate_graph(dat_file, dft=dft, output=graph_dir, scf=scf, timeout=timeout, env=env)
    return require_file(graph_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dat_file")
    # DFT flag: 0 = prediction, 1 = DFT.
    parser.add_argument("is_dft_mode", nargs="?", type=int, choices=(0, 1), default=0,
                        help="0: prediction graph; 1: DFT graph (default: 0)")
    args = parser.parse_args()
    prepare_graph(args.dat_file, dft=bool(args.is_dft_mode))


if __name__ == "__main__":
    main()
