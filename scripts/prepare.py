"""Prepare OpenMX inputs and overlap matrices from one CIF."""
import argparse
import os
import sys

if not __package__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.runtime import TEMPLATES, load_yaml, require_file, run_calculation, write_yaml

# Set these for the installed OpenMX/HamGNN environment.
DATA_PATH = "/path/to/openmx/DFT_DATA19"
POSCAR2OPENMX = "poscar2openmx"
MPIRUN = "mpirun"
OPENMX_POSTPROCESS = "openmx_postprocess"
NCPUS = 4


def convert_input(cif_path, work_dir, timeout=None, env=None):
    # Fill the SOC/non-SOC configuration and convert the CIF to an OpenMX input.
    cif_path = os.path.abspath(cif_path)
    work_dir = os.path.abspath(work_dir)
    folder_name = os.path.basename(work_dir).lower()
    soc_on = folder_name == "soc"
    if folder_name not in ("soc", "nonsoc"):
        raise ValueError("The branch must be named soc or nonsoc")
    material_id = os.path.splitext(os.path.basename(cif_path))[0]
    dat_file = os.path.join(work_dir, f"{material_id}.dat")
    indexed_dat = os.path.join(work_dir, f"{material_id}_1.dat")
    os.makedirs(work_dir, exist_ok=True)
    for filename in (dat_file, indexed_dat):
        if os.path.exists(filename):
            os.remove(filename)
    config = load_yaml(os.path.join(TEMPLATES, "poscar2openmx.yaml"))
    replacements = {"{{SYSTEM_NAME}}": material_id,
                    "{{SPIN_POL}}": "nc" if soc_on else "Off",
                    "{{SOC_COUPLING}}": "on" if soc_on else "off",
                    "{{DATA_PATH}}": str(DATA_PATH)}
    basic_command = config["basic_command"]
    for old, new in replacements.items():
        basic_command = basic_command.replace(old, new)
    config.update(system_name=material_id, poscar_path=str(cif_path), filepath=str(work_dir),
                  basic_command=basic_command)
    config_path = write_yaml(os.path.join(work_dir, "poscar2openmx.yaml"), config)
    try:
        run_calculation([POSCAR2OPENMX] + ["--config", config_path],
                        work_dir, os.path.join(work_dir, "poscar2openmx.log"), timeout=timeout, extra_env=env)
    except BaseException:
        for filename in (dat_file, indexed_dat):
            if os.path.exists(filename):
                os.remove(filename)
        raise
    if not os.path.exists(dat_file):
        os.rename(require_file(indexed_dat), dat_file)
    return require_file(dat_file)


def check_soc(dat_file):
    actual_soc_status = False
    with open(dat_file) as handle:
        for line in handle:
            fields = line.split("#", 1)[0].lower().split()
            if fields and fields[0] == "scf.spinorbit.coupling":
                actual_soc_status = fields[1] == "on"
                break
    folder_name = os.path.basename(os.path.dirname(dat_file)).lower()
    path_soc_status = folder_name == "soc"
    if folder_name not in ("soc", "nonsoc") or actual_soc_status != path_soc_status:
        raise ValueError(f"SOC setting does not agree with directory: {dat_file}")
    return path_soc_status


def calculate_overlap(dat_file, ncpus=None, timeout=None, env=None):
    # Run the overlap-only OpenMX program; graph extraction uses overlap.scfout.
    dat_file = os.path.abspath(dat_file)
    work_dir = os.path.dirname(dat_file)
    overlap_file = os.path.join(work_dir, "overlap.scfout")
    if os.path.exists(overlap_file):
        os.remove(overlap_file)
    if ncpus is None:
        ncpus = NCPUS
    cmd = [MPIRUN, "-n", str(ncpus), OPENMX_POSTPROCESS, os.path.basename(dat_file)]
    try:
        run_calculation(cmd, work_dir, os.path.join(work_dir, "openmx_postprocess.log"),
                        timeout=timeout, extra_env=env)
    except BaseException:
        if os.path.exists(overlap_file):
            os.remove(overlap_file)
        raise
    return require_file(overlap_file)


def prepare(material_dir, spin, ncpus=None, cif_file=None, timeout=None, env=None):
    material_dir = os.path.normpath(material_dir)
    work_dir = os.path.join(material_dir, spin)
    os.makedirs(work_dir, exist_ok=True)
    if cif_file is not None:
        cif_path = os.fspath(cif_file)
    else:
        cif_path = os.path.join(material_dir, f"{os.path.basename(material_dir)}.cif")
    material_id = os.path.splitext(os.path.basename(cif_path))[0]
    dat_file = os.path.join(work_dir, f"{material_id}.dat")
    if not os.path.isfile(dat_file) or not os.path.getsize(dat_file):
        convert_input(cif_path, work_dir, timeout=timeout, env=env)
    overlap_file = os.path.join(work_dir, "overlap.scfout")
    if not os.path.isfile(overlap_file) or not os.path.getsize(overlap_file):
        calculate_overlap(dat_file, ncpus=ncpus, timeout=timeout, env=env)
    return dat_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif")
    # SOC flag: 0 = non-SOC, 1 = SOC.
    parser.add_argument("soc_on", nargs="?", type=int, choices=(0, 1), default=1,
                        help="0: non-SOC; 1: SOC (default: 1)")
    parser.add_argument("ncpus", nargs="?", type=int, help="MPI ranks for overlap calculation")
    args = parser.parse_args()
    cif_path = os.path.abspath(args.cif)
    print(prepare(os.path.dirname(cif_path), "soc" if args.soc_on else "nonsoc",
                  ncpus=args.ncpus, cif_file=cif_path))


if __name__ == "__main__":
    main()
