"""Run one OpenMX self-consistent calculation."""
import argparse
import os
import re
import sys

if not __package__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.runtime import require_file, run_calculation

MPIRUN = "mpirun"
OPENMX = "openmx"
NCPUS = 4

SCF_ITERATION = re.compile(r"\bMD=\s*1\s+SCF=\s*(\d+)")
SCF_ACHIEVED = re.compile(r"\bthe\s+scf\s+was\s+(not\s+fully\s+)?achieved\b", re.I)
ENERGY_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def read_dft_scf(scfout, std, *, require_matrix=True):
    """A normal exit does not imply that the required SCF tolerance was met."""
    result = {"status": "missing_log", "iterations": None, "normally_finished": False}
    if not os.path.isfile(std) or not os.path.getsize(std):
        return result
    achieved = iterations = None
    normal = False
    with open(std, errors="replace") as handle:
        for line in handle:
            match = SCF_ITERATION.search(line)
            if match:
                iterations = int(match[1])
            match = SCF_ACHIEVED.search(line)
            if match:
                achieved = not bool(match[1])
            if "normally finished" in line.lower():
                normal = True
    result["iterations"] = iterations
    if not normal:
        result["status"] = "not_finished"
        return result
    has_scfout = not require_matrix or (os.path.isfile(scfout) and bool(os.path.getsize(scfout)))
    result["normally_finished"] = has_scfout
    if achieved is None:
        result["status"] = "convergence_unknown"
    elif not achieved:
        result["status"] = "not_converged"
    elif not has_scfout:
        result["status"] = "missing_scfout"
    else:
        result["status"] = "converged"
    return result


def run_openmx(dat_file, ncpus=None, timeout=None, env=None):
    dat_file = os.path.abspath(dat_file)
    file_base = os.path.splitext(dat_file)[0]
    work_dir = os.path.dirname(dat_file)
    output_scf = file_base + ".scfout"
    std_file = file_base + ".std"
    for filename in (output_scf, file_base + ".out"):
        if os.path.exists(filename):
            os.remove(filename)

    if ncpus is None:
        ncpus = NCPUS
    cmd = [MPIRUN, "-n", str(ncpus), OPENMX, os.path.basename(dat_file)]
    try:
        run_calculation(cmd, work_dir, std_file, timeout=timeout, extra_env=env)
    except BaseException:
        if os.path.exists(output_scf):
            os.remove(output_scf)
        raise


def check_scf(dat_file):
    file_base = os.path.splitext(dat_file)[0]
    result = read_dft_scf(file_base + ".scfout", file_base + ".std")
    if result["status"] != "converged":
        raise ValueError(f"{os.path.basename(os.path.dirname(dat_file))} DFT is {result['status']}")
    return result


def check_iterations(result, limit):
    if result["status"] != "converged" or not result["iterations"]:
        raise ValueError(f"No usable SCF iteration count ({result['status']})")
    if result["iterations"] > limit:
        raise ValueError(f"SCF={result['iterations']} exceeds max_SCF_skip={limit} for graph extraction")


def calculate(dat_file, ncpus=None, timeout=None, env=None):
    dat_file = os.path.abspath(require_file(dat_file))
    file_base = os.path.splitext(dat_file)[0]
    result = read_dft_scf(file_base + ".scfout", file_base + ".std")
    if (not os.path.exists(file_base + ".scfout")
            or result["status"] in ("missing_log", "not_finished")):
        run_openmx(dat_file, ncpus=ncpus, timeout=timeout, env=env)
    return check_scf(dat_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dat_file")
    parser.add_argument("ncpus", nargs="?", type=int, help="MPI ranks; defaults to NCPUS above")
    args = parser.parse_args()
    calculate(args.dat_file, ncpus=args.ncpus)


if __name__ == "__main__":
    main()
