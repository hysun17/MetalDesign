"""Extract the signed band gap from band.log."""
import argparse
import math
import os
import re
import sys

if not __package__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.calculate import ENERGY_NUMBER


def read_gap(log):
    with open(log) as handle:
        tokens = re.findall(r"band gap\s*=\s*(\S+)", handle.read())
    if not tokens:
        raise ValueError(f"No 'band gap =' output in {log}")
    value = tokens[-1]
    if not re.fullmatch(ENERGY_NUMBER, value) or not math.isfinite(float(value)):
        raise ValueError(f"Invalid band gap {value!r} in {log}")
    return value


def extract_gap(log):
    value = read_gap(log)
    with open(os.path.join(os.path.dirname(log), "gap.txt"), "w") as handle:
        handle.write(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    print(extract_gap(parser.parse_args().log))


if __name__ == "__main__":
    main()
