"""Read all supplied phonon segments; supply the original complete path."""

import argparse
import json


def path_minimum(band_file):
    import numpy as np

    # PhononBench writes a pickled dictionary. Use only files from a trusted run.
    data = np.load(band_file, allow_pickle=True).item()
    return min(float(np.min(freq)) for freq in data["frequencies"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("band_file", help="Trusted complete path, e.g. full_band.npy; not a plotting subset")
    options = parser.parse_args()
    minimum = path_minimum(options.band_file)
    print(json.dumps({"scope": "segments in the supplied file", "min_THz": minimum, "at_least_minus_0.1_THz": minimum >= -0.1,
                      "at_least_minus_0.001_THz": minimum >= -0.001}, indent=2))
