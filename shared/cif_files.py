"""List CIF inputs for batch calculations."""

import glob
import os


def list_cifs(directory, sort=True):
    files = glob.glob(os.path.join(directory, "*.cif"))
    return sorted(files) if sort else files
