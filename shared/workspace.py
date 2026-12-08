"""Create the material directory shared by the calculation steps."""
import os
import shutil

from shared.runtime import require_file


def open_material(cif_file, results_root):
    cif_file = os.path.abspath(require_file(cif_file))
    material_id = os.path.splitext(os.path.basename(cif_file))[0]
    directory = os.path.join(os.path.abspath(results_root), material_id)
    os.makedirs(directory, exist_ok=True)
    copied_cif = os.path.join(directory, f"{material_id}.cif")
    if not os.path.exists(copied_cif):
        shutil.copy2(cif_file, copied_cif)
    return directory
