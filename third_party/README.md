# Modified upstream files

We modified the files listed below for MetalDesign. This notice covers our changes as of December 9, 2026. DiffCSP files retain the [MIT License](diffcsp/LICENSE), and HamGNN files retain the [GNU GPL v3](hamgnn/LICENSE).

The directories below follow the layout of the upstream repositories. Copy the indicated files to the same relative paths in your local checkouts before running the calculations.

## DiffCSP

Copy the following files from `diffcsp/` into [DiffCSP at 7121d15](https://github.com/jiaor17/DiffCSP/tree/7121d159826efa2ba9500bf299250d96da37f146):

| File | Change |
| --- | --- |
| `conf/data/conductor_20.yaml` | Training configuration for the conductor dataset |
| `diffcsp/common/data_utils.py` | Data preprocessing and ordering |
| `scripts/generation.py` | Atom-count distribution for `conductor_20` and the import path |
| `scripts/eval_utils.py` | Sampling step size of `5e-6` for `conductor_20` |

## Uni-HamGNN

Copy these two files from `hamgnn/` into [HamGNN at 95c4ab6](https://github.com/QuantumLab-ZY/HamGNN/tree/95c4ab6be53dc3066ca734e840b246e2f62c5b23):

| File | Change |
| --- | --- |
| `Uni-HamGNN/Uni-HamiltonianPredictor.py` | Disables the SOC branch when `soc_data_dir` is empty |
| `HamGNN_v_2_1/toolbox/mace/modules/symmetric_contraction.py` | Handles missing `ParameterList` size information when loading the released model with PyTorch 2.5.1 |

[analyze.py](../scripts/analyze.py) calls our [band_cal.py](hamgnn/utils_openmx/band_cal.py) directly. No replacement is needed for this file. We express the automatic k-path nodes in the reciprocal basis of the input cell, keeping the node order and interpolation unchanged.
