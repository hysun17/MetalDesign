# MetalDesign

We generate candidate crystal structures with DiffCSP and compare Uni-HamGNN band predictions with OpenMX density functional theory (DFT) results, with and without spin-orbit coupling (SOC).

## Setup

Use separate environments for [DiffCSP](https://github.com/jiaor17/DiffCSP/blob/7121d159826efa2ba9500bf299250d96da37f146/README.md#dependencies-and-setup) and [Uni-HamGNN](https://github.com/QuantumLab-ZY/HamGNN/blob/95c4ab6be53dc3066ca734e840b246e2f62c5b23/Uni-HamGNN/readme.md#getting-started). Follow the upstream installation instructions and copy [our modified files](third_party/README.md) to the corresponding locations. DiffCSP is needed only for generation and training.

In addition to the packages listed by DiffCSP, we used `hydra-core` 1.3.2, `tqdm` 4.67.1, `smact` 2.5.5, `chemparse`, `python-dotenv`, `pyxtal`, `p_tqdm`, `pathos` and `scikit-learn`. We used `torch-scatter` 2.0.9 with PyTorch 1.9.0. Training also uses `wandb`.

For the electronic calculations:

1. Use `HamGNN.yaml` for the HamGNN environment. Install the modified checkout with `python -m pip install -e /path/to/HamGNN` and install [SeeK-path](https://seekpath.readthedocs.io/).
2. Download the [Uni-HamGNN v2.1 model](https://zenodo.org/records/17239078). Set `model_pkl_path` in [templates/input.yaml](templates/input.yaml) to the extracted model file. This version of the predictor uses the device saved in the model, not the YAML `device` setting.
3. Install OpenMX 3.9 with the [3.9.9 patch](https://www.openmx-square.org/bugfixed/21Oct17/README.txt) and `DFT_DATA19`. Compile [openmx_postprocess and read_openmx](https://github.com/QuantumLab-ZY/HamGNN/blob/95c4ab6be53dc3066ca734e840b246e2f62c5b23/README.md#compiling-openmx_postprocess-and-read_openmx).
4. Set `DATA_PATH` in `scripts/prepare.py` and `HAMGNN_ROOT` in `scripts/graph.py`, `scripts/predict.py` and `scripts/analyze.py`.
5. If `openmx_postprocess` is not on `PATH`, set `OPENMX_POSTPROCESS` in `prepare.py` to its full path. If you moved `read_openmx` after compilation, update `READ_OPENMX` in `graph.py`. Set the MPI launcher and rank count (`MPIRUN`, `NCPUS`) in `prepare.py` and `calculate.py`.

Run the commands below from the MetalDesign directory unless otherwise noted.

## Generate Candidates

In the DiffCSP environment, configure `.env` as described upstream. To use our [trained model](#zenodo), keep the checkpoint and `hparams.yaml` together. Run the following from the **DiffCSP directory**:

```sh
python scripts/generation.py --model_path /path/to/diffcsp_model --dataset conductor_20 \
    --batch_size 10 --num_batches_to_samples 1
```

This example writes `eval_gen.pt` to the model directory. In [prepare_candidates.py](generation/prepare_candidates.py), set `pt_dir` to that directory and `step2_dir` to the CIF output directory. Set `mp_project` to your `mpid_formula.pkl` (a dictionary mapping Materials Project IDs to reduced formulas). We exclude formulas in this dictionary. Set `mp_project` to `None` to skip this step.

Back in MetalDesign, export the CIFs with their original sample indices:

```sh
python generation/prepare_candidates.py
```

### Training

To train a model instead, run the following from the **DiffCSP directory** with your conductor CIFs:

```sh
python /path/to/MetalDesign/generation/prepare_data.py --cif_dir /path/to/cifs --dataset_name conductor_20
python diffcsp/run.py data=conductor_20 model=diffusion_w_type expname=conductor_20
```

The first command prepares `data/conductor_20/` using structures with at most 20 atoms. The original training, validation and test files overlap and do not provide an independent test set.

## Electronic Calculations

In the Uni-HamGNN environment, run the supplied example:

```sh
python process_one.py examples/formula_AgSn2_315.cif /path/to/results
```

The results are under `formula_AgSn2_315/{soc,nonsoc}/{predict,calculate}/` in the results directory. Each calculation gives the bands in `band_structure/band_1.dat` and the signed band-edge difference in `gap.txt`. Rerun the same command to reuse completed results.

We identify metals by a negative band-edge difference along the sampled path. For the example, the approximate values in eV are:

| | Uni-HamGNN | DFT |
| --- | ---: | ---: |
| SOC | -3.302 | -2.242 |
| Non-SOC | -3.337 | -2.170 |

For DFT bands, we use converged calculations within the 200-step limit set by `max_SCF_skip` in [graph_data_gen.yaml](templates/graph_data_gen.yaml).

The upstream graph extractor expects paths without spaces or parentheses. If a generated CIF name contains parentheses, rename the working copy before calculation and keep the sample index.

### Individual Steps

The scripts can also be run separately. For example, place one CIF in its own directory. The following commands calculate the SOC bands. SOC prediction requires both non-SOC and SOC graphs.

```sh
M=/path/to/formula_AgSn2_315
name=formula_AgSn2_315
python scripts/prepare.py "$M/$name.cif" 0
python scripts/prepare.py "$M/$name.cif" 1
python scripts/graph.py "$M/nonsoc/$name.dat" 0
python scripts/graph.py "$M/soc/$name.dat" 0
python scripts/predict.py "$M" 1
python scripts/analyze.py "$M" 1 0

python scripts/calculate.py "$M/soc/$name.dat"
python scripts/graph.py "$M/soc/$name.dat" 1
python scripts/analyze.py "$M" 1 1
```

For `prepare.py` and `predict.py`, 0 means non-SOC and 1 means SOC. For `graph.py`, 0 means prediction and 1 means DFT. `analyze.py` takes both flags in that order.

### Batch Calculations

Set `CIF_DIR`, `RES_DIR` and `MAX_WORKERS` in [process_all.py](process_all.py). Each worker processes one material at a time.

```sh
python process_all.py
```

To collect the results, set `BASE_PATH` and `GROUPS` in [collect.py](analysis/collect.py). For example, for `RES_DIR = "/path/to/results"`, use `BASE_PATH = "/path/to"` and `GROUPS = ["results"]`.

```sh
python analysis/collect.py
python analysis/summarize.py /path/to/collections/results/collected.tsv
python analysis/summarize.py /path/to/collections/results/collected.tsv --spin nonsoc
```

## Phonons

We used a local installation of [PhononBench](https://github.com/xqh19970407/PhononBench) for relaxation and phonon calculations. To check the minimum frequency against the -0.1 and -0.001 THz thresholds, use the complete sampled path:

```sh
python phonons/check.py /path/to/full_band.npy
```

We verified that NumPy 1.26.4 and 2.0.2 can read the archived `full_band.npy` files.

## Zenodo

Our data and trained DiffCSP model are available on **Zenodo: [10.5281/zenodo.24858719](https://doi.org/10.5281/zenodo.24858719)**.

| Archive | Contents |
| --- | --- |
| `diffcsp_model.zip` | DiffCSP checkpoint and configuration |
| `structures.zip` | 11,071 generated CIFs and 969 PhononBench-relaxed CIFs |
| `bands_soc.zip` | Paired SOC prediction and DFT bands for Figure 2 |
| `paper_data.zip` | Tables and numerical data for Figures 2-5 |

### Data Formats

Use the generated structures in `structures/cifs/` for electronic calculations. `structures/materials.csv` links material IDs to the structure and band files.

Each directory in `bands_soc/` contains `prediction.dat`, `dft.dat` and the shared sampling points in `kpoints.npz`. For one-based band indices and valence electron count `Ne`, we use `Delta = min(E[Ne+1]) - max(E[Ne])`. The band files set `max(E[Ne])` to zero. The Figure 4 bands and projected densities of states instead use each method's Fermi energy.

In `kpoints.npz`, `cart` gives Cartesian k points in inverse angstroms, `idx` gives zero-based node indices and `dist` gives the path distances in the band files. Multiply `dist` by `2*pi/0.5291772490000065` for inverse angstroms.

To reproduce the SOC statistics without rerunning the calculations, use the full-precision tables:

```sh
T=/path/to/paper_data/tables
python analysis/summarize.py "$T/band_cal_candidates.tsv" --phonons "$T/materials.tsv"
```

Of 2,687 pairs, 2,529 are metallic by both methods. The mean absolute error in Delta over all pairs is 0.23747 eV.

## License

The MetalDesign code is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`). The [third-party files](third_party/README.md) retain their respective licenses.

Our data and trained DiffCSP model on [Zenodo](https://doi.org/10.5281/zenodo.24858719) are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
