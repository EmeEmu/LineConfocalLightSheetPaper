# Line Confocal Light-Sheet Microscopy - Code and Data

Tools and data for the comparison of **Line Confocal (LC)** and conventional **Light-Sheet (LS)** microscopy for whole-brain calcium imaging in larval zebrafish.

The repository contains Python modules, Jupyter notebooks, and helper scripts used to process the experimental recordings, compare the two imaging modalities, and generate the figures and movies of the article.

**!! ARTICLE HERE !!**

## Table of Contents

1. [Getting Started](#getting-started)
2. [Repository Structure](#repository-structure)
3. [Setting Up the Python Environment](#setting-up-the-python-environment)
4. [Data Dependencies](#data-dependencies)
5. [Preprocessing Recordings](#preprocessing-recordings)
6. [Recomputing Analyses](#recomputing-analyses)
7. [Recomputing Figures and Movies](#recomputing-figures-and-movies)
8. [Utilities](#utilities)
9. [System Requirements](#system-requirements)
10. [License](#license)

## Getting Started

Clone the repository:

```bash
git clone https://github.com/EmeEmu/LineConfocalLightSheetPaper.git
cd LineConfocalLightSheetPaper
```

The present repository contains both the low-level methods used for image processing and the high-level analyses used to compare LC and LS microscopy.

All low-level methods are implemented as Python modules in the `tools/` directory. Preprocessing, analyses, and figure generation are performed using Jupyter notebooks.

The analyses rely on recordings acquired simultaneously with two cameras, allowing for a direct comparison of LC and LS imaging of the same neuronal activity.

## Repository Structure

```
.
├── Data/
│   ├── datadeps.py                   # data paths and downloads handled by Pooch
│   └── [data destination]            # data will be downloaded here automatically
├── Preprocessing/
│   ├── DoubleCamera.ipynb            # Registration and drift correction
│   ├── Segmentation.ipynb            # Neuronal segmentation and signal extraction
│   └── DFF_and_Pairwises.ipynb       # ΔF/F and pairwise metrics
├── Figures/
│   ├── Fig_Structural.ipynb          # Structural comparison
│   ├── Fig_Correlations.ipynb        # Neuronal correlation analyses
│   ├── Fig_Applications.ipynb        # Functional analyses
│   ├── Movies.ipynb                  # Movie generation
│   ├── conventions.py                # Figure conventions
│   ├── plotters.py                   # Plotting utilities
│   ├── fig.mplstyle                  # Matplotlib style
│   └── Outs/                         # Figure outputs
├── tools/
│   └── ...                           # utilities
└── LCLSpyenv.yml                    # Python environment
```

## Setting Up the Python Environment

### Install Python and Conda

The project was developed using **Python 3.13**.

We recommend using [Miniforge](https://github.com/conda-forge/miniforge) or another Conda distribution to reproduce the Python environment.

### Dependencies

All Python dependencies are listed in `LCLSpyenv.yml`. The environment can be recreated by running:

```bash
conda env create -f LCLSpyenv.yml
conda activate LCLSpyenv
```

### Running Jupyter notebooks

From the root directory of the repository, run:

```bash
conda activate LCLSpyenv
jupyter lab
```

Open the desired notebook from `Preprocessing/` or `Figures/`.

The local `tools` module does not need to be installed separately, as it is imported directly from the repository.

## Data Dependencies

The experimental recordings consist of simultaneous acquisitions of neuronal activity using two cameras, one configured for Line Confocal (LC) imaging and the other for conventional Light-Sheet (LS) imaging.

The datasets associated with this article are distributed separately from the source code through public data repositories and are available here : **ADD URLs**

Data dependencies are handled automatically using [Pooch](https://www.fatiando.org/pooch/), as configured in [`Data/datadeps.py`](Data/datadeps.py). Data files are downloaded into the `Data/` directory when they are first requested and are subsequently retrieved from the local cache. It is therefore not necessary to download the entire dataset before running the notebooks.

### Organization of the datasets

The data are divided into three categories, each associated with a separate Pooch registry:

| Dataset | Local directory | Content |
|---|---|---|
| Raw recordings | `Data/poochRaws/` | Spatially aligned and drift-corrected recordings (`.zarr.zip`) and experimental metadata (`runs.yaml`). |
| Preprocessed data | `Data/poochPreprocessed/` | Experimental metadata, preprocessing parameters, neuronal segmentations, activity traces, and pairwise metrics (`.h5`). |
| Precomputed analyses | `Data/poochPrecomputes/` | Quantities computed for the generation of the figures (`.h5.precp`). |

All experimental runs and their acquisition parameters are described in the `runs.yaml` file. These include the identity and age of the fish, acquisition frequency, number and spacing of imaging planes, pixel size, exposure times, confocal slit width, and camera synchronization parameters.

#### Raw recordings

The original `.dcimg` files acquired by the cameras are not included in the distributed dataset. Instead, we provide compressed and chunked Zarr arrays (`.zarr.zip`) containing the recordings from both cameras, spatially aligned and drift-corrected as described in [Registration and drift correction](#1-registration-and-drift-correction).

The recordings are organized as five-dimensional arrays with the following dimensions:

```text
(camera, imaging plane, time, x, y)
```

The first dimension identifies the imaging modality:

- `0`: Line Confocal (LC) microscopy.
- `1`: conventional Light-Sheet (LS) microscopy.

The Zarr format allows individual imaging planes, time points, or spatial regions to be accessed without loading the entire recording into memory.

#### Preprocessed data

For each experimental run, an HDF5 file (`.h5`) contains the experimental metadata and the quantities computed during [preprocessing](#preprocessing-recordings), including:

- Experimental and imaging parameters.
- Spatial registration and drift correction parameters.
- Maximum-intensity projections and neuronal segmentation maps.
- Neuronal coordinates and fluorescence time traces.
- Neuronal ΔF/F traces.
- Pairwise distances and correlations between neurons.
- Visual stimulation protocols, when applicable.

These files allow most neuronal analyses to be performed without downloading the corresponding imaging recordings.

#### Precomputed analyses

The figure notebooks separate the computation of the relevant quantities from the generation of the figures themselves.

The results of these computations are distributed as HDF5 files with the extension `.h5.precp`. These files allow the plotting sections of the notebooks to be executed without repeating computationally expensive analyses.

### Retrieving data

The following functions, defined in [`Data/datadeps.py`](Data/datadeps.py), provide access to the three categories of data:

| Function | Description |
|---|---|
| `datapath_raws(filename)` | Retrieve the local path to a raw recording or metadata file. |
| `datapath_preprocessed(filename)` | Retrieve the local path to a preprocessed HDF5 file. |
| `datapath_precomputes(filename)` | Retrieve the local path to a precomputed analysis file. |
| `load_raw(filename)` | Retrieve and open a Zarr recording in read-only mode. |

The first three functions return the local path to the requested file, downloading it if necessary.

For example, from the root directory of the repository:

```python
from Data.datadeps import (
    datapath_raws,
    datapath_preprocessed,
    datapath_precomputes,
    load_raw,
)
```

The list of available experimental runs and their acquisition parameters can be retrieved as follows:

```python
import yaml

with open(datapath_raws("runs.yaml"), "r") as f:
    runs = yaml.safe_load(f)

print(list(runs.keys()))
```

Each experimental run is identified by a unique name, which is shared by the corresponding Zarr and HDF5 files.

```python
runname = "DoubleCamLCLS_2026-04-08_Run01_LorainePlumel"

raw_path = datapath_raws(f"{runname}.zarr.zip")
run_path = datapath_preprocessed(f"{runname}.h5")
```

Similarly, the path to the precomputed quantities associated with a figure can be retrieved using:

```python
precompute_path = datapath_precomputes(
    "Fig_Correlations.h5.precp"
)
```

### Accessing imaging recordings

The `load_raw` function handles both the retrieval of the corresponding `.zarr.zip` file and the opening of the Zarr array.

```python
hstack = load_raw(f"{runname}.zarr.zip")

hstack.info # to get detailed info about the array
```

The returned object is a Zarr array, which can be indexed similarly to a NumPy array. Only the chunks required by the requested selection are read from disk.

```python
# One image, acquired simultaneously with both modalities
images = hstack[:, 10, 100, :, :]

# First 100 time points of one imaging plane, in LC
stack = hstack[0, 10, :100, :, :]

# Fluorescence time traces of a small region, in both modalities
roi = hstack[:, 10, :, 100:150, 100:150]
```

Opening a Zarr array does not load the entire recording into memory. However, indexing the array returns the requested data as a NumPy array, so care should be taken when selecting large portions of the recording.

### Reading and writing HDF5 files

Throughout the repository, HDF5 files are used to store experimental parameters and numerical quantities in a hierarchical structure.

The module [`tools/io.py`](tools/io.py) provides a set of convenience functions for reading and writing these files.

```python
from tools import io
```

#### Reading individual datasets

Individual datasets can be accessed by specifying their internal HDF5 path.

```python
runname = "DoubleCamLCLS_2026-04-08_Run01_LorainePlumel"
run_path = datapath_preprocessed(f"{runname}.h5")

pixelsize = io.read_hdf5_dataset(
    run_path, "/imaging_params/pixelsize"
)

dff_LC = io.read_hdf5_dataset(
    run_path, "/Brain/Postprocessed/dff_LC"
)

dff_LS = io.read_hdf5_dataset(
    run_path, "/Brain/Postprocessed/dff_LS"
)
```

Depending on the stored data, the returned objects are Python scalars, strings, or NumPy arrays.

#### Reading groups

Entire HDF5 groups can be recursively loaded as nested Python dictionaries.

```python
params = io.read_hdf5_group(
    run_path, "/imaging_params"
)

print(params["pixelsize"])
print(params["CAM1"]["nlines"])
```

For convenience, these dictionaries can also be converted into nested namespaces, allowing their contents to be accessed using attribute notation.

```python
params = io.dict_to_namespace(
    io.read_hdf5_group(run_path, "/imaging_params")
)

print(params.pixelsize)
print(params.CAM1.nlines)
```

This convention is used extensively throughout the notebooks.

Note that `read_hdf5_group` recursively loads all datasets contained in the requested group into memory, which can be several GiB.

#### Writing data

The `dump_dict_to_hdf5_path` function allows Python dictionaries to be stored at a given location within an HDF5 file. Nested dictionaries are recursively converted into HDF5 groups, while their leaf values are stored as datasets.

For example, to compute and store the mean neuronal activity:

```python
results = {
    "LC": {
        "mean_dff": np.mean(dff_LC, axis=1),
    },
    "LS": {
        "mean_dff": np.mean(dff_LS, axis=1),
    },
    "n_neurons": dff_LC.shape[0],
}

out_path = Path("Data/folder/example.h5")

io.dump_dict_to_hdf5_path(
    out_path,
    results,
    "/MeanActivity",
    overwrite=False,
)
```

This produces the following HDF5 structure:

```text
example.h5
└── MeanActivity/
    ├── LC/
    │   └── mean_dff
    ├── LS/
    │   └── mean_dff
    └── n_neurons
```

The stored quantities can subsequently be retrieved using the same reading functions:

```python
results = io.dict_to_namespace(
    io.read_hdf5_group(out_path, "/MeanActivity")
)

print(results.LC.mean_dff)
```

By default, the writing functions raise an error when attempting to replace an existing dataset. Setting `overwrite=True` explicitly allows conflicting datasets to be replaced.

## Preprocessing Recordings

The preprocessing of the double-camera recordings is performed in three successive steps, using the notebooks provided in `Preprocessing/`.

### 1. Registration and drift correction

`Preprocessing/DoubleCamera.ipynb`

This notebook is used to process the raw recordings from both cameras into a common spatial reference frame.

The preprocessing consists of:

- Adding and documenting experimental runs in the database.
- Loading and synchronizing the raw recordings from both cameras.
- Selecting reference imaging planes and regions of interest.
- Determining the order of the imaging planes.
- Performing cross-camera spatial registration.
- Estimating the drift occurring during the recordings.
- Extracting and storing visual stimulation protocols.
- Applying the spatial transformations and exporting the aligned recordings to a single Zarr dataset.

All preprocessing parameters are stored in the HDF5 file associated with the experimental run.

Several of these steps rely on interactive visualization using napari. The notebook should therefore be executed interactively rather than as a fully automated script.

### 2. Neuronal segmentation and signal extraction

`Preprocessing/Segmentation.ipynb`

This notebook performs the segmentation of neurons from the aligned recordings using watershed-based methods.

Segmentations are computed from maximum-intensity projections of both imaging modalities and combined into a consensus segmentation.

The notebook also extracts the fluorescence time traces associated with the segmented neurons.

Segmentation maps and extracted activity are stored in the HDF5 file associated with the experimental run.

### 3. Computing ΔF/F and pairwise metrics

`Preprocessing/DFF_and_Pairwises.ipynb`

This notebook computes the quantities used for the subsequent single-neuron and population-level analyses:

- Whole-brain neuronal coordinates.
- Neuronal ΔF/F traces, using a rolling-percentile baseline.
- Pairwise distances between neurons.
- Pairwise correlations between neurons.

These quantities are computed for the two imaging modalities and stored in the HDF5 file.

Pairwise quantities can require substantial amounts of RAM and disk space due to the large number of neurons in whole-brain recordings. Hence they are stored for future use as condensed matrices, avoiding repeated computations at the cost of additional disk space.

### 4. Final layout of the HDF5 file

After preprocessing, all experimental metadata, preprocessing parameters, and extracted neuronal quantities associated with a given experimental run are stored in a single HDF5 file.

The file is organized hierarchically as follows:

```text
<runname>.h5
│
├── run_info/
│   ├── fish
│   ├── age
│   ├── exptype
│   ├── date
│   ├── run
│   ├── note
│   ├── stim
│   └── stim_trials
│
├── imaging_params/
│   ├── Nframes
│   ├── Nlayers
│   ├── Ncycles
│   ├── aquisitionfreq
│   ├── cycletime
│   ├── duration
│   ├── pixelsize
│   ├── interlayer
│   ├── CAM1/
│   │   ├── raw_path
│   │   ├── mode
│   │   ├── nlines
│   │   └── exp
│   └── CAM2/
│       ├── raw_path
│       ├── mode
│       ├── exp
│       ├── cam1_delay
│       ├── cam1_offset
│       └── mirror_axis
│
├── Brain/
│   │
│   ├── DoubleStack/
│   │   ├── path
│   │   └── shape
│   │
│   ├── Preprocessing/
│   │   ├── drift
│   │   ├── z_order
│   │   ├── drift_base_transform/
│   │   ├── registration_z=0/
│   │   ├── registration_z=1/
│   │   ├── ...
│   │   │
│   │   ├── segmentation_z=0/
│   │   │   ├── maxproj_LC
│   │   │   ├── maxproj_LS
│   │   │   ├── segmap_LC
│   │   │   ├── segmap_LS
│   │   │   ├── Ft_LC
│   │   │   ├── Ft_LS
│   │   │   ├── com_LC
│   │   │   └── com_LS
│   │   ├── segmentation_z=1/
│   │   ├── ...
│   │   │
│   └── Postprocessed/
│       ├── n_neur
│       ├── com_LC
│       ├── com_LS
│       ├── dff_LC
│       ├── dff_LS
│       ├── corr_LC
│       ├── corr_LS
│       ├── dist_LC
│       └── dist_LS
│
└── Stim/
    ├── name
    ├── time
    ├── vel_x
    ├── vel_y
    ├── dark
    ├── N_trials
    └── len_trials
```

#### Experimental and imaging parameters

The `run_info/` and `imaging_params/` groups contain the information required to identify the experimental run and interpret the acquired recordings, including their spatial and temporal sampling.

#### Image preprocessing

The `Brain/Preprocessing/` group contains the spatial transformations used for registration and drift correction, as well as the results of neuronal segmentation and signal extraction.

The registration and segmentation parameters are organized separately for each imaging plane, indexed by `z`. Each `segmentation_z=<z>/` group contains the maximum-intensity projections, segmentation maps, extracted fluorescence traces (`Ft`), and neuronal centers of mass (`com`), for both imaging modalities. Similarly, each `registration_z=<z>/` group contains the ANTs forward transform to morphologicaly register the LS recording to the LC recording (under the 'compose' format provided by ANTspy).

The drift of the fish under the microscope is computed as a single 2D (x and y) drift applied to every imaging planes. This drift is stored as a reference affine ANTs transform (`drift_base_transform/`) and the XY translation values for each time point (`drift`). \\


The `Brain/DoubleStack/` group contains information about the associated Zarr recording. The path stored in this group corresponds to the original preprocessing environment, distributed recordings should instead be accessed using `load_raw()`.

#### Whole-brain neuronal data

The `Brain/Postprocessed/` group contains the quantities used for whole-brain neuronal analyses.

With `N` the total number of segmented neurons and `T` the number of time points.

| Dataset | Shape | Description |
|---|---|---|
| `n_neur` | Scalar | Total number of segmented neurons. |
| `com_LC`, `com_LS` | `(N, 3)` | Three-dimensional neuronal coordinates. |
| `dff_LC`, `dff_LS` | `(N, T)` | Neuronal ΔF/F time traces. |
| `corr_LC`, `corr_LS` | `(N(N-1)/2,)` | Pairwise Pearson correlation coefficients. |
| `dist_LC`, `dist_LS` | `(N(N-1)/2,)` | Pairwise Euclidean distances between neurons. |

Pairwise quantities are stored as condensed distance matrices, following the convention used by [`scipy.spatial.distance.squareform`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.squareform.html). Only the upper triangular part of the corresponding symmetric matrix, excluding its diagonal, is stored.

#### Visual stimulation

The `Stim/` group contains the visual stimulation protocol extracted from the Stytra logs, including the temporal evolution of the stimulus velocity along both spatial axes, periods of darkness, and information about repeated stimulation trials.

## Recomputing Figures and Movies

The notebooks used to generate the figures and movies of the article are located in `Figures/`.

These notebooks contain a precomputation section followed by a section dedicated to plotting individual figure panels. It is not necessary to re-run the precomputations in order to replicate the figures, as they are stored in the provided files.

### Structural comparison of LC-LS and LS recordings

`Figures/Fig_Structural.ipynb`

This notebook investigates the structural properties of the images acquired using the two imaging modalities, as well as their dependence on the confocal slit width.

### Neuronal correlations

`Figures/Fig_Correlations.ipynb`

This notebook investigates the influence of the imaging modality on the measured correlations between individual neurons.

The analyses include:

- Examples of individual neuronal pairs.
- Whole-brain pairwise correlation distributions.
- Joint distributions of LC-LS and LS correlations.
- Correlation distributions at different inter-neuronal distances.
- Spatial and directional dependence of neuronal correlations.
- Dependence of these quantities on the confocal slit width.

### Functional applications

`Figures/Fig_Applications.ipynb`

This notebook investigates the consequences of the imaging modality for functional analyses of neuronal activity, in particular when studying neuronal responses to visual stimulation.

It includes analyses of:

- Pixelwise and single-neuron ΔF/F traces.
- Neuronal activity in selected brain regions, including the anterior rhombencephalic turning region (ARTR).
- Construction of regressors from visual stimulation protocols.
- Regression and covariance analyses between neuronal activity and visual stimuli.
- Statistical significance of neuronal responses.
- Comparison of stimulus-responsive neurons identified using LC and LS imaging.
- Phase analyses of neuronal responses.

### Movies

`Figures/Movies.ipynb`

This notebook contains the methods used to generate movies illustrating the differences between LC and LS recordings.

It includes:

- Side-by-side comparisons of the two imaging modalities.
- Visualization of differences between the two recordings.
- Comparisons of recordings acquired with different confocal slit widths.

Movies are exported using FFmpeg.

## Utilities

The `tools/` directory contains the low-level methods used throughout the repository:

- `framegrabbers.py`: loading and accessing raw DCIMG recordings, including synchronized double-camera recordings.
- `registration.py`: spatial registration of the two cameras and application of ANTs transformations.
- `drift_correction.py`: estimation and correction of spatial drift during recordings.
- `brain_contour.py`: computation of brain contours and masks.
- `segmentation.py`: watershed-based neuronal segmentation and construction of consensus segmentation maps.
- `zarr_handling.py`: creation, processing, downsampling, and extraction of data from Zarr datasets.
- `io.py`: reading and writing metadata, HDF5 files, YAML files, and registration parameters.
- `stim.py`: parsing of visual stimulation protocols recorded using Stytra.
- `regression.py`: construction of regressors from visual stimulation protocols.
- `spatial_deconvolution.py`: spatial deconvolution utilities.
- `video_creator.py`: generation of movies utilities.
- `utils.py`: miscellaneous utilities, including ΔF/F computation, region-of-interest selection, and handling of condensed pairwise matrices.

Additional utilities specific to figure generation are provided in `Figures/`:

- `conventions.py`: figure dimensions, color conventions, colormaps, and panel labels.
- `plotters.py`: plotting utilities.
- `fig.mplstyle`: Matplotlib style.

## System Requirements

The code was developed using Python 3.13. The complete Python environment is provided in `LCLSpyenv.yml`.

The computational requirements depend on the intended use of the repository:

- **Reproducing figures from precomputed quantities:** Most figures can be reproduced on a standard personal computer without downloading the full imaging recordings or recomputing the neuronal analyses.
- **Recomputing neuronal analyses:** Analyses involving whole-brain neuronal activity, and particularly pairwise neuronal quantities, can require substantial amounts of RAM and computation time.
- **Processing imaging recordings:** Image registration, drift correction, neuronal segmentation, and signal extraction require additional computation time and disk space to accommodate the imaging datasets and intermediate results.

Movie generation additionally requires a working installation of [FFmpeg](https://ffmpeg.org/), available from the system's command line.

## License

The source code of this repository is distributed under the GNU General Public License, version 3 (GPL-3.0). See the [LICENSE](LICENSE) file for details.

## Citation

If you use the code or data provided in this repository in your research, please cite the associated publication and the corresponding data repositories.

**ADD CITATION FILE**
