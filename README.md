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

The experimental recordings consist of simultaneous acquisitions of neuronal activity using two cameras, one configured for LC imaging and the other for conventional LS imaging.

The data is available from : (**UPLOAD TO ZENODO AND BIOIMAGE ARCHIVE**). 

The data is downloaded automaticaly into the `Data/` directory as it is needed, using the package *Pooch* as defined in the file `Data/datadeps.py`.

All experimental runs and their acquisition parameters are described in: `Data/raw/runs.yaml`. These include the identity and age of the fish, acquisition frequency, number and spacing of imaging planes, pixel size, exposure times, confocal slit width, camera synchronization parameters.

### Raw and processed datasets

The raw `.dcimg` files from the cameras are not included in the dataset. Instead, we provide `.zarr.zip` files containing the compressed/chunked recordings, spatially aligned, and drift-corrected, as described down bellow in **ADD INTERNAL LINK TO SECTION**. These Zarr datasets contain the recordings from both cameras, organized along five dimensions: camera, imaging plane, time, and the two spatial dimensions.

We also provide `.h5` files containing the pre-processed data, including: experimental metadata, preprocessing parameters, segmentation maps, neuronal activity, pairwise metrics, and visual stimulation protocols. These are computed as described in **ADD INTERNAL LINK TO SECTION**.

### Accessing processed data

The methods provided in `tools/io.py` are used throughout the repository to read and write HDF5 files.

**ADD EXAMPLE OF HOW TO GET PATHS AND LOAD RECORDINGS USING DATADEPS.PY, AND HOW TO READ AND WRITE TO THE HDF5 FILES USING IO.PY**

Zarr datasets allow for the loading of individual imaging planes or subsets of the recordings without loading the entire dataset into memory.

### Precomputed analyses

Figure notebooks separate the computation of the relevant quantities from the generation of figures.

Precomputed quantities are stored in `Data/poochPrecomputes/` as HDF5 files with the extension `.h5.precp`.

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

Pairwise quantities can require substantial amounts of RAM and disk space due to the large number of neurons in whole-brain recordings. Hence they are stored for future use as condensed matrices, trading computing time for disk space.

### 4. Final layout of the HDF5 file

After preprocessing, the `.h5` files are organized as follows:
**THE TREE-LIKE ORGANIZATION OF THE HDF5 FILES**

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
**ADD REQUIRED SPECS**

## License

**ADD LICENSE**

## Citation

**ADD CITATION FILE**
