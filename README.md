# QPI-Enhance
### AI-Assisted Quantitative Phase Imaging Reconstruction and Enhancement

**QPI-Enhance** is a computational imaging project designed to reconstruct, denoise, enhance and analyse quantitative phase imaging (QPI) data using physics-based numerical methods and deep learning.

The project combines the **Transport of Intensity Equation (TIE)**, Total Variation (TV) denoising and a Deep Convolutional Neural Network (DnCNN) to investigate phase reconstruction and image enhancement workflows.

The platform also provides a Streamlit-based interface for image processing, quantitative analysis, experimental dataset handling and report generation.

---

## Project Overview

Quantitative Phase Imaging is a label-free imaging technique that enables the analysis of optical phase information associated with transparent and weakly absorbing specimens.

QPI-Enhance explores a computational workflow for recovering phase information from intensity measurements acquired at different axial positions.

The project focuses on:

- Physics-based phase reconstruction using TIE.
- Image denoising through Total Variation (TV) regularization.
- Deep-learning-based enhancement using DnCNN.
- Comparison of reconstruction performance on held-out synthetic datasets.
- Quantitative phase and image-statistics analysis.
- Interactive visualization through Streamlit.

## Key Features

| Module | Functionality |
|---|---|
| TIE Reconstruction | Recovers phase information from defocused intensity measurements. |
| TV Denoising | Reduces noise in reconstructed phase images. |
| DnCNN Enhancement | Deep-learning-based image enhancement trained on synthetic data. |
| Synthetic Experiments | Evaluates reconstruction and enhancement on held-out synthetic samples. |
| Dataset Management | Supports TIFF and PNG image-plane uploads. |
| Quantitative Analysis | Extracts global image statistics and quantitative measurements. |
| Visualization | Interactive image visualization and analysis using Streamlit and Plotly. |
| Report Generation | Supports structured reporting of analysis results. |
| Optional LLM Integration | Generates observations using computed numerical results. |

## Technology Stack

- **Programming:** Python 3.12
- **Deep Learning:** PyTorch, DnCNN
- **Numerical Computing:** NumPy, SciPy
- **Image Processing:** scikit-image, tifffile
- **Visualization:** Matplotlib, Plotly
- **Frontend:** Streamlit
- **Testing:** Pytest
- **Environment:** Fedora Linux, CPU-based execution

## System Architecture

The project follows a modular computational workflow:

1. **Input Acquisition:** Load intensity images from multiple axial planes.
2. **Parameter Configuration:** Enter experimentally measured wavelength and pixel size.
3. **Phase Reconstruction:** Apply the Transport of Intensity Equation solver.
4. **Noise Reduction:** Apply Total Variation denoising to the reconstructed phase.
5. **AI Enhancement:** Use the trained DnCNN model for image enhancement.
6. **Quantitative Analysis:** Calculate global image statistics and observations.
7. **Visualization and Reporting:** Display outputs through the Streamlit dashboard.

## Installation and Setup

### System Requirements

- Fedora Linux
- Python 3.12
- CPU-compatible PyTorch
- Git
- Internet connection for initial dependency installation

### 1. Clone the Repository

```bash
git clone https://github.com/imkartikaym/AI---QPI-Enhance.git

cd AI---QPI-Enhance/qpi-enhance
```

### 2. Create a Virtual Environment

```bash
python3.12 -m venv .venv

source .venv/bin/activate
```

### 3. Install PyTorch (CPU Version)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install Project Dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

### Train the DnCNN Model

```bash
python -m src.enhance
```

Trains the DnCNN enhancement model using synthetic data.

### Run Held-Out Experiments

```bash
python -m src.experiments
```

Performs comparisons on held-out synthetic samples to evaluate reconstruction and enhancement performance.

### Run Unit Tests

```bash
python -m pytest
```

Executes the project's test suite for reconstruction and application components.

### Launch the Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

The application will be available locally at:

`http://localhost:8501`

## Working with Experimental Data

The project supports real image-plane inputs in TIFF and PNG formats.

Organize experimental datasets using the following structure:

```text
data/
└── raw/
    └── dataset_name/
        ├── plane_0.tif
        ├── plane_1.tif
        ├── plane_2.tif
        └── z.csv
```

The `z.csv` file should contain:

```csv
filename,z_um
plane_0.tif,-2
plane_1.tif,0
plane_2.tif,2
```

**Data requirements:**

- Each image should represent a two-dimensional intensity plane.
- Axial positions must be provided in micrometres.
- The focal plane should be represented by `z = 0`.
- Enter the experimentally measured wavelength and pixel size through the dashboard.

## Optional LLM Integration

The project supports optional LLM-powered observations.

To configure:

1. Copy `.env.example` to `.env`.
2. Add the required API credentials.
3. Load the environment variables:

```bash
set -a
source .env
set +a
```

The LLM integration receives computed numerical results to generate textual observations.

It is optional and is not required for the core reconstruction and image-processing workflow.

**Security:** Never upload API keys or `.env` files to a public GitHub repository.

## Current Research Limitations

The current implementation has several limitations that define the scope of the project:

1. **Synthetic Training Data:** The DnCNN model is trained using synthetic pure-phase objects. Its performance on experimental biological samples has not yet been established.

2. **Periodic Boundary Conditions:** The current TIE solver uses periodic boundary conditions, which may introduce reconstruction artefacts near image boundaries.

3. **TV Regularization:** Total Variation denoising is applied after TIE reconstruction rather than being integrated into a joint TIE-TV optimization framework.

4. **Baseline Solver:** The baseline repository's solver has not been integrated into the current implementation.

5. **Global Statistical Observations:** Current observations rely on global image statistics rather than localized or region-specific analysis.

6. **Image Registration:** Registration is disabled by default because phase correlation between defocused planes increased reconstruction error in synthetic experiments.

7. **Experimental Validation:** Further testing with real experimental QPI datasets is required before making claims about generalization or practical imaging performance.

## Future Development

Potential future improvements include:

- Validation using experimentally acquired QPI datasets.
- Integration of advanced phase reconstruction algorithms.
- Joint physics-informed TIE and TV optimization.
- Improved image registration and alignment methods.
- Region-specific phase analysis.
- Quantitative evaluation using reconstruction error and image-quality metrics.
- Improved robustness across different imaging parameters.
- Expansion of AI-based enhancement architectures.

## Repository Structure

```text
qpi-enhance/
│
├── configs/
│   └── default.json
│
├── dashboard/
│   ├── app.py
│   └── styles.css
│
├── data/
│   └── raw/
│
├── models/
│   └── dncnn.pt
│
├── results/
│
├── src/
│   ├── data/
│   ├── reconstruction/
│   ├── enhance.py
│   ├── experiments.py
│   ├── pipeline.py
│   └── report.py
│
├── tests/
│
├── .env.example
├── requirements.txt
└── README.md
```

## Live Application

**Streamlit Deployment:** [QPI-Enhance – Live Application](https://ai---qpi-enhance-get2ekywcqlctrakeposug.streamlit.app/)

*The live application may be temporarily unavailable during deployment or maintenance.*

## Repository

**GitHub:** [imkartikaym/AI---QPI-Enhance](https://github.com/imkartikaym/AI---QPI-Enhance)

---

## Research Disclaimer

QPI-Enhance is an experimental computational imaging and research project. Its current implementation and trained models are primarily evaluated using synthetic pure-phase data. Outputs should not be interpreted as clinically validated, diagnostically reliable or experimentally validated measurements.

---

**Developed as a research-oriented project exploring the integration of computational imaging, numerical reconstruction and deep learning for quantitative phase image enhancement.**
