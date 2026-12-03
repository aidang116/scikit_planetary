# scikit-planetary

**Radiative transfer, photometric modeling, spectral unmixing, and physical property inversion tools for planetary surface spectroscopy.**

`scikit-planetary` provides lightweight, NumPy- and SciPy-based utilities for analyzing visible and near-infrared (VNIR) reflectance spectra of airless planetary bodies (such as asteroids, the Moon, and meteorites). It covers the full workflow from reflectance-to-single-scattering-albedo conversion and phase-reddening correction to thermal tail weighting, diagnostic silicate band extraction, space-weathering-aware spectral unmixing, and bulk grain density / macroporosity inversion.

---

## Features & Modules

| Module | Functions | Description |
| :--- | :--- | :--- |
| `scikit_planetary.hapke` | `reflectance_to_ssa`<br>`ssa_to_reflectance` | Exact forward and inverse conversions between directional-hemispherical reflectance (R) and single-scattering albedo (w) using Hapke's isotropic two-stream approximation. |
| `scikit_planetary.unmixing` | `fcls_unmix_weathered_ssa`<br>`forward_weathered_ssa` | Fully Constrained Least Squares (FCLS) linear mixing of endmember SSA spectra combined with an exponential space-weathering continuum \(\exp(-S(\lambda - 0.55))\), pseudo-Huber outlier robustness, and forward spectrum evaluation. |
| `scikit_planetary.porosity` | `calculate_grain_density`<br>`calculate_macroporosity` | Effective modal mineral grain density calculation from volume fractions and endmember densities, plus bulk macroporosity \(P = 1 - \rho_{\text{bulk}} / \rho_{\text{grain}}\) with physical validity checks. |
| `scikit_planetary.spectra` | `sample_smoothed_band`<br>`compute_band_parameters` | Local median spectral sampling and automated calculation of 1 µm and 2 µm silicate absorption band depths and approximate Band Area Ratio (BAR). |
| `scikit_planetary.thermal` | `calculate_thermal_emission_weights` | NEATM-based subsolar equilibrium temperature estimation (\(T_{\text{ss}}\)) and per-channel down-weighting beyond 1.8 µm to suppress thermal emission tails on warm bodies (\(T_{\text{ss}} > 280\text{ K}\)). |
| `scikit_planetary.photometry` | `calculate_phase_reddening_coefficient`<br>`correct_phase_reddening` | Albedo-dependent logistic model for estimating spectral phase-reddening slope coefficients and removing exponential phase-reddening slopes from normalized spectra. |
| `scikit_planetary.regularizations` | `calculate_l1_sparsity_penalty` | Albedo-dependent exponential decay weighting for L1 sparsity regularization in low-SNR vs. high-SNR regimes. |
| `scikit_planetary.noise` | `calculate_channel_noise`<br>`estimate_ar1_autocorrelation`<br>`generate_ar1_noise` | Rolling-window per-channel spectral noise estimation, lag-1 residual autocorrelation estimation, and stationary AR(1) correlated spectral noise synthesis for Monte Carlo error propagation. |

---

## Installation

Clone the repository and install in editable mode from the root directory:

```bash
git clone https://github.com
cd scikit_planetary
pip install -e .
```

To include test dependencies (`pytest`):

```bash
pip install -e ".[test]"
```

### Requirements
* Python >= 3.10
* `numpy`
* `scipy`

---

## Quickstart

### 1. Convert Reflectance to Single-Scattering Albedo (Hapke)

```python
import numpy as np
from scikit_planetary.hapke import reflectance_to_ssa, ssa_to_reflectance

reflectance = np.array([0.05, 0.15, 0.35])
ssa = reflectance_to_ssa(reflectance)
recovered = ssa_to_reflectance(ssa)
```

### 2. Compute 1 µm & 2 µm Silicate Band Parameters & Phase Correction

```python
import numpy as np
from scikit_planetary.photometry import correct_phase_reddening
from scikit_planetary.spectra import compute_band_parameters

wv = np.linspace(0.5, 2.5, 201)
spectrum = np.ones_like(wv)
spectrum -= 0.20 * np.exp(-((wv - 1.05) / 0.15) ** 2)  # 1 µm band
spectrum -= 0.10 * np.exp(-((wv - 2.00) / 0.20) ** 2)  # 2 µm band

# Remove phase reddening for an observation taken at 25 deg phase angle
spectrum_corr = correct_phase_reddening(wv, spectrum, phase_angle=25.0, albedo=0.20)

depth_1, depth_2, bar_approx = compute_band_parameters(wv, spectrum_corr)
print(f"Band I Depth: {depth_1:.3f}, Band II Depth: {depth_2:.3f}, BAR: {bar_approx:.2f}")
```

### 3. Space-Weathered FCLS Unmixing, Grain Density & Macroporosity

```python
import numpy as np
from scikit_planetary.hapke import reflectance_to_ssa
from scikit_planetary.noise import calculate_channel_noise
from scikit_planetary.porosity import calculate_grain_density, calculate_macroporosity
from scikit_planetary.thermal import calculate_thermal_emission_weights
from scikit_planetary.unmixing import fcls_unmix_weathered_ssa, forward_weathered_ssa

wv = np.linspace(0.45, 2.45, 100)

# Synthetic endmember reflectance library (n_channels, n_endmembers)
E_ref = np.column_stack([
    0.35 - 0.12 * np.exp(-((wv - 1.05) / 0.18) ** 2),  # Olivine-like
    0.45 - 0.10 * np.exp(-((wv - 0.95) / 0.12) ** 2) - 0.08 * np.exp(-((wv - 1.95) / 0.22) ** 2),  # Pyroxene-like
    np.full_like(wv, 0.06),  # Dark opaque
])
E_ssa = reflectance_to_ssa(E_ref)
endmember_densities = np.array([3.32, 3.55, 2.20])  # g/cm^3

# Observed target spectrum (e.g., Near-Earth Asteroid at 1.05 AU)
y_ssa = forward_weathered_ssa(E_ssa, np.array([0.55, 0.30, 0.15]), wv, slope_S=0.22)

# Estimate channel noise & thermal emission weights
sigma = calculate_channel_noise(y_ssa[:, None])[:, 0]
w_thermal = calculate_thermal_emission_weights(helio_dist=1.05, albedo=0.14, wv_vals=wv)
weights = w_thermal / (sigma ** 2)

# Unmix abundances and space-weathering slope
abundances, slope_S, obj_val = fcls_unmix_weathered_ssa(
    E_ssa=E_ssa,
    y_ssa=y_ssa,
    wv_vals=wv,
    weights=weights,
)

# Invert mineral grain density and asteroid macroporosity
rho_grain = calculate_grain_density(abundances, endmember_densities)
porosity = calculate_macroporosity(rho_bulk=1.95, rho_grain=rho_grain)

print("Endmember abundances:", np.round(abundances, 3))
print(f"Space-weathering slope S: {slope_S:.3f}")
print(f"Grain density: {rho_grain:.2f} g/cm^3 | Macroporosity: {porosity * 100:.1f}%")
```

---

## Running Tests

Run the full `pytest` suite from the repository root:

```bash
pytest -v
```

---

## Project Structure

```text
scikit_planetary/
├── src/
│   └── scikit_planetary/
│       ├── __init__.py
│       ├── hapke.py
│       ├── noise.py
│       ├── photometry.py
│       ├── porosity.py
│       ├── regularizations.py
│       ├── spectra.py
│       ├── thermal.py
│       └── unmixing.py
├── tests/
│   ├── test_hapke.py
│   ├── test_noise.py
│   ├── test_photometry.py
│   ├── test_porosity.py
│   ├── test_regularizations.py
│   ├── test_spectra.py
│   ├── test_thermal.py
│   └── test_unmixing.py
├── pyproject.toml
└── README.md
```

---

## License

MIT License. See `LICENSE` for details.
