# scikit-planetary

**Radiative transfer, photometric modeling, spectral unmixing, and physical property inversion tools for planetary surface spectroscopy.**

`scikit-planetary` provides lightweight, NumPy- and SciPy-based utilities for analyzing visible and near-infrared (VNIR) reflectance spectra of airless planetary bodies (such as asteroids, the Moon, and meteorites). It covers the full workflow from reflectance-to-single-scattering-albedo conversion and phase-reddening correction to thermal tail weighting, diagnostic silicate band extraction, space-weathering-aware spectral unmixing, and bulk grain density / macroporosity inversion.

**Accompanying Study & Benchmark Validation:** This library provides the core physics and inversion routines behind an empirical survey of 216 asteroids—including automated spectral quality filtering and validation against spacecraft-characterized benchmarks (Vesta and Eros)—submitted to *The Planetary Science Journal* ([Zenodo preprint](https://doi.org/10.5281/zenodo.20262166) | [full dataset & pipeline](https://github.com/aidang116/Asteroids)).

---

## Quickstart

```bash
pip install scikit-planetary
```

```python
import numpy as np
from scikit_planetary.hapke import reflectance_to_ssa
from scikit_planetary.porosity import calculate_grain_density, calculate_macroporosity
from scikit_planetary.unmixing import fcls_unmix_weathered_ssa

wv = np.linspace(0.5, 2.4, 50)
E_ssa = reflectance_to_ssa(np.column_stack([np.full_like(wv, 0.30), np.full_like(wv, 0.08)]))
y_ssa = reflectance_to_ssa(0.22 * np.exp(-0.18 * (wv - 0.55)))

# Jointly invert mineral abundances and exponential space-weathering slope
abundances, slope_S, _ = fcls_unmix_weathered_ssa(E_ssa, y_ssa, wv)

# Convert modal mineralogy to grain density and bulk macroporosity
rho_grain = calculate_grain_density(abundances, endmember_densities=[3.35, 2.20])
porosity = calculate_macroporosity(rho_bulk=1.95, rho_grain=rho_grain)
```

---

## Features & Modules

| Module | Functions | Description |
| :--- | :--- | :--- |
| `scikit_planetary.hapke` | `reflectance_to_ssa`<br>`ssa_to_reflectance` | Exact forward and inverse conversions between directional-hemispherical reflectance (R) and single-scattering albedo (w) using Hapke's isotropic two-stream approximation. |
| `scikit_planetary.unmixing` | `fcls_unmix_weathered_ssa`<br>`forward_weathered_ssa` | Fully Constrained Least Squares (FCLS) linear mixing of endmember SSA spectra combined with an exponential space-weathering continuum exp(-S(λ − 0.55)), pseudo-Huber outlier robustness, and forward spectrum evaluation. |
| `scikit_planetary.porosity` | `calculate_grain_density`<br>`calculate_macroporosity` | Effective modal mineral grain density calculation from volume fractions and endmember densities, plus bulk macroporosity P = 1 − ρ_bulk / ρ_grain with physical validity checks. |
| `scikit_planetary.spectra` | `sample_smoothed_band`<br>`compute_band_parameters` | Local median spectral sampling and automated calculation of 1 µm and 2 µm silicate absorption band depths and approximate Band Area Ratio (BAR). |
| `scikit_planetary.thermal` | `calculate_thermal_emission_weights` | NEATM-based subsolar equilibrium temperature estimation T_ss and per-channel down-weighting beyond 1.8 µm to suppress thermal emission tails on warm bodies T_ss > 280 K. |
| `scikit_planetary.photometry` | `calculate_phase_reddening_coefficient`<br>`correct_phase_reddening` | Albedo-dependent logistic model for estimating spectral phase-reddening slope coefficients and removing exponential phase-reddening slopes from normalized spectra. |
| `scikit_planetary.regularizations` | `calculate_l1_sparsity_penalty` | Albedo-dependent exponential decay weighting for L1 sparsity regularization in low-SNR vs. high-SNR regimes. |
| `scikit_planetary.noise` | `calculate_channel_noise`<br>`estimate_ar1_autocorrelation`<br>`generate_ar1_noise` | Rolling-window per-channel spectral noise estimation, lag-1 residual autocorrelation estimation, and stationary AR(1) correlated spectral noise synthesis for Monte Carlo error propagation. |

---

## Modeling & Algorithmic Highlights

* **Joint Space-Weathered FCLS Inversion (`unmixing.py`):** Simultaneously solves for simplex-constrained mineral abundances (Σ f_i = 1, f_i ≥ 0) and the nonlinear exponential space-weathering continuum exp(-S(λ − 0.55)) using 5-start SLSQP optimization, pseudo-Huber outlier robustness (δ = 0.005), and a 0.5% abundance cutoff to suppress trace noise components.
* **NEATM Thermal-Tail & Phase-Reddening Corrections (`thermal.py`, `photometry.py`):** Estimates subsolar equilibrium temperature T_ss via the Near-Earth Asteroid Thermal Model (η = 1.20, ε = 0.90) to progressively down-weight thermal emission tails beyond 1.8 µm when T_ss > 280 K, alongside an albedo-dependent logistic phase-reddening model transitioning between dark primitive bodies and bright silicates.
* **Correlated Spectral Noise Synthesis (`noise.py`):** Estimates channel-to-channel lag-1 residual autocorrelation φ and generates variance-preserving stationary AR(1) noise (x_t = φ x_{t−1} + √(1 − φ²) ε_t) for realistic Monte Carlo uncertainty propagation beyond idealized white-noise assumptions.
* **Geophysical & Low-SNR Guardrails (`porosity.py`, `regularizations.py`, `spectra.py`):** Computes harmonic-mean mass-fraction grain densities with physical macroporosity bounds (ρ_bulk ≤ ρ_grain), applies albedo-scaled L1 sparsity weights for low-SNR dark surfaces, and guards against Band Area Ratio blowup on featureless spectra.
---

## Installation

Install the latest release from PyPI:

```bash
pip install scikit-planetary
```

### Requirements
* Python >= 3.10
* `numpy`
* `scipy`

---

## Usage Examples

### 1. Compute 1 µm & 2 µm Silicate Band Parameters & Phase Correction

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

### 2. Space-Weathered FCLS Unmixing, Grain Density & Macroporosity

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

### 3. AR(1) Correlated Noise & Monte Carlo Uncertainty Propagation

```python
# Continuing from Example 2
import numpy as np
from scikit_planetary.noise import estimate_ar1_autocorrelation, generate_ar1_noise
from scikit_planetary.unmixing import fcls_unmix_weathered_ssa, forward_weathered_ssa

# Compute residuals from an initial spectral fit
y_fit = forward_weathered_ssa(E_ssa, abundances, wv, slope_S=slope_S)
residuals = y_ssa - y_fit

# Estimate lag-1 channel autocorrelation and run Monte Carlo perturbations
phi = estimate_ar1_autocorrelation(residuals)
sigma = float(np.std(residuals))
rng = np.random.default_rng(42)

mc_slopes = []
for _ in range(50):
    y_perturbed = np.clip(y_fit + generate_ar1_noise(len(wv), sigma=sigma, phi=phi, rng=rng), 0.0, 0.9999)
    _, s_mc, _ = fcls_unmix_weathered_ssa(E_ssa, y_perturbed, wv, n_starts=2)
    mc_slopes.append(s_mc)

print(f"Estimated AR(1) phi: {phi:.2f} | Weathering slope S: {slope_S:.3f} ± {np.std(mc_slopes):.3f}")
```

---

## Running Tests

Clone the repository, install the test dependencies, and run `pytest`:

```bash
git clone https://github.com/aidang116/scikit_planetary.git
cd scikit_planetary
pip install -e ".[test]"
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

## Citation

If you use `scikit-planetary` in your research, please cite the accompanying manuscript (submitted to *The Planetary Science Journal*):

```bibtex
@misc{gray2026scikitplanetary,
  author       = {Gray, Aidan},
  title        = {scikit-planetary: Radiative Transfer, Spectral Unmixing, and Physical Property Inversion Tools for Planetary Surface Spectroscopy},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.20262166},
  url          = {https://doi.org/10.5281/zenodo.20262166},
  note         = {Manuscript submitted to The Planetary Science Journal}
}
```

---

## License

MIT License. See `LICENSE` for details.
