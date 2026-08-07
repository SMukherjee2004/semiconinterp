# semiconinterp

**Physics-Informed Autoencoders for Parasitic Extraction in III-V Semiconductor Diodes**

Two neural architectures: a Physics-Informed Autoencoder (PIAE) and a Physics-Supervised
Conditional Variational Autoencoder (CVAE) — that extract the six intrinsic small-signal equivalent circuit (SSEC)
parameters of a GaN-based self-switching nanodiode directly from simulated S-parameter spectra,
replacing per-device Levenberg–Marquardt / Differential-Evolution fitting with a single forward
pass. Includes a from-scratch mechanistic interpretability suite (Integrated Gradients, Jacobian
cross-talk, Smith-chart geodesics, counterfactual causal closure, round-trip stability, linear
probing, weight SVD) used to verify the models learned genuine circuit physics rather than
spurious correlations.

Full Document: [PDF](https://github.com/soumyadeepbose/semiconinterp/blob/main/docs/thesis.pdf) — B.Tech thesis, Dept. of ECE, Heritage Institute of Technology, Kolkata (2026).

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org)
[![CI](https://github.com/soumyadeepbose/semiconinterp/actions/workflows/ci.yml/badge.svg)](https://github.com/soumyadeepbose/semiconinterp/actions/workflows/ci.yml)

## Why this exists

Accurate SSEC parameter extraction from high-frequency S-parameter measurements is a
bottleneck in mm-wave circuit design, and classical approaches (gradient descent, genetic/DE
optimisation) are slow, per-device, and give no uncertainty estimate. This project reformulates
extraction as a supervised inverse problem: a 20,000-sample Latin Hypercube ADS dataset trains
an encoder that maps a 10-component Joint Complex PCA compression of (S11, S21, S22) — 99.9999%
variance retained from 2,610 raw features — back to the five/six physical parasitics
`{Rb, Cb, Rd, (Ld,) Cd, Ra}`.

## Results

| Model | Val. accuracy (5 observable params) | Notes                                                                                                 |
| ----- | ----------------------------------- | ----------------------------------------------------------------------------------------------------- |
| PIAE  | 5.29% MAPE                          | Deterministic, 5D bottleneck, Ld excluded (null-space)                                                |
| CVAE  | 4.26% SMAPE                         | Full 6D posterior, `σ_Ld/σ̄_obs ≈ 2.81×` — correctly reports max uncertainty for the unidentifiable Ld |

Both beat a Differential-Evolution baseline by **5–6 orders of magnitude** in inference latency
(~1×10⁻² ms/sample vs. ~hours/device) at comparable or better accuracy. `Ra` (access resistance)
is the structural bottleneck across every one of six independent interpretability probes — see
Thesis §9.6.11 for the full convergent-evidence writeup.

<p align="center">
  <img src="outputs/plots/interp/piae/piae_ig_heatmap.png" width="45%">
  <img src="outputs/plots/interp/cvae/cvae_smith_full_locus.png" width="45%">
</p>
<p align="center"><i>Left: Integrated Gradients frequency attribution (PIAE). Right: Smith-chart
latent traversal loci (CVAE).</i></p>

## Repository structure

```
src/
  data_processing.py     # Joint Complex PCA pipeline, splits, PC–parameter correlation
  piae_model.py           # Physics-Informed Autoencoder (§9.3)
  cvae_model.py            # Physics-Supervised Conditional VAE (§9.4)
  interpretability.py       # Core interpretability suite
  interp_extension.py        # Extended interpretability (counterfactual, round-trip, SVD, probing)
  csv_utils.py                 # Every figure ships a matching CSV of its underlying data
supplementary/
  data_gen.py                   # LHS sampling + headless ADS S-parameter dataset generation
  circuit_template.net            # Parameterised ADS netlist (requires a Keysight ADS license)
  z_from_ssec.m                     # S→Z conversion / reference validation (MATLAB)
data/                                # PCA-compressed training data + splits + bridge matrices
outputs/                              # Trained checkpoints, all result figures + their source CSVs
pipeline.py                             # CLI entrypoint (see below)
docs/thesis.pdf                           # Full write-up
```

## Setup

```bash
git clone https://github.com/soumyadeepbose/semiconinterp.git
cd semiconinterp
uv sync                # or: pip install -e .
```

## Usage

```bash
python pipeline.py --mode data                                          # build PCA pipeline + splits
python pipeline.py --mode piae   --epochs 500 --lr 1e-3                  # train the PIAE
python pipeline.py --mode cvae   --epochs 500 --lr 1e-3                  # train the CVAE
python pipeline.py --mode interp --model-type piae --model-path outputs/checkpoints/piae_v3_s21_final.pt
python pipeline.py --mode all                                            # everything, end to end
```

Regenerating the raw 20,000-sample dataset from scratch (`supplementary/data_gen.py`) requires
a licensed Keysight ADS installation and `hpeesofsim` on your `PATH` / pointed to via the
`ADS_SIM_EXE` environment variable — it is included for transparency and is not required to
train or evaluate the models, since the PCA-compressed training data is already provided under
`data/processed/`.

## Citation

If you use this code or the dataset, please cite:

```bibtex
@thesis{semiconinterp,
  title  = {Physics-Informed Autoencoders for Parasitic Extraction in III-V Semiconductor Diodes},
  author = {Mitra, Sampriti and Chatterjee, Srijita and Mukherjee, Sourjya and Bose, Soumyadeep},
  school = {Heritage Institute of Technology, affiliated to Maulana Abul Kalam Azad University of Technology},
  year   = {2026},
  type   = {B.Tech Thesis}
}
```

(See also [`CITATION.cff`](CITATION.cff) for GitHub's native "Cite this repository" button.)

## Acknowledgements

Supervised by Prof. (Dr.) Soumyo Chatterjee, Dept. of ECE, Heritage Institute of Technology.
SSEC topology adapted from Pérez-Martín et al., _J. Appl. Phys._ 135, 044502 (2024).

## License

MIT — see [`LICENSE`](LICENSE).
