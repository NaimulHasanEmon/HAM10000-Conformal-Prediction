# HAM10000 Conformal Prediction

A multimodal deep-learning and conformal-prediction research project for skin-lesion classification and clinical triage using the HAM10000 dataset.

## Project status

This repository is being organized from the research notebook and experiment exports. The initial release will include the notebook, configuration, publication figures, tabular results, prediction outputs, and selected model checkpoints where distribution is feasible.

> **Reproducibility and interpretation notice:** Reported results depend on the exact data split, preprocessing, model weights, calibration procedure, and software environment. Review the methods and limitations before interpreting coverage claims or using the models.

## Method overview

The research workflow combines dermatoscopic images and clinical metadata using two image backbones:

- ConvNeXt-Tiny
- Swin-Tiny

The notebook implements lesion-grouped data partitioning and five-fold training workflows, followed by prediction aggregation, probability calibration, and conformal prediction analyses.

The conformal methods investigated include:

- Least Ambiguous Classification (LAC)
- Adaptive Prediction Sets (APS)
- Regularized Adaptive Prediction Sets (RAPS)
- Mondrian/class-conditional conformal prediction

Additional analyses include discrimination and calibration, per-class performance and coverage, calibration-size sensitivity, triage comparisons, noisy calibration, and subgroup audits.

## Repository layout

```text
.
├── notebooks/       # Main research notebook
├── configs/         # Post-processing and deployment configuration
├── data/            # Split metadata; HAM10000 images are not redistributed here
├── models/          # Model checkpoints (large files may be hosted separately)
├── outputs/
│   ├── predictions/ # Saved predictions and conformal outputs
│   ├── cache/       # Intermediate cached arrays, when needed
│   └── raw/         # Raw experiment CSV outputs
├── tables/          # Publication tables as CSV
└── figures/         # Publication figures
```

## Dataset

This project uses HAM10000. The image dataset is not included in this repository. Obtain it from its original distribution source and comply with its terms of use.

The split metadata will be provided separately. Image paths may need to be mapped to the local directory containing the downloaded images.

## Environment

The reported Kaggle environment was:

| Component | Version |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| torchvision | 0.26.0+cu130 |
| scikit-learn | 1.6.1 |
| GPU | NVIDIA Tesla T4 |

These versions describe the reported run environment; they are not yet a tested lockfile or guarantee that every dependency is captured. See `requirements.txt` for the initial dependency specification.

## Running the notebook

1. Download HAM10000 and make its images and metadata available in your environment.
2. Open `notebooks/research-methodology-89-60.ipynb` in a compatible Jupyter or Kaggle environment.
3. Update the dataset path configuration to match your local HAM10000 location.
4. Install the required packages.
5. Execute the notebook cells in order.

Training deep-learning models requires a supported GPU for practical execution. Some notebook cells produce saved intermediate files and publication exports.

## Results and artifacts

The repository is intended to provide:

- Dataset split metadata
- Out-of-fold and test prediction exports
- Calibrated probability and conformal result arrays
- CSV tables used for manuscript reporting
- Publication figures
- Selected model checkpoints or external checkpoint download instructions

Artifacts should be interpreted together with the notebook and the associated experimental protocol. Do not assume that cached prediction outputs are interchangeable with model checkpoints or that a checkpoint reproduces every fold of the ensemble.

## Important methodological note

Probability calibration and conformal calibration must be implemented and described in a way that supports the intended statistical guarantees. In particular, fitting a calibration transformation and evaluating conformal scores on the same observations can require additional methodological justification. Consult the notebook and accompanying methods description before treating empirical coverage as a formal guarantee.

## Limitations

- The experiments use HAM10000; external validation on independent clinical datasets is not claimed here.
- Dataset and subgroup composition affect the interpretation of performance and coverage.
- The released notebook and outputs are research artifacts, not a clinically validated diagnostic device.
- Checkpoint availability may be limited by file-size constraints; see the repository's model documentation for the release arrangement.

## Citation

A formal citation will be added when the associated manuscript has its final bibliographic details. Until then, please cite the repository URL and the relevant manuscript/preprint when available.

## License

A repository license has not yet been selected. Until a license is added, all rights are reserved by the respective copyright holders. Do not assume the code, model weights, or data may be reused or redistributed under an open-source license.
