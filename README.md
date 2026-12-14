# HAM10000 Conformal Prediction

A multimodal deep-learning and conformal-prediction research project for skin-lesion classification and clinical triage using the HAM10000 dataset.

## Project status

This public repository contains the research notebook and will preserve the experiment exports used in the associated manuscript. The repository is being populated from the original Kaggle/Windows experiment directory. Some large model checkpoints may be distributed through Git LFS or a separate research-data repository.

> **Research-use notice:** This is an experimental research implementation, not a clinically validated diagnostic device. Predictions must not be used to make clinical decisions.

## Method overview

The notebook combines dermatoscopic images and clinical metadata using two ImageNet-pretrained image backbones:

- ConvNeXt-Tiny
- Swin-Tiny

The multimodal models use age (including a missingness indicator), sex, and anatomical localization as clinical metadata. Images are processed at 224 × 224 pixels. The training pipeline uses lesion-grouped data partitioning and five-fold cross-validation.

The main multimodal experiment comprises five ConvNeXt-Tiny fold models and five Swin-Tiny fold models (10 model runs). The notebook also includes Fold-0 vision-only ablation runs. Evaluation uses lesion-level aggregation and four-view test-time augmentation.

The conformal methods investigated include:

- Least Ambiguous Classification (LAC)
- Adaptive Prediction Sets (APS)
- Regularized Adaptive Prediction Sets (RAPS)
- Mondrian/class-conditional conformal prediction

Additional analyses include discrimination and probability calibration, per-class performance and coverage, calibration-size sensitivity, triage comparisons, noisy calibration, and subgroup audits.

## Dataset and split

This project uses HAM10000, which contains 10,015 dermatoscopic images from seven diagnostic categories. The notebook checks for 7,470 unique lesion identifiers and constructs lesion-grouped partitions:

| Partition | Unique lesions |
|---|---:|
| OOF/train-validation pool | 6,403 |
| Untouched test set | 1,067 |
| Total | 7,470 |

The OOF predictions are assembled from the held-out fold predictions across five lesion-grouped folds. The test set remains separate from those OOF predictions.

**The original HAM10000 images are not redistributed in this repository.** Obtain the dataset independently from its source and review the current data-use terms before using it. The split manifest is provided as metadata; image paths are environment-specific and are intentionally omitted from the portable repository copy.

Dataset source: [Harvard Dataverse — HAM10000](https://doi.org/10.7910/DVN/DBW86T).

Recommended dataset publication citation:

Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161. https://doi.org/10.1038/sdata.2018.161

## Environment

The reported Kaggle execution environment was:

| Component | Version |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| torchvision | 0.26.0+cu130 |
| scikit-learn | 1.6.1 |
| GPU | NVIDIA Tesla T4 |

These are the versions reported by the experiment runtime, not a complete dependency lockfile. See `requirements.txt` for the initial list of non-PyTorch Python dependencies. Kaggle may provide the CUDA-enabled PyTorch packages in its preconfigured runtime.

## Running the notebook

1. Obtain HAM10000 independently and make the image folders and metadata CSV available in your environment.
2. Open `notebooks/research-methodology-89-60.ipynb` in Kaggle or a compatible Jupyter environment.
3. Update the dataset input path. The original notebook uses a Kaggle path under `/kaggle/input/datasets/kmader/skin-cancer-mnist-ham10000`.
4. Run the notebook cells in order. The original notebook writes intermediate artifacts to `/kaggle/working` and uses a temporary image cache under `/tmp/ham224`.
5. Review the generated files and compare them with the released tables and figures.

A CUDA-capable GPU is recommended for model training. Re-running the full training workflow requires substantial compute and storage.

## Repository artifacts

The repository is organized to contain:

- `notebooks/`: original research notebook
- `configs/`: post-processing/deployment configuration
- `data/`: portable lesion-grouped split manifest (not the source images)
- `models/checkpoints/`: selected model checkpoints and deployment bundle
- `outputs/predictions/`: OOF/test prediction exports and calibrated/conformal arrays
- `outputs/cache/`: cached fold-level prediction arrays
- `outputs/raw/`: raw cell-level CSV experiment outputs
- `outputs/early_pipeline/`: earlier/intermediate analysis CSV exports
- `tables/`: the 12 publication tables in CSV format
- `figures/`: the four main publication figures
- `figures/supplementary/`: additional architecture, confusion-matrix, Grad-CAM, and diagnostic figures

### Checkpoint scope

The currently available individual checkpoints are the Fold-0 ConvNeXt-Tiny and Fold-0 Swin-Tiny models. The file `ham10000_conformal_ensemble_bundle.pt` contains those Fold-0 model state dictionaries together with metadata and Mondrian quantiles, as exported by the notebook. **It is not the complete set of all ten fold-specific model checkpoints.** Cached fold-level probability arrays are prediction artifacts, not model weights.

## Statistical calibration note

In the current notebook's later analysis block, temperature scaling is fitted using all 6,403 OOF lesion labels. The resulting temperature-scaled OOF probabilities are then reused to compute conformal calibration quantiles. The RAPS configuration is also selected using resampling within the OOF pool.

This reuse of observations for fitting/tuning and conformal quantile estimation requires careful statistical treatment. The standard split-conformal finite-sample guarantee does not automatically follow merely because the base predictions are out-of-fold. The reported coverage should therefore be described as empirical unless the procedure is revised or a suitable theoretical justification is established. Do not interpret this repository's current calibration pipeline as establishing a formal coverage guarantee without that review.

## Limitations

- The experiments use HAM10000; independent external validation on another clinical dataset is not included.
- Dataset composition and small subgroup sample sizes affect the interpretation of subgroup estimates.
- Conformal prediction sets quantify a form of statistical uncertainty under assumptions; they do not establish clinical safety.
- Reproducibility depends on the exact data version, split manifest, preprocessing, software stack, model states, and random seeds.

## Citation

A manuscript citation will be added when the associated paper has final bibliographic details. Until then, cite the repository URL and the HAM10000 dataset publication above.

## License

No repository-wide license has been selected yet. Until a license is added, all rights are reserved by the respective copyright holders. This repository does not grant rights to the HAM10000 dataset or third-party components. Review the dataset and dependency terms separately before reuse or redistribution.
