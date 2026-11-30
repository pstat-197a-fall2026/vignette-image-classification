
# Vignette on multilabel chest X-ray classification using a pre-trained ResNet-18 as a frozen feature extractor; created as a class project for PSTAT197A in Fall 2026.

## Contributors

Arden Chen, Clark Enge, Karla Hernandez, Kendra Martinez & Makala Mesina-Forester

## Abstract

Topics: pre-trained neural networks, feature extraction, multilabel classification, image classification, regularization tuning

Pre-trained neural networks let us reuse what a model learned on a large dataset (ImageNet) for a new, smaller image task. This vignette uses a ResNet-18 pretrained on ImageNet as a frozen feature extractor: each chest X-ray is converted into 512 features, and a separate logistic regression is fit for each of 14 findings (multilabel classification). The example data is the NIH Chest X-ray random sample from Kaggle (5,606 images), split by patient into training (3,905 images), validation (846), and test (855) sets so that no patient appears in more than one set. Regularization strength was tuned on validation macro average precision (AP), and `C = 0.003` was selected. On held-out test patients, the model reached a macro AP of 0.14, compared with a mean prevalence baseline of 0.05, and every finding scored above its baseline. Effusion and Infiltration scored highest. Absolute performance is modest, which reflects the small sample, labels mined from radiology report text, and features learned from everyday photos rather than X-rays.

## Repository Contents

-   `data/` - Sample data for the vignette.
    -   `sample_labels.csv` -Metadata for the 5,606 sampled X-rays: image filename, finding labels (multiple findings separated by `|`), patient ID, age, sex, view position, and original image size.
-   `img/` - Figures saved by the script.
    -   `fig-test-ap.png` - Test AP for each finding compared with its prevalence (random-ranking) baseline.
-   `notebooks/` - Jupyter notebooks.
    -   `report.ipynb` - The primary vignette. Walks step by step through matching images to labels, splitting by patient, extracting ResNet-18 features, tuning the logistic regression, and evaluating on test patients.
    -   `scratchwork.ipynb` - Exploratory draft notebook used while building the vignette; kept for reference and not needed to reproduce the results.
-   `outputs/` - Saved results so the expensive steps do not need to be rerun.
    -   `mlflow_artifacts/` - Files logged by MLflow for each run: per-finding metrics tables, the train/validation/test split manifest, the label order, and the saved scikit-learn pipeline (scaler + 14 logistic regressions).
    -   `resnet18_imagenet1k_v1.npz` - Cached 512-dimensional ResNet-18 features for all 5,606 images, with their image IDs. The notebook loads this instead of re-extracting features.
    -   `tracking.db` - SQLite database where MLflow records each run's parameters (such as `C`) and metrics (such as validation and test macro AP).
-   `scripts/` - Standalone code.
    -   `vignette-script.py` - Annotated script that reproduces every result in `report.ipynb` end to end and saves the figures to `img/`.

## Instructions for Use

1. Install the Python dependencies: `python -m pip install ipykernel numpy pandas matplotlib pillow scikit-learn "mlflow>=3,<4"`
2. Install `torch` and `torchvision` using the [PyTorch installer](https://pytorch.org/get-started/locally/) (choose a CUDA build to use a GPU).
3. Download the [NIH Chest X-ray sample](https://www.kaggle.com/datasets/nih-chest-xrays/sample) from Kaggle and place the `images/` folder (all 5,606 PNGs) directly inside `data/`, so the images are in `data/images/`. (Optional if you only want to rerun the model: the cached features in `outputs/` are used instead.)
4. Open `notebooks/report.ipynb` and run the cells in order from the repo root or from `notebooks/`. If `outputs/resnet18_imagenet1k_v1.npz` is present, feature extraction is skipped and the cached features are loaded.
5. Or run the annotated script from the repo root: `python scripts/vignette-script.py`. Add `--no-mlflow` to reproduce the results without adding new runs to `outputs/tracking.db`.

## Reference List For Further Learning

[Multiclass and multilabel algorithms](https://scikit-learn.org/0.15/modules/multiclass.html)

[Residual Networks (ResNet) - Deep Learning](https://www.geeksforgeeks.org/deep-learning/residual-networks-resnet-deep-learning/)

[Fine-Tuning a Pre-Trained ResNet-18 Model for Image Classification on Custom Dataset with PyTorch](https://medium.com/@imabhi1216/fine-tuning-a-pre-trained-resnet-18-model-for-image-classification-on-custom-dataset-with-pytorch-02df12e83c2c)
