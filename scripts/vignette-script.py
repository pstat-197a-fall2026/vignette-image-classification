"""
vignette-script.py

End-to-end script that replicates every result in notebooks/report.ipynb:
multilabel chest X-ray classification using a frozen, ImageNet-pretrained
ResNet-18 as a feature extractor and one logistic regression per finding.

Expected results (from the recorded run):
    split sizes           = train 3905, validation 846, test 855
    selected C            = 0.003
    validation macro AP   = 0.1322
    test macro AP         = 0.1394 (printed as 0.1395 after rounding the mean)
    test mean prevalence  = 0.0518

Usage (from the repo root):
    python scripts/vignette-script.py              # full run, logs to MLflow
    python scripts/vignette-script.py --no-mlflow  # same results, nothing logged

Requirements: see README "Instructions for Use". The images in data/images/
and the torch/torchvision packages are only needed if the feature cache
outputs/resnet18_imagenet1k_v1.npz does not exist (it is included in the repo).
"""

# =============================================================================
# 0. Imports
# =============================================================================
import argparse  # reads the optional --no-mlflow flag from the command line
from pathlib import Path  # builds file paths that work on Windows, macOS, and Linux
from time import perf_counter  # times feature extraction to estimate the total runtime

import matplotlib  # plotting library; configured on the next line before pyplot loads

matplotlib.use("Agg")  # draw figures to files instead of opening windows (works without a display)
import matplotlib.pyplot as plt  # makes the sample X-ray and test AP figures
import numpy as np  # arrays for the feature matrix
import pandas as pd  # data frames for the label table and results
from PIL import Image  # opens the PNG X-ray images
from sklearn.linear_model import LogisticRegression  # the per-finding binary classifier
from sklearn.metrics import average_precision_score  # AP, the evaluation metric
from sklearn.model_selection import GroupShuffleSplit  # random split that keeps patients together
from sklearn.multiclass import OneVsRestClassifier  # fits one classifier per finding (multilabel)
from sklearn.pipeline import make_pipeline  # chains scaling and classification into one model
from sklearn.preprocessing import StandardScaler  # standardizes each feature using training data

# torch/torchvision are imported inside extract_features() so the script can
# run from the cached features without installing PyTorch.


# =============================================================================
# 1. Paths, settings, and device            (notebook section 1)
# =============================================================================
REPO_DIR = Path(__file__).resolve().parents[1]  # repo root: this file lives in scripts/
DATA_DIR = REPO_DIR / "data"  # folder holding the CSV and the images/ folder
LABELS_PATH = DATA_DIR / "sample_labels.csv"  # one row per image with its findings
IMAGES_DIR = DATA_DIR / "images"  # the 5,606 PNGs downloaded from Kaggle
OUTPUT_DIR = REPO_DIR / "outputs"  # feature cache and MLflow tracking store
IMG_DIR = REPO_DIR / "img"  # figures saved by this script
CACHE_PATH = OUTPUT_DIR / "resnet18_imagenet1k_v1.npz"  # cached 512-d ResNet features

SEED = 1  # split seed; chosen so every finding has positives in every split
C_VALUES = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 1.0, 10.0]  # regularization grid
BATCH_SIZE = 8  # images per forward pass during feature extraction
FEATURE_COUNT = 512  # ResNet-18 outputs 512 features once its final layer is removed
WEIGHTS_NAME = "IMAGENET1K_V1"  # name of the pretrained ResNet-18 weights
EXPERIMENT_NAME = "nih-xray-multilabel"  # MLflow experiment shared with the notebook

FINDINGS = [  # the 14 findings, in the column order used everywhere below
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
    "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule",
    "Pleural_Thickening", "Pneumonia", "Pneumothorax",
]

MODEL_PARAMS = {  # settings recorded with every MLflow run (same as the notebook)
    "backbone": "resnet18",
    "weights": WEIGHTS_NAME,
    "split_seed": SEED,
    "solver": "lbfgs",
    "max_iter": 1000,
    "class_weight": "none",
    "feature_scaling": "StandardScaler",
}


def check_inputs():
    """Fail early with a clear message if required files are missing."""
    if not LABELS_PATH.is_file():  # the label CSV is always required
        raise FileNotFoundError(f"Missing {LABELS_PATH}.")
    images_needed = not CACHE_PATH.is_file()  # images are only needed to rebuild the cache
    if images_needed and not IMAGES_DIR.is_dir():  # no cache and no images: cannot continue
        raise FileNotFoundError(f"No feature cache; place the 5,606 PNGs in {IMAGES_DIR}.")
    return images_needed  # later steps use this to skip image checks when cached


# =============================================================================
# 2. Load, clean, and validate the label table   (notebook section 2)
# =============================================================================
def load_labels(images_needed):
    """Read the label CSV, validate it, and attach each image's file path."""
    labels = pd.read_csv(LABELS_PATH, dtype={"Patient ID": str})  # keep IDs as text (leading zeros)
    labels.columns = labels.columns.str.strip()  # remove stray spaces from column names

    required = ["Patient ID", "Image Index", "Finding Labels"]  # columns the analysis uses
    for column in required:  # clean each required column
        labels[column] = labels[column].str.strip().replace("", pd.NA)  # blank strings -> missing
    if labels[required].isna().any().any():  # any missing value would break later steps
        raise ValueError("Missing patient ID, image filename, or finding label.")

    labels["Finding Labels"] = labels["Finding Labels"].map(  # normalize "B|A|A" -> "A|B"
        lambda value: "|".join(sorted({label.strip() for label in value.split("|")}))
    )

    observed = set(labels["Finding Labels"].str.split("|").explode())  # every label that appears
    unexpected = observed - {*FINDINGS, "No Finding"}  # anything outside the known 15 labels
    if unexpected:  # stop if the CSV contains labels we do not model
        raise ValueError(f"Unexpected finding labels: {sorted(unexpected)}")

    conflicts = labels["Finding Labels"].str.contains("No Finding", regex=False) & (
        labels["Finding Labels"] != "No Finding"
    )  # rows that say "No Finding" and also list a finding
    if conflicts.any():  # those rows would be contradictory
        raise ValueError("'No Finding' is combined with another finding.")

    labels = labels.drop_duplicates().reset_index(drop=True)  # drop exact duplicate rows
    if labels["Image Index"].duplicated().any():  # each image must have exactly one row
        raise ValueError("Multiple metadata rows remain for the same image.")

    labels["image_path"] = labels["Image Index"].map(lambda name: IMAGES_DIR / name)  # full PNG path
    if images_needed:  # only check files on disk when we will actually read them
        missing = ~labels["image_path"].map(Path.is_file)  # True where the PNG is absent
        if missing.any():  # report how many are missing and the first one
            raise FileNotFoundError(
                f"{missing.sum():,} labeled images are missing from {IMAGES_DIR}. "
                f"First missing file: {labels.loc[missing, 'Image Index'].iloc[0]}"
            )

    print(f"Matched {len(labels):,} images from {labels['Patient ID'].nunique():,} patients.")
    return labels  # cleaned table, one row per image


def save_sample_xray(labels):
    """Save the first image with its findings as the title (notebook's sample plot)."""
    row = labels.iloc[0]  # first image in the table, the same one the notebook shows
    if not row["image_path"].is_file():  # images are optional when the cache exists
        print("Skipping sample X-ray figure (images not downloaded).")
        return
    IMG_DIR.mkdir(exist_ok=True)  # create img/ if needed
    with Image.open(row["image_path"]) as image:  # open the PNG and close it afterward
        plt.imshow(image.convert("L"), cmap="gray")  # show it as grayscale
    plt.title(row["Finding Labels"])  # findings recorded for this image
    plt.axis("off")  # hide axis ticks for an image
    plt.savefig(IMG_DIR / "fig-sample-xray.png", dpi=150, bbox_inches="tight")  # write file
    plt.close()  # free the figure
    print("Saved", IMG_DIR / "fig-sample-xray.png")


# =============================================================================
# 3. Encode findings and split by patient       (notebook section 3)
# =============================================================================
def split_by_patient(labels):
    """One 0/1 column per finding, then a 70/15/15 split with no patient overlap."""
    targets = labels["Finding Labels"].str.get_dummies(sep="|")[FINDINGS]  # drops "No Finding"
    patients = labels["Patient ID"]  # group key: all of a patient's images stay together

    train_idx, held_idx = next(  # first split: 70% of patients train, 30% held out
        GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
        .split(targets, groups=patients)
    )
    val_pos, test_pos = next(  # second split: held-out patients halved into val and test
        GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
        .split(targets.iloc[held_idx], groups=patients.iloc[held_idx])
    )
    splits = {  # row positions for each partition
        "train": train_idx,
        "validation": held_idx[val_pos],  # map positions back to rows of the full table
        "test": held_idx[test_pos],
    }

    for split, idx in splits.items():  # each finding needs both 0s and 1s in every split
        counts = targets.iloc[idx].sum()  # positive images per finding in this split
        if ((counts == 0) | (counts == len(idx))).any():  # all-0 or all-1 can't be fit/scored
            raise ValueError(f"At least one finding is missing a class in {split}.")

    patient_sets = [set(patients.iloc[idx]) for idx in splits.values()]  # patients per split
    if sum(map(len, patient_sets)) != patients.nunique():  # overlap would double-count someone
        raise ValueError("Patient overlap across splits.")

    positive_patients = pd.DataFrame({  # patients with at least one positive image, per finding
        split: targets.iloc[idx].groupby(patients.iloc[idx]).max().sum()
        for split, idx in splits.items()
    })

    print({split: len(idx) for split, idx in splits.items()})  # expect 3905 / 846 / 855
    print(positive_patients.sort_values("test").to_string())  # same table as the notebook
    return targets, splits


# =============================================================================
# 4. Extract or load frozen ResNet-18 features  (notebook section 4)
# =============================================================================
def extract_features(labels, image_ids):
    """Run every image through ResNet-18 (final layer removed) and cache the result."""
    import torch  # deep learning library; only needed when rebuilding the cache
    from torch import nn  # provides nn.Identity to replace the classification layer
    from torchvision.models import ResNet18_Weights, resnet18  # pretrained model and weights

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU if available
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
    weights = ResNet18_Weights[WEIGHTS_NAME]  # ImageNet weights
    preprocess = weights.transforms()  # resize/crop/normalize exactly as the weights expect

    backbone = resnet18(weights=weights)  # load pretrained ResNet-18
    backbone.fc = nn.Identity()  # drop the 1000-class head; output is the 512-d feature vector
    backbone = backbone.to(device).eval()  # move to device; eval() fixes batch-norm statistics

    paths = labels["image_path"].tolist()  # image files in label-table order
    features = np.empty((len(paths), FEATURE_COUNT), dtype=np.float32)  # preallocate output
    started = perf_counter()  # start timer

    for start in range(0, len(paths), BATCH_SIZE):  # process images in batches
        stop = min(start + BATCH_SIZE, len(paths))  # last batch may be smaller
        tensors = []  # preprocessed images for this batch
        for path in paths[start:stop]:  # load each image in the batch
            with Image.open(path) as image:  # open and automatically close the PNG
                tensors.append(preprocess(image.convert("RGB")))  # 3 channels, as ResNet expects
        with torch.inference_mode():  # no gradients: faster and uses less memory
            batch = backbone(torch.stack(tensors).to(device)).cpu().numpy()  # forward pass
        if batch.shape != (stop - start, FEATURE_COUNT) or not np.isfinite(batch).all():
            raise ValueError(f"Invalid features for images {start} through {stop - 1}.")
        features[start:stop] = batch  # store this batch's features
        if stop == 128:  # after 128 images, project the total runtime
            minutes = (perf_counter() - started) * len(paths) / stop / 60
            print(f"Estimated total extraction time: {minutes:.1f} minutes")

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)  # make sure outputs/ exists
    partial_path = CACHE_PATH.with_suffix(".partial.npz")  # write to a temp file first...
    np.savez_compressed(partial_path, features=features, image_ids=image_ids)
    partial_path.replace(CACHE_PATH)  # ...then rename, so a crash never leaves a broken cache
    print("Saved features to", CACHE_PATH)


def load_features(labels):
    """Return the (n_images, 512) feature matrix aligned to the label table."""
    image_ids = labels["Image Index"].to_numpy(dtype=str)  # filenames identify each row
    if not CACHE_PATH.is_file():  # first run (or cache deleted): build it
        extract_features(labels, image_ids)

    with np.load(CACHE_PATH, allow_pickle=False) as cache:  # allow_pickle=False for safety
        cached_features = cache["features"]  # the feature matrix
        cached_ids = pd.Index(cache["image_ids"])  # filenames in the cache's row order

    if not cached_ids.is_unique or cached_features.shape != (len(cached_ids), FEATURE_COUNT):
        raise ValueError(f"Invalid feature cache: {CACHE_PATH}. Delete it and rerun.")

    positions = cached_ids.get_indexer(image_ids)  # cache row for each label-table row (-1 = missing)
    if len(cached_ids) != len(image_ids) or (positions < 0).any():  # cache must match exactly
        raise ValueError(f"The cached IDs do not match this dataset. Rebuild {CACHE_PATH}.")

    X = cached_features[positions]  # reorder cache rows to match the label table
    if not np.isfinite(X).all():  # NaN/inf would break the classifiers
        raise ValueError(f"Nonfinite features found in {CACHE_PATH}. Rebuild the cache.")
    print("Feature matrix:", X.shape)  # expect (5606, 512)
    return X


# =============================================================================
# 5. Set up MLflow tracking                     (notebook section 5)
# =============================================================================
def setup_mlflow():
    """Point MLflow at outputs/tracking.db and select the experiment."""
    import mlflow  # experiment tracking; only imported when logging is on

    OUTPUT_DIR.mkdir(exist_ok=True)  # make sure outputs/ exists
    mlflow.set_tracking_uri(f"sqlite:///{(OUTPUT_DIR / 'tracking.db').as_posix()}")  # local DB
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:  # create it on the first run
        mlflow.create_experiment(
            EXPERIMENT_NAME,
            artifact_location=(OUTPUT_DIR / "mlflow_artifacts").as_uri(),  # artifacts on disk
        )
    mlflow.set_experiment(EXPERIMENT_NAME)  # later runs are recorded under this experiment
    return mlflow  # pass the module along so other steps can log


# =============================================================================
# 6. Tune regularization strength C             (notebook section 5)
# =============================================================================
def tune_c(X, targets, splits, mlflow=None):
    """Fit one pipeline per C on train; compare per-finding AP on validation."""
    X_train, X_val = X[splits["train"]], X[splits["validation"]]  # feature rows per split
    y_train = targets.iloc[splits["train"]]  # 0/1 targets for training images
    y_val = targets.iloc[splits["validation"]]  # 0/1 targets for validation images
    print("Training features and targets:", X_train.shape, y_train.shape)

    models_by_c = {}  # fitted pipeline for each C
    tables = []  # per-finding scores for each C

    for c in C_VALUES:  # try every regularization strength (smaller C = stronger)
        model = make_pipeline(  # scaler is fit on training data only, inside the pipeline
            StandardScaler(),
            OneVsRestClassifier(LogisticRegression(C=c, solver="lbfgs", max_iter=1000)),
        )
        model.fit(X_train, y_train)  # fits 14 logistic regressions, one per finding

        scores = pd.DataFrame({  # per-finding results for this C
            "finding": FINDINGS,
            "C": c,
            "train_positives": y_train.sum().to_numpy(),  # positive training images
            "val_positives": y_val.sum().to_numpy(),  # positive validation images
            "val_prevalence": y_val.mean().to_numpy(),  # AP of a random guesser
            "train_ap": average_precision_score(  # AP on data the model was fit to
                y_train, model.predict_proba(X_train), average=None
            ),
            "val_ap": average_precision_score(  # AP on unseen validation patients
                y_val, model.predict_proba(X_val), average=None
            ),
        })
        scores["train_val_gap"] = scores["train_ap"] - scores["val_ap"]  # large gap = overfitting

        if mlflow is not None:  # record the run unless --no-mlflow was given
            with mlflow.start_run(run_name=f"resnet18-logreg-C-{c:g}"):
                mlflow.log_params({**MODEL_PARAMS, "C": c})  # settings for this run
                metrics = {  # macro AP = unweighted mean over the 14 findings
                    "train_macro_ap": float(scores["train_ap"].mean()),
                    "val_macro_ap": float(scores["val_ap"].mean()),
                }
                for row in scores.itertuples(index=False):  # plus one metric per finding
                    metrics[f"train_ap_{row.finding.lower()}"] = float(row.train_ap)
                    metrics[f"val_ap_{row.finding.lower()}"] = float(row.val_ap)
                mlflow.log_metrics(metrics)  # save all metrics
                mlflow.log_text(scores.to_csv(index=False), "per_label_metrics.csv")  # save table

        tables.append(scores)  # keep results for the summary
        models_by_c[c] = model  # keep the fitted model for test evaluation

    tuning_results = pd.concat(tables, ignore_index=True)  # all C values in one table
    summary = (
        tuning_results.groupby("C", as_index=False)  # one row per C
        .agg(
            train_macro_ap=("train_ap", "mean"),
            val_macro_ap=("val_ap", "mean"),
            mean_gap=("train_val_gap", "mean"),
        )
        .sort_values(["val_macro_ap", "C"], ascending=[False, True])  # best first; ties -> smaller C
    )

    print(summary.round(4).to_string())  # expect C = 0.003 first, val macro AP 0.1322
    print(tuning_results.pivot(index="finding", columns="C", values="val_ap").round(4).to_string())
    return summary, models_by_c


# =============================================================================
# 7. Evaluate selected model on test patients   (notebook section 6)
# =============================================================================
def evaluate_on_test(X, targets, labels, splits, summary, models_by_c, mlflow=None):
    """Score the test patients with the best-C model and report per-finding AP."""
    selected_c = float(summary.iloc[0]["C"])  # top row = highest validation macro AP
    selected_model = models_by_c[selected_c]  # the already-fitted pipeline for that C
    test_idx = splits["test"]  # rows belonging to test patients

    X_test = X[test_idx]  # test features
    y_test = targets.iloc[test_idx]  # test targets
    test_patients = labels.iloc[test_idx]["Patient ID"].to_numpy()  # patient for each test image

    test_scores = selected_model.predict_proba(X_test)  # predicted probability per finding
    positive_patients = y_test.groupby(test_patients).max().sum()  # patients with each finding

    test_results = pd.DataFrame({  # one row per finding
        "finding": y_test.columns.tolist(),
        "test_positive_images": y_test.sum().to_numpy(),
        "test_positive_patients": positive_patients.to_numpy(),
        "test_prevalence": y_test.mean().to_numpy(),  # baseline AP for a random ranking
        "test_ap": average_precision_score(y_test, test_scores, average=None),
    })

    print("Selected C:", selected_c)  # expect 0.003
    print("Test macro AP:", round(test_results["test_ap"].mean(), 4))  # expect ~0.1394
    print("Test macro prevalence:", round(test_results["test_prevalence"].mean(), 4))  # 0.0518
    print(test_results.sort_values("test_ap", ascending=False).round(4).to_string())

    if mlflow is not None:  # log the final model and its results
        split_manifest = pd.concat(  # which split every image was assigned to
            [
                labels.iloc[idx][["Image Index", "Patient ID"]].assign(split=name)
                for name, idx in splits.items()
            ],
            ignore_index=True,
        )
        with mlflow.start_run(run_name="resnet18-logreg-selected-test") as run:
            mlflow.log_params({  # settings plus how the model was chosen
                **MODEL_PARAMS,
                "C": selected_c,
                "selection_metric": "validation_macro_ap",
                "test_images": len(y_test),
            })
            mlflow.log_metrics({  # headline numbers
                "val_macro_ap": float(summary.iloc[0]["val_macro_ap"]),
                "test_macro_ap": float(test_results["test_ap"].mean()),
                "test_macro_prevalence": float(test_results["test_prevalence"].mean()),
            })
            for row in test_results.itertuples(index=False):  # per-finding test AP
                mlflow.log_metric(f"test_ap_{row.finding.lower()}", float(row.test_ap))
            mlflow.log_text(test_results.to_csv(index=False), "test_metrics.csv")
            mlflow.log_text(split_manifest.to_csv(index=False), "split_manifest.csv")
            mlflow.log_dict({"label_order": y_test.columns.tolist()}, "labels.json")  # column order
            model_info = mlflow.sklearn.log_model(  # save the whole pipeline (scaler + 14 models)
                selected_model, name="classifier", serialization_format="cloudpickle"
            )
        print("MLflow run ID:", run.info.run_id)
        print("Saved model URI:", model_info.model_uri)

        # 8. Reload the saved model and verify it   (notebook "Reload the fitted pipeline")
        reloaded = mlflow.sklearn.load_model(model_info.model_uri)  # load from the MLflow store
        np.testing.assert_allclose(  # same output, allowing for float32 rounding noise
            reloaded.predict_proba(X_test[:5]), test_scores[:5], rtol=1e-5
        )
        print("Reloaded model matches the saved run on the first five test images.")

    return test_results


def save_test_ap_figure(test_results):
    """Bar chart of test AP vs. the prevalence baseline for each finding."""
    IMG_DIR.mkdir(exist_ok=True)  # create img/ if needed
    ordered = test_results.sort_values("test_ap")  # lowest at bottom, highest at top
    y = np.arange(len(ordered))  # one bar position per finding
    fig, ax = plt.subplots(figsize=(7, 5))  # new figure
    ax.barh(y, ordered["test_ap"], color="#3b6ea8", label="Test AP")  # model AP
    ax.scatter(ordered["test_prevalence"], y, color="#d1495b", zorder=3,
               label="Prevalence (random baseline)")  # what a random ranking would score
    ax.set_yticks(y, ordered["finding"])  # finding names on the y axis
    ax.set_xlabel("Average precision")  # x axis label
    ax.set_title("Test AP by finding vs. prevalence baseline")  # figure title
    ax.legend(loc="lower right")  # explain bar vs. dot
    fig.tight_layout()  # keep labels from being cut off
    fig.savefig(IMG_DIR / "fig-test-ap.png", dpi=150)  # write file
    plt.close(fig)  # free the figure
    print("Saved", IMG_DIR / "fig-test-ap.png")


# =============================================================================
# Run everything
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])  # command-line options
    parser.add_argument("--no-mlflow", action="store_true",
                        help="skip MLflow logging (does not add runs to outputs/tracking.db)")
    args = parser.parse_args()  # read the flags

    images_needed = check_inputs()  # step 1: confirm the data is present
    labels = load_labels(images_needed)  # step 2: clean and validate labels
    save_sample_xray(labels)  # step 2: sample image figure
    targets, splits = split_by_patient(labels)  # step 3: targets and patient-level split
    X = load_features(labels)  # step 4: ResNet features (cached or extracted)
    mlflow = None if args.no_mlflow else setup_mlflow()  # step 5: tracking (optional)
    if mlflow is not None:  # log_model/load_model live in the sklearn submodule
        import mlflow.sklearn  # noqa: F401  registers mlflow.sklearn on the module
    summary, models_by_c = tune_c(X, targets, splits, mlflow)  # step 6: choose C
    test_results = evaluate_on_test(X, targets, labels, splits, summary, models_by_c, mlflow)  # 7-8
    save_test_ap_figure(test_results)  # results figure


if __name__ == "__main__":  # run main() only when executed as a script, not when imported
    main()
