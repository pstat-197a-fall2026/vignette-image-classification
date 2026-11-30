# vignette-image-classification

Image classification using pre-trained neural networks with application to chest X-ray images. This vignette shows how to use a pre-trained ResNet-18 as a frozen feature extractor for multilabel chest X-ray classification, using a 5,606-image sample of the NIH Chest X-ray dataset.

## Contributors

Arden Chen, Clark Enge, Karla Hernandez, Kendra Martinez & Makala Mesina-Forester

## Abstract

Topics: pre-trained neural networks, feature extraction, multilabel classification, image classification, regularization tuning

Pre-trained neural networks let us reuse what a model learned on a large dataset (ImageNet) for a new, smaller image task. This vignette uses a ResNet-18 pretrained on ImageNet as a frozen feature extractor: each chest X-ray is converted into 512 features, and a separate logistic regression is fit for each of 14 findings (multilabel classification). The example data is the NIH Chest X-ray random sample from Kaggle (5,606 images), split by patient into training (3,905 images), validation (846), and test (855) sets so that no patient appears in more than one set. Regularization strength was tuned on validation macro average precision (AP), and `C = 0.003` was selected. On held-out test patients, the model reached a macro AP of 0.14, compared with a mean prevalence baseline of 0.05, and every finding scored above its baseline. Effusion and Infiltration scored highest. Absolute performance is modest, which reflects the small sample, labels mined from radiology report text, and features learned from everyday photos rather than X-rays.

## Repository Contents

-   `data/` -
    -   `sample_labels.csv` -
-   `notebooks/` -
    -   `report.ipynb` -
    -   `scratchwork.ipynb` -
-   `outputs/` -
    -   `mlflow_artifacts` -
        -   `resnet18_imagenet1k_v1.npz` -
        -   `tracking.db` - 

## Reference List For Further Learning

[Multiclass and multilabel algorithms](https://scikit-learn.org/0.15/modules/multiclass.html)

[Residual Networks (ResNet) - Deep Learning](https://www.geeksforgeeks.org/deep-learning/residual-networks-resnet-deep-learning/)

[Fine-Tuning a Pre-Trained ResNet-18 Model for Image Classification on Custom Dataset with PyTorch](https://medium.com/@imabhi1216/fine-tuning-a-pre-trained-resnet-18-model-for-image-classification-on-custom-dataset-with-pytorch-02df12e83c2c)
