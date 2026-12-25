# Inventory Monitoring with Image Classification

Counting the items in warehouse bins from photos. Two pretrained networks, VGG-16 and ResNet-50, are fine-tuned on a subset of the Amazon Bin Image Dataset, compared with a random baseline, and deployed to both single-model and multi-model SageMaker endpoints.

*Lukasz Korona, capstone project of the Udacity AWS Machine Learning Engineer Nanodegree, July 2023*

## Contents

| File | Description |
|--|--|
| [sagemaker.ipynb](sagemaker.ipynb) | Main notebook: data preparation, baseline, training, evaluation and deployment |
| [code/train.py](code/train.py) | Training script for both architectures |
| [code/inferencevgg.py](code/inferencevgg.py) | Inference script for VGG-16 |
| [code/inferenceresnet.py](code/inferenceresnet.py) | Inference script for ResNet-50 |
| [proposal.pdf](proposal.pdf) | Project proposal |
| [report.pdf](report.pdf) | Final report |

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|--|--|--|--|--|
| Random baseline | - | 0.201 | 0.201 | 0.201 |
| VGG-16 | 28.3% | 0.294 | 0.285 | 0.262 |
| ResNet-50 | **32.3%** | **0.366** | **0.313** | **0.302** |

Precision, recall and F1-score are averages over the five classes on the test set. The baseline assigns classes at random, according to how common each class is.

F1-score by number of items in the bin:

| Model | 1 | 2 | 3 | 4 | 5 |
|--|--|--|--|--|--|
| Random baseline | 0.144 | 0.234 | 0.226 | 0.222 | 0.178 |
| VGG-16 | 0.339 | 0.309 | 0.327 | 0.039 | 0.298 |
| ResNet-50 | 0.408 | 0.340 | 0.356 | 0.331 | 0.077 |

Both models beat the baseline on average, and ResNet-50 is the better of the two. Each has one weak class, though: VGG-16 almost never recognises bins with four items, and ResNet-50 almost never recognises bins with five.

Accuracy is still low in absolute terms. The goal was a working end-to-end pipeline within a limited budget, not a production-ready model.

## Dataset

The [Amazon Bin Image Dataset](https://registry.opendata.aws/amazon-bin-imagery/) contains over 500,000 photos of bins in Amazon fulfilment centres. This project uses 10,441 of them, showing one to five items each:

| Items in bin | 1 | 2 | 3 | 4 | 5 |
|--|--|--|--|--|--|
| Images | 1,228 | 2,299 | 2,666 | 2,373 | 1,875 |

The images are split class by class into training (80%), validation (10%) and test (10%) sets, so the class balance is the same in each.

## Approach

**Preprocessing:** images are randomly cropped and resized to 112x112 pixels and normalised. Training images are also flipped horizontally at random.

**Models:** all pretrained layers are frozen, and the final layer is replaced with a trainable head:

```
Linear(in_features, 512) -> ReLU -> Linear(512, 5)
```

**Training:** both models use the same settings, with no hyperparameter tuning.

| Setting | Value |
|--|--|
| Optimizer | SGD with a momentum of 0.9 |
| Learning rate | 0.0034 |
| Batch size | 64 |
| Epochs | 15 |
| Instance | `ml.g4dn.xlarge` |
| Billable time | 854 s (VGG-16), 784 s (ResNet-50) |

One script trains both networks. Its `--arch` argument (`vgg` or `resnet`) selects the architecture and the matching inference script, which is packaged with the model as `inference.py`.

## Deployment

The notebook deploys the models in two ways:

1. **Separate endpoints:** one `ml.m5.large` instance for each model.
2. **Multi-model endpoint:** both models share one `ml.c5.xlarge` instance, and each request selects a model:

```python
response = predictor.predict(image, target_model="/resnet")
number_of_items = np.argmax(response[0]) + 1
```

Class indices start at 0, so index 0 means one item. For the sample image, every endpoint returned index 0.

## Requirements

- An AWS account with a SageMaker execution role, S3 access and quota for `ml.g4dn.xlarge` training instances
- The notebook ran with the `Python 3 (Data Science)` kernel, and the jobs with PyTorch 1.13.1 and Python 3.9
- Python packages: `sagemaker`, `boto3`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `Pillow`, `tqdm` and `requests`

PyTorch is only needed inside the training and inference containers, which already include it.

## Running the project

1. Get `file_list.json`, which lists the images to download for each class. It came with the Udacity starter code and is not included in this repository. Place it next to the notebook.
2. Create an S3 bucket and replace `finalprojectlukaszkorona` in the notebook with its name. Update the local path in the `aws s3 cp` command as well.
3. Replace the test image URL and the hard-coded endpoint names with your own.
4. Run the notebook from top to bottom. Downloading the images took about 18 minutes in the original run.

If you retrain the models, update the metric values in the benchmarking section, because they were copied in by hand.

**Costs:** endpoints are billed until they are deleted. The notebook includes cells that delete all of them.

## Known limitations

- Validation, test and inference images also go through a random crop. This can cut items out of the picture, which matters when the task is to count them, and it makes predictions vary between runs.
- The inference scripts hard-code 512 units, so they have to be edited if you train with a different value.

## Possible improvements

- Resize the whole image instead of cropping it, and use a higher resolution.
- Tune the learning rate and the number of units, and train for longer with early stopping.
- Use more of the dataset, and unfreeze some of the pretrained layers.
