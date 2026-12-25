# Dog Breed Classification with AWS SageMaker

Fine-tuning a pretrained VGG-16 network to recognise 133 dog breeds. The project covers the full SageMaker workflow: hyperparameter tuning, training with the debugger and profiler, and deployment to a real-time endpoint.

*Lukasz Korona, Udacity AWS Machine Learning Engineer Nanodegree, June 2023*

## Contents

| File | Description |
|--|--|
| [train_and_deploy.ipynb](train_and_deploy.ipynb) | Main notebook: data upload, tuning, training, debugging and deployment |
| [train_model.py](train_model.py) | Training script, used for both tuning and single training jobs |
| [inference.py](inference.py) | Inference script used by the endpoint |
| [profiler-report.html](profiler-report.html) | SageMaker Debugger profiling report |
| `*.PNG` | Screenshots of the tuning job, training jobs and endpoint |

## Results

| Split | Images | Accuracy | Loss |
|--|--|--|--|
| Train | 6,680 | 62.5% | 1.307 |
| Validation | 835 | 62.6% | 1.355 |
| Test | 836 | **61.6%** | **1.369** |

These figures come from the final training job, after 15 epochs. The three splits score almost the same, so there is no sign of overfitting. For comparison, random guessing across 133 classes would be right less than 1% of the time.

## Dataset

The [dog breed dataset](https://s3-us-west-1.amazonaws.com/udacity-aind/dog-project/dogImages.zip) is about 1.1 GB and comes already split into `train`, `valid` and `test` folders, with one subfolder per breed. The notebook downloads it to SageMaker Studio and uploads it to S3, where each split becomes a separate training channel.

Images are randomly cropped and resized to 112x112 pixels and normalised. Training images are also flipped horizontally at random.

## Model

VGG-16 was chosen to try a different architecture from the one in the course exercises. All pretrained layers are frozen, and the last classifier layer is replaced with a small trainable head:

```
Linear(4096, units) -> ReLU -> Linear(units, 133)
```

The head is trained using SGD with a momentum of 0.9 and cross-entropy loss.

## Hyperparameter tuning

The tuning job ran 10 training jobs, two at a time, on `ml.g4dn.xlarge` instances, and minimised the test loss.

| Hyperparameter | Search space | Best value | Why it was tuned |
|--|--|--|--|
| `learning_rate` | 0.001 to 0.05 | 0.00339 | Too low makes training slow; too high can overshoot the optimum |
| `batch_size` | 16, 32, 64, 128 | 128 | Larger batches use the GPU better, but can harm training if too large |
| `units` | 128, 256, 512 | 512 | More units can improve accuracy, but take longer to train |

The best job reached a test loss of 1.369, while the worst reached 4.803.

![Hyperparameter tuning job](tuningjobb.PNG)

![Training jobs](trainingjobs.PNG)

## Debugging and profiling

The final training job ran with a debugger hook in a separate mode for each phase (train, validation and test). Loss was saved every 10, 5 and 1 steps respectively, to give a detailed view of how it changed.

| Rule | Outcome |
|--|--|
| Vanishing gradient | No issues found |
| Poor weight initialization | No issues found |
| Overfit | Rule ended with an error, so it gave no result |
| Overtraining | Rule ended with an error, so it gave no result |
| Profiler report | GPU memory increase triggered twice, low GPU utilization once |

The profiler alerts were minor. If they became frequent, a larger GPU instance or parallel data loading would be the first things to try.

## Deployment

The model is deployed with `PyTorchModel` and a custom `inference.py`, because calling `deploy()` directly on the estimator failed. The endpoint runs on a CPU instance (`ml.m5.large`), which is enough for single predictions even though the model was trained on a GPU.

![Endpoint](endpoint.PNG)

The endpoint accepts JPEG bytes and returns 133 raw scores as JSON:

```python
import numpy as np

with open("dog.jpg", "rb") as f:
    image = f.read()

response = predictor.predict(image, initial_args={"Accept": "application/json"})
predicted_class = np.argmax(response[0])
```

In the notebook, a test image of an Affenpinscher was correctly assigned to class 0.

## Running the project

You need an AWS account, a SageMaker execution role with S3 access and quota for `ml.g4dn.xlarge` training instances. The notebook used the `Python 3 (Data Science)` kernel, and the jobs used PyTorch 1.13.1 with Python 3.9.

1. Copy `train_model.py` and `inference.py` into a `code/` folder next to the notebook. The final estimator uses `source_dir='code'`, but this repository keeps both scripts beside the notebook.
2. Add `source_dir='code'` to the tuning estimator too. The training script moves `inference.py` into the model folder at the end, so that file has to be uploaded with every job.
3. Replace the value of `BUCKET`, the path in the `aws s3 cp` command and the test image URL with your own.
4. Run the notebook from top to bottom.

The `job_type` argument of `train_model.py` selects the mode. The default, `hpo`, runs without the debugger hook, and any other value, such as `single`, turns it on.

**Costs:** training jobs stop by themselves, but the endpoint is billed until you delete it. The last cell of the notebook does that.

## Known limitations

- Validation, test and inference images also go through a random crop, so the same image can get slightly different predictions each time. A fixed resize and centre crop would make the results repeatable.
- Tuning minimised the test loss, so the reported test score is slightly optimistic. The validation loss would be a better target.
- Images are normalised with a mean and standard deviation of 0.5, not the ImageNet values that VGG-16 was trained with.
- `inference.py` hard-codes 512 units, so it has to be edited if you train with a different value.
