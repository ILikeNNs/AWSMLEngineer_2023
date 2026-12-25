# Operationalizing a Machine Learning Project on AWS

Taking a dog breed classifier from training to a production-style setup on AWS. The focus is on operations, not model quality: choosing instances, training on SageMaker and on EC2, calling the endpoint from Lambda, managing permissions, and configuring concurrency and autoscaling.

*Lukasz Korona, Udacity AWS Machine Learning Engineer Nanodegree, June 2023*

The full write-up, with the reasoning behind each decision, is in [writeup.md](writeup.md) and [writeup.pdf](writeup.pdf).

## Contents

| File | Description |
|--|--|
| [code/train_and_deploy-solution.ipynb](code/train_and_deploy-solution.ipynb) | Tuning, training and deployment on SageMaker |
| [code/hpo.py](code/hpo.py) | Training script for the SageMaker jobs |
| [code/ec2train1.py](code/ec2train1.py) | Standalone training script for EC2 (named `solution.py` on the instance) |
| [code/infernce2.py](code/infernce2.py) | Inference script used by the endpoint |
| [code/lamdafunction.py](code/lamdafunction.py) | Lambda function that calls the endpoint |
| [images/](images) | Screenshots of the AWS setup |

The training and inference scripts were provided with the course and needed only small changes.

## Architecture

```mermaid
flowchart LR
    S3[(S3: dog images)] --> T[SageMaker training]
    T --> M[(S3: model artifact)]
    M --> E[SageMaker endpoint<br>1 to 3 instances]
    C[Client] -->|image URL as JSON| L[Lambda<br>reserved concurrency 6]
    L --> E
```

EC2 training is a separate path: it reads the images from local disk and saves the model there.

## Configuration

| Component | Setting |
|--|--|
| Notebook instance | `ml.t3.medium`, as the heavy work runs on separate instances |
| Tuning jobs | `ml.g4dn.xlarge` |
| Multi-instance training | 4 x `ml.m5.xlarge` |
| EC2 training | `g4dn.xlarge` with a deep learning image |
| Endpoint | `ml.m5.large`, PyTorch 1.4 |
| Lambda concurrency | 6 reserved, 3 provisioned |
| Endpoint autoscaling | 1 to 3 instances, target of 25 invocations per instance per minute |
| Autoscaling cooldown | 30 seconds to scale in, 20 seconds to scale out |

## Model

A pretrained ResNet-50 with all layers frozen except a new head for the 133 breeds:

```
Linear(2048, 128) -> ReLU -> Linear(128, 133)
```

The tuning job searched over learning rate and batch size:

| Batch size | Learning rate | Reported test loss | Status |
|--|--|--|--|
| 128 | 0.0224 | 566 | Completed, selected |
| 256 | 0.0375 | 1019 | Completed |
| 512 | 0.0061 | - | Failed |

The reported losses are large because the script divides by the number of batches, not the number of images. They are not per-image losses, and they grow with the batch size.

## SageMaker or EC2?

| | SageMaker | EC2 |
|--|--|--|
| Setup | More code: estimators, channels and roles | Run a single Python script |
| Billing | Stops when the job ends | Continues until the instance is stopped |
| Extras | Tuning, debugging and deployment built in | Full control, but everything is manual |

## Lambda function

The function forwards its event to the endpoint. The event holds the URL of an image:

```json
{ "url": "https://example.com/dog.jpg" }
```

The `body` of the response contains 133 raw scores, one for each breed. The highest score is the predicted breed.

![Successful Lambda test](images/testevent.PNG)

## Security

The Lambda role uses the `AmazonSageMakerFullAccess` policy, which was quick to set up but is much broader than needed. In production, the function only needs its basic logging permissions and `sagemaker:InvokeEndpoint` on this one endpoint. The [write-up](writeup.md) discusses this and other security considerations.

## Running the project

**SageMaker**

1. Create an S3 bucket and replace `s3://lukaszkoronaproject4/` in the notebook with its name.
2. Run the notebook from the `code/` folder up to the deployment section.
3. Set `model_location` to the artifact path of your own training job, then deploy the endpoint.

**EC2**

1. Launch a `g4dn.xlarge` instance with a deep learning image that includes PyTorch.
2. Copy `ec2train1.py` to the instance, then run:

```bash
wget https://s3-us-west-1.amazonaws.com/udacity-aind/dog-project/dogImages.zip
unzip dogImages.zip
mkdir TrainedModels
python ec2train1.py
```

**Lambda**

1. Create a Python function from `lamdafunction.py` and set `endpoint_Name` to your endpoint.
2. Allow the function's role to invoke the endpoint.
3. Test it with the event shown above. Then publish a version, which provisioned concurrency requires.

**Costs:** the notebook does not delete the endpoint. When you finish, delete the endpoint, remove the provisioned concurrency, and stop or terminate the EC2 and notebook instances.

## Known limitations

- **The EC2 script trains on the test images.** In `ec2train1.py`, the training dataset is loaded from `test_data_path`, so the resulting model should not be evaluated on the test set.
- **Training stops after one epoch.** Both training scripts contain `if epoch==0: break`, which keeps costs low but leaves the model barely trained.
- **Multi-instance training is not distributed.** `hpo.py` has no distributed training code, so each of the four instances trains its own copy of the model on the full dataset. This shows how to configure the job, but does not make training faster.
- **The GPU is not used.** The training scripts never move the model or data to the GPU, even on `g4dn` instances.
