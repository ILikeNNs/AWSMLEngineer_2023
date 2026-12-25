# Event-Driven Image Classification Workflow

An image classification workflow for Scones Unlimited, a fictional delivery company that wants to tell bicycles from motorcycles so it can route its drivers. A SageMaker model is served behind an endpoint, and AWS Step Functions chains three Lambda functions that load an image, classify it and reject low-confidence predictions.

*Lukasz Korona, Udacity AWS Machine Learning Engineer Nanodegree, May 2023*

## Contents

| File | Description |
|--|--|
| [starter.ipynb](starter.ipynb) | Data preparation, training, deployment, workflow testing and monitoring |
| [lambda.py](lambda.py) | Source code of the three Lambda functions |
| [stepfunction.json](stepfunction.json) | Step Functions state machine definition |
| [Capture1.PNG](Capture1.PNG) | Execution that failed the confidence check |
| [Capture2.PNG](Capture2.PNG) | Execution that succeeded |

## Workflow

```mermaid
flowchart LR
    A[S3 image] --> B[Serialization Step]
    B --> C[Classification Step]
    C --> D[Filtering Step]
    D -->|"confidence above 0.93"| E[Success]
    D -->|otherwise| F[Execution fails]
    C <--> G[SageMaker endpoint]
    G --> H[Data capture in S3]
```

| Step | Lambda function | What it does |
|--|--|--|
| Serialization | `SerializeImageData` | Downloads the image from S3 and encodes it as base64 |
| Classification | `Classification` | Sends the image to the endpoint and returns the class probabilities |
| Filtering | `Filtering` | Raises an error unless the highest probability is above 0.93 |

The filtering step is meant to fail loudly, so that low-confidence predictions never reach downstream systems.

The workflow takes this input:

```json
{
  "image_data": "",
  "s3_bucket": "YOUR_BUCKET",
  "s3_key": "test/bicycle_s_000513.png"
}
```

| Rejected prediction | Accepted prediction |
|--|--|
| ![Failed execution](Capture1.PNG) | ![Successful execution](Capture2.PNG) |

## Data and model

- **Data:** the bicycle and motorcycle classes of [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html), with 1,000 training and 200 test images at 32x32 pixels.
- **Labels:** 0 is bicycle and 1 is motorcycle.
- **Model:** SageMaker's built-in `image-classification` algorithm (a 152-layer network trained from scratch for 30 epochs) on one `ml.p3.2xlarge` instance.
- **Endpoint:** one `ml.m5.xlarge` instance, with Model Monitor data capture at 100% sampling.

## Results

| Metric | Value |
|--|--|
| Final training accuracy | 98.3% |
| Final validation accuracy | 80.2% |
| Billable training time | 393 seconds |

The gap between training and validation accuracy points to overfitting, which is not surprising with 1,000 small images.

The notebook starts 50 executions using random test images, then plots the captured predictions. Only about one in ten was above the 0.93 threshold. The threshold gives high-confidence results but rejects most of the traffic, so a production version would need a better model or a lower threshold.

## Running the project

You need an AWS account with access to SageMaker, Lambda, Step Functions and S3. The notebook was run with the `Python 3 (Data Science)` kernel on an `ml.t3.medium` instance.

1. In `starter.ipynb`, replace the bucket name, the IAM role ARN and the state machine ARN with your own.
2. Run the notebook up to the Lambda section to prepare the data, train the model and deploy the endpoint.
3. Create three Lambda functions. `lambda.py` holds all three one after another, each with its own imports and its own `lambda_handler`, so copy each section into a separate function.
4. Give the serialization function read access to the S3 bucket, and the classification function permission to call `sagemaker:InvokeEndpoint`.
5. Create a state machine from `stepfunction.json`, replacing the account ID and region in the three function ARNs.
6. Run the rest of the notebook to test the workflow and plot the captured data.

**Costs:** the endpoint is billed for as long as it runs, and the notebook does not delete it. When you are done, run `predictor.delete_endpoint()`.

## Design notes

- The classification function calls the endpoint with `boto3` instead of the SageMaker SDK. Packaging the SDK caused import errors and exceeded Lambda's 50 MB limit for zipped uploads.
- The Lambda steps retry on transient AWS service errors, but not on a rejected prediction.

## Known limitations

- The filtering function uses `raise("THRESHOLD_CONFIDENCE_NOT_MET")`. Python cannot raise a string, so the step fails with a `TypeError` instead of the intended message, as the first screenshot shows. The workflow still stops as designed.
- The first monitoring plot draws its threshold at 0.94, while the Lambda function uses 0.93.
