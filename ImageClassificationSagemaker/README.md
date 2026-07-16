# Image Classification using AWS SageMaker - Lukasz Korona
The aim of this project was to use AWS Sagemaker to train a pretrained model that can perform image classification. The project included using the debugger, profiler and a hyperparameter tuning job. After all the steps were successful, the model was briefly deployed to see if it can predict on new images.



## Project Set Up and Installation
The majority of the project was done in Sagemaker Studio; I used the domain that was created for previous projects and cloned the initial code into the Sagemaker Studio application on that domain.
There is only one script for both tuning and single training jobs (`train_model.py`). By adding one argument in the argument parser I managed to avoid a lot of code duplication and make one major script for both uses. There is however a separate script for inference (`inference.py`) as simply using `predictor.deploy()` was throwing errors; as a result an inference script had to be attached to the trained model.



## Dataset
The provided dataset is the dogbreed classification dataset. It contains 133 claases. It has both the training/validation and the test set. Because there are three distinct datasets, three different hook modes were used during debugging/profiling.

### Access
The data was first downloaded into the Sagemaker Studio instance and then uploaded to an S3 bucket that I created when I started the nanodegree.



## Hyperparameter Tuning
I decided to use VGG16 model. I chose it because I wanted to experiment with a different image recognition model than in the course exercises, and indeed it required a different setup of the last trainable layer.

As for the hyperparameters being tuned, I went for three of them:
- learning rate
- batch size
- number of units in the last trainable layer
Learning rate might impact the speed with which the model is being trained. If it's too small, training might require a lot of time, however if it is too big, training might be difficult because of missing the optima. 
The batch size defines how many images are used in one step. Having a more powerful GPU training instance can help increase the batch size, however, it might be detrimental to training if the batch size is too big.
Finally, a higher number of units may increase the accuracy of the trained model, at the cost of longer training.

Please find attached screenshots of the completed tuning job and its training jobs below:

![tuningjob](tuningjobb.png)  

![trainingjobs](trainingjobs.png)

As for the best hyperparameters, it turned out that the lowest test loss (which was the criterion for choosing the best params) was achieved with:

- learning_rate: 0.0033919593356411364,
- batch_size: 128,
- units: 512,

the test loss for those parameters was at around 1.36.



## Debugging and Profiling
I defined several basic rules to monitor the training job with the profiler. Then, after setting up configuration collections and customizing the parameters for the loss collection (weights and biases were kept the same, but I wanted to have much finer granularity in terms of debugging the loss), I ran training. The script used to run training was the same one as for hyperparameter tuning, since there would be a lot of code duplication otherwise. The way I handled it is that I added one more parameter to the training script that chooses whether the script should be run only for one training job, or for a series of training jobs within the hyperparameter tuner.

### Results
It turned out that training went well and all datasets showed low loss values at the final steps. The profiler also did not raise many alerts, except a couple related to GPU bottleneck. A slightly better GPU instance for training could help me avoid it.



## Model Deployment
The endpoint was deployed using a custom inference script and a previously trained model put in the PyTorchModel instance. The inference instance does not need to powerful, and does not require a GPU. The model can be loaded into its CPU and make predictions regardless of the fact that it was trained using GPU. The endpoint was tested with one of the images from the initial dataset and it gave a correct prediction of the dog breed.

The sample code for making a prediction with the endpoint is shown below:
```
import requests
request_dict={"url": "https://sagemaker-us-east-1-523811300063.s3.amazonaws.com/dogImages/test/001.Affenpinscher/Affenpinscher_00003.jpg"}
image = requests.get(request_dict['url']).content
response = predictor.predict(image,
                             initial_args={"EndpointName":
                             'pytorch-inference-2023-06-06-10-14-03-553',
                             "Accept": "Accept"}
                            )
```

The running endpoint is shown in the screenshot below

![endpoint](endpoint.png)