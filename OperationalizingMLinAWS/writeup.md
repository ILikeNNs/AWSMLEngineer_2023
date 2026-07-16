## Project: Operationalizing an AWS ML Project
### Lukasz Korona


#### 1. Introduction

The aim of this project is to showcase the deployment of a deep learning image recognition model in AWS, specifically parts that are related to security, concurrency and auto scaling. The author of this write-up was presented with a selection of scripts that required very minor changes to them. This markdown file will be split into several sections:
- training and deployment using a Sagemaker notebook instance
- training using the EC2 instance
- lambda function setup
- security issues
- concurrency and autoscaling

#### 2. Training and deployment using a Sagemaker notebook instance

The first part of the project was to train and deploy the model capable of recognizing dog breeds, using a notebook instance in Sagemaker. The image below shows such an instance created from the AWS console and running.

![notebookinstance](images/notebookinstance.png)

I chose the t3.medium instance because it was cheap. Since all training will be delegated to separate instances (including GPU instances) fired up from the notebook level, there is no need to go with a very powerful instance, since all it has to handle is the output of the notebook. In case I ran into trouble, I could always make the instance more powerful. As a result, I would pay only 5 cents per hour and be able to shut down the instance at any point when I have to take a break from working.

There was a possibility of getting even cheaper instances, so more experimentation could decrease the cost even further. However, considering that 4GB of RAM is already quite a low number in 2023, it seemed safer to stick to the instance offering it rather than going for an even cheaper one.

In order to run training, I also created a separate S3 bucket, as seen on the screenshot below.

![s3bucket](images/s3bucket.png)

After the tuning job was successful, as seen in the screenshot below, I went on to retrain the model once more, this time with the set of hyperparameters that gave the best result. 

![tuningjob](images/tuningjob.png)

Moreover, the code was adjusted to include the multi-instance training. The only parameter that had to be changed in order to achieve that was the instance_count, defined while setting up an Estimator object. The estimator was then fitted and deployed. The deployed endpoint can be seen on the screenshot below.

![endpoint](images/endpoint.png)


#### 3. Training using the EC2 instance

In parallel, I went on to create an EC2 instance in order to train the model outside of Sagemaker context. At the end of the day, I launched two EC2 instances, one with GPU support (g4dn.xlarge), the other without it (m5.xlarge). 

![EC2](images/EC2.png)

The problem with the latter was that the deep learning image that was used was only supported in specific instances, m5.xlarge <b> NOT </b> being of them, despite the fact that it was used for training while using the notebook instance. The choice of the g4dn.xlarge instance made sense however, since we are dealing with a deep learning, image recognition project, and the instance itself is one of the cheaper ones with GPU support. 

The screenshot below shows the terminal output indicating successful training on the EC2 instance.

![trainingEC2](images/trainingEC2.png)


In terms of the changes in the code, for EC2 training we no longer had to create a main() function in the script. The script was therefore slightly shorter. The difference that is the most visible is actually when trying to run the code; in the sagemaker notebook instance we had to write quite a lot of code related to the sagemaker package and setting up training within the sagemaker environment. To run training on an EC2 instance, we just had to type `python solution.py` which is a much quicker alternative.

That is not to say that the EC2 instance is better for any kind of training - a very powerful functionality of Sagemaker is that we are only billed for when the training instance is being used. After training, it shuts down automatically, which is not the case with a dedicated EC2 instance. With a powerful EC2 instance, there always exists a risk of running additional costs if the instance is not stopped/terminated while no longer used.

#### 4. Lambda function setup

I was also provided with the code for the lambda function. I have set it up through AWS console, while replacing the default endpoint with the one I described the creation of in the second section of this document.

![lambda](images/lambda.png)

I also created a very simple test event that would check if the lambda function works properly with the deployed endpoint. However, for that I needed to attach a proper policy to the configured role of the lambda function, which I describe in the next section.

#### 5. Security issues

At first, the lambda function would not work, since it lacked proper policy in the role it had. I had to attach a SagemakerFullAccess policy, as documented in the screenshot below.

![lambdaroles](images/lambdaroles.png)

After attaching the proper policy, I was able to successfully run a test event.

![testevent](images/testevent.png)

In terms of security of this solution, it might not turn out to be the best one. The full access policy is quite broad and might go beyond what is needed for the lambda function to operate. Indeed, the AWS documentation always recommends giving the [least privilege](https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html#grant-least-privilege), in other words the minimum required for a given functionality to operate.

There are other considerations at stake, as well. Roles that are old and inactive should be deleted, and roles with policies for functions that the project no longer uses should be changed so that they do not include those redundant policies to be used maliciously.

A tool available within the AWS environment called the [IAM Access Analyzer](https://docs.aws.amazon.com/IAM/latest/UserGuide/what-is-access-analyzer.html) can help with defining what the best setup of roles and their attached policies should be.

Other security considerations go beyond the lambda function itself and are more related to the previous sections of this document. For example, the EC2 instances were by default set up in a specific virtual private cloud.

#### 6. Concurrency and autoscaling

Concurrency and autoscaling are necessary if our endpoint is faced with increased traffic and can face latency issues. This section shows the setup that was created for the sake of this project.

Starting with concurrency, I elected to go with both reserved and provisioned concurrency. The difference is that the latter keeps some instances always open for immediate use. As the number of instances within reserved concurrency cannot be lower than the number of instances in provisioned concurrency, I decided to go for 6 instances for the the former and 3 instances for the latter. The total cost of using provisioned concurrency would be $4.19 a month, which is quite a reasonable price for avoiding latency issues.

![concurrency](images/concurrency.png)

The test event for my lambda function was still ran successfully after setting up concurrency.

Latency can also be solved with autoscaling. I managed to autoscale my endpoint, the results of which can be seen in the screenshots below.

![autoscaling1](images/autoscaling1.png)

![autoscaling2](images/autoscaling2.png)



I decided to go for the maximum of three instances and trigger them on after 25 simultaneous requests are sent. I decided however to give a different cooldown period for scaling in and scaling down. For scaling in, the number of seconds was set to 30; we want to make sure that many simultaneous requests are not a temporary situation and the additional instances are not fired up without a reason. At the same time, we do not have to wait as much time to scale down; 20 seconds should be enough to see if the multiple requests have finished and there is no need to prolong the activity of additional instances, because all the small costs can add up to a big one.

#### 7. Summary

In this project, I showcased the training, using various means, of a deep learning model within AWS, as well as its deployment, creating a lambda function and configuring both concurrency of the lambda function and the autoscaling of the endpoint.
