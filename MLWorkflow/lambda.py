# SerializeImageData lambda function
import json
import boto3
import base64

s3 = boto3.client('s3')

def lambda_handler(event, context):
    """A function to serialize target data from S3"""
    
    # Get the s3 address from the Step Function event input
    key = event['s3_key']
    bucket = event['s3_bucket']
    
    # Download the data from s3 to /tmp/image.png
    s3.download_file(bucket, key, '/tmp/image.png')
    
    # We read the data from a file
    with open("/tmp/image.png", "rb") as f:
        image_data = base64.b64encode(f.read())

    # Pass the data back to the Step Function
    print("Event:", event.keys())
    return {
        "status_code": 200,
        "image_data": image_data,
        "s3_bucket": bucket,
        "s3_key": key,
        "inferences": []
    }


# Classification lambda function
import json
import base64
import boto3

# Fill this in with the name of your deployed model
ENDPOINT = 'SconesFinalProject'
# I changed from sagemaker to boto3 way, since packaging sagemaker was throwing
# unexpected numpy import errors and the zipped package itself was over the limit of 50 megabytes
runtime = boto3.client('runtime.sagemaker')

def lambda_handler(event, context):

    # Decode the image data
    image = base64.b64decode(event['image_data'])

    response = runtime.invoke_endpoint(EndpointName=ENDPOINT,
                                       ContentType='image/png',
                                       Body=image)
    # We return the data back to the Step Function    
    return {
        "status_code": 200,
        "image_data": event['image_data'],
        "s3_bucket": event['s3_bucket'],
        "s3_key": event['s3_key'],
        "inferences": response['Body'].read().decode('utf-8')
    }



# Filtering lambda function
import json


THRESHOLD = .93


def lambda_handler(event, context):
    
    # Grab the inferences from the event
    inferences = event['inferences']
    
    # Check if any values in our inferences are above THRESHOLD
    meets_threshold = max([float(x) for x in inferences[1:-1].split(',')]) > THRESHOLD 
    
    # If our threshold is met, pass our data back out of the
    # Step Function, else, end the Step Function with an error
    if meets_threshold:
        pass
    else:
        raise("THRESHOLD_CONFIDENCE_NOT_MET")

    return {
        "status_code": 200,
        "image_data": event['image_data'],
        "s3_bucket": event['s3_bucket'],
        "s3_key": event['s3_key'],
        "inferences": inferences
    }