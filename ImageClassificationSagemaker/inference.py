import sys
import os
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import io
import json
import requests
from sagemaker_inference import content_types, decoder, encoder



def net():
    model = models.vgg16(weights='DEFAULT')

    for param in model.parameters():
        param.requires_grad = False   

    num_features = model.classifier[3].out_features
    model.classifier[6] = nn.Sequential(
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Linear(512, 133)
    )
    return model


def model_fn(model_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = net().to(device)
    with open(os.path.join(model_dir, "model.pth"), "rb") as f:
        checkpoint = torch.load(f, map_location=device)
        model.load_state_dict(checkpoint)
    model.eval()
    return model


def input_fn(request_body, content_type='image/jpeg'):
    # I need to deserialize into torch.FloatTensor
    if content_type == 'image/jpeg': 
        return Image.open(io.BytesIO(request_body))


def predict_fn(input_object, model):
    transform = transforms.Compose([
            transforms.RandomResizedCrop((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])  
    input_object=transform(input_object)
    with torch.no_grad():
        prediction = model(input_object.unsqueeze(0))
    print('input')
    print(prediction)
    return prediction


def output_fn(predictions, content_type):
    print('output')
    print(predictions)
    res = predictions.cpu().numpy().tolist()
    print(res)
    return json.dumps(res)