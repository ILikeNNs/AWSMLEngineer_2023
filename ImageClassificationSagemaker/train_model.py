#TODO: Import your dependencies.
#For instance, below are some dependencies you might need if you are using Pytorch
import numpy as np
import os
import shutil
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import argparse
from PIL import ImageFile
#TODO: Import dependencies for Debugging andd Profiling
import smdebug.pytorch as smd


def test(model, test_loader, criterion, device, hook=None):
    '''
    TODO: Complete this function that can take a model and a 
          testing data loader and will get the test accuray/loss of the model
          Remember to include any debugging/profiling hooks that you might need
    '''
    if hook:
        hook.set_mode(smd.modes.PREDICT)
    model.eval()
    total_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)
            target = target.to(device)
            pred = model(data)
            loss = criterion(pred, target)
            pred = pred.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total_loss += loss.item() * data.size(0)
    print(f"Test set accuracy: {100*(correct/len(test_loader.dataset))}%")
    print(f"Test loss: {total_loss/len(test_loader.dataset)}")


def train(model,
          number_of_epochs,
          train_loader,
          validation_loader,
          criterion,
          optimizer,
          device,
          hook=None):
    '''
    TODO: Complete this function that can take a model and
          data loaders for training and will get train the model
          Remember to include any debugging/profiling hooks that you might need
    '''
    
    for e in range(number_of_epochs):
        if hook:
            hook.set_mode(smd.modes.TRAIN)
        model.train()
        # first we train
        total_loss = 0
        val_loss = 0
        correct = 0
        for data, target in train_loader:
            data = data.to(device)
            target = target.to(device)
            pred = model(data)
            loss = criterion(pred, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pred = pred.argmax(dim=1, keepdim=True)
            total_loss += loss.item() * data.size(0)
            correct += pred.eq(target.view_as(pred)).sum().item()
        print(f"Epoch {e}, training set accuracy {100*(correct/len(train_loader.dataset))}%")
        print(f"Epoch {e}, training set loss {total_loss/len(train_loader.dataset)}")
        # then we validate
        if hook:
            hook.set_mode(smd.modes.EVAL)
        model.eval()
        correct = 0
        with torch.no_grad():
            for data, target in validation_loader:
                data = data.to(device)
                target = target.to(device)
                pred = model(data)
                loss = criterion(pred, target)
                pred = pred.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                val_loss += loss.item() * data.size(0)
        print(f"Epoch {e}, validation set accuracy: {100*(correct/len(validation_loader.dataset))}%")
        print(f"Epoch {e}, validation set loss {val_loss/len(validation_loader.dataset)}")
    return model

    
def net(units):
    '''
    TODO: Complete this function that initializes your model
          Remember to use a pretrained model
    '''
    model = models.vgg16(weights='DEFAULT')

    for param in model.parameters():
        param.requires_grad = False   

    num_features = model.classifier[3].out_features
    model.classifier[6] = nn.Sequential(
        nn.Linear(num_features, units),
        nn.ReLU(),
        nn.Linear(units, 133)
    )
    return model

def transform_data(data_type):
    '''
    TODO: add transforms dependent on the train/valid/test set
    '''
    # the 112x112 crop was used after establishing the lowest possible height and width
    # for an image in the train set
    if data_type == 'train':
        transform = transforms.Compose([
            transforms.RandomResizedCrop((112, 112)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    elif data_type in ['test', 'val']:
        transform = transforms.Compose([
            transforms.RandomResizedCrop((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])        
    return transform


def create_data_loaders(data, batch_size, shuffle):
    '''
    This is an optional function that you may or may not need to implement
    depending on whether you need to use data loaders or not
    '''
    kwargs = {"batch_size": batch_size, "shuffle": shuffle}
    return torch.utils.data.DataLoader(data, **kwargs)


def main(args):
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    # create the transform objects
    # we only need two since validation == test
    train_tr = transform_data('train')
    test_tr = transform_data('test')

    # create the datasets with applicable transforms
    dataset_train = ImageFolder(root=args.train, transform=train_tr)
    dataset_val = ImageFolder(root=args.valid, transform=test_tr)
    dataset_test = ImageFolder(root=args.test, transform=test_tr)
    
    # create the loaders
    train_loader = create_data_loaders(dataset_train, args.batch_size, True)
    val_loader = create_data_loaders(dataset_val, args.batch_size, True)
    test_loader = create_data_loaders(dataset_test, args.batch_size, False)
    '''
    TODO: Initialize a model by calling the net function
    '''


    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running on Device {device}")  

    model = net(args.units)
    model = model.to(device)

    '''
    TODO: Create your loss and optimizer
    '''
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.classifier[6].parameters(), lr=args.learning_rate, momentum=0.9)
    
    if args.job_type != 'hpo':
        hook = smd.Hook.create_from_json_file()
        hook.register_module(model)
        hook.register_loss(criterion)

    '''
    TODO: Call the train function to start training your model
    Remember that you will need to set up a way to get training data from S3
    '''
    if args.job_type != 'hpo':
        model=train(model,
                    args.number_of_epochs,
                    train_loader, 
                    val_loader,
                    criterion,
                    optimizer,
                    device,
                    hook)
    else:
        model=train(model,
                    args.number_of_epochs,
                    train_loader, 
                    val_loader,
                    criterion,
                    optimizer,
                    device)        
    
    '''
    TODO: Test the model to see its accuracy
    '''
    if args.job_type != 'hpo':
        test(model, test_loader, criterion, device, hook)
    else:
        test(model, test_loader, criterion, device)
    
    '''
    TODO: Save the trained model
    '''
    shutil.move('/opt/ml/code/inference.py', '/opt/ml/model/inference.py')
    print('saved the inference file successfully')
    torch.save(model.state_dict(), os.path.join(args.model_path, 'model.pth'))
    print('saved the model successfully')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        type=str,
        default=os.environ['SM_CHANNEL_TRAIN']
    )
    parser.add_argument(
        "--test",
        type=str,
        default=os.environ['SM_CHANNEL_TEST']
    )
    parser.add_argument(
        "--valid",
        type=str,
    default=os.environ['SM_CHANNEL_VALID']
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.001
    )
    
    parser.add_argument(
        "--number_of_epochs",
        type=int,
        default=15
    )

    parser.add_argument(
        "--units",
        type=int,
        default=256
    )
    
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.environ['SM_MODEL_DIR']
    )
    parser.add_argument(
        '--job_type',
        type=str,
        default='hpo'
    )

    args=parser.parse_args()
    print(args)
    main(args)
