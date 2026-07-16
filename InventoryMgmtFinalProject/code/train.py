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
from sklearn.metrics import precision_score, recall_score, f1_score
import argparse
from PIL import ImageFile

def test(model, test_loader, criterion, device):
    '''
    This function takes in a test dataset and computes evaluation metrics
    including accuracy, precision, recall, F1-score
    '''
    model.eval()
    total_loss = 0
    correct = 0
    # I need to gather up predictions and true labels
    predictions = []
    labels = []
    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)
            target = target.to(device)
            pred = model(data)
            loss = criterion(pred, target)
            pred = pred.argmax(dim=1, keepdim=True)
            label_batch = target.data.tolist()
            # for each batch I add predictions and labels to the main lists
            predictions.extend(pred.tolist())
            labels.extend(label_batch)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total_loss += loss.item() * data.size(0)
    print(f"Test set accuracy: {100*(correct/len(test_loader.dataset))}%")
    print(f"Test loss: {total_loss/len(test_loader.dataset)}")
    print('')
    print('')
    print(f"Test set precision: {precision_score(labels, predictions, average=None)}")
    print(f"Test set recall: {recall_score(labels, predictions, average=None)}")
    print(f"Test set F1-score: {f1_score(labels, predictions, average=None)}")


def train(model,
          number_of_epochs,
          train_loader,
          validation_loader,
          criterion,
          optimizer,
          device):
    '''
    The aim of this function is to train the model and show how it performs based on the validation set
    NOTE: this function will not print out any precision/recall/F1-score since this will only be done
    for the test subset.
    '''
    
    for e in range(number_of_epochs):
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
    
def net(units, arch='vgg'):
    '''
    The default architecture will be VGG-16
    However, by changing the arch argument, we can also switch to ResNet-50
    '''
    if arch == 'vgg':
        model = models.vgg16(weights='DEFAULT')

        for param in model.parameters():
            param.requires_grad = False   

        num_features = model.classifier[3].out_features
        model.classifier[6] = nn.Sequential(
            nn.Linear(num_features, units),
            nn.ReLU(),
            nn.Linear(units, 5)
        )
    elif arch == 'resnet':
        model = models.resnet50(pretrained=True)

        for param in model.parameters():
            param.requires_grad = False   

        num_features=model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(num_features, units),
            nn.ReLU(),
            nn.Linear(units, 5)
        )
    return model


def transform_data(data_type):
    '''
    There will only be two transforms since the transform for the validation and the test set
    should remain the same
    '''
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
    This function returns the data loader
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
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running on Device {device}")  

    model = net(args.units, args.arch)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    
    # depending on the architecture, we want to optimize a different layer's parameters
    if args.arch == 'vgg':
        optimizer = optim.SGD(model.classifier[6].parameters(), lr=args.learning_rate, momentum=0.9)
    elif args.arch == 'resnet':
        optimizer = optim.SGD(model.fc.parameters(), lr=args.learning_rate, momentum=0.9)


    model=train(model,
                args.number_of_epochs,
                train_loader, 
                val_loader,
                criterion,
                optimizer,
                device
               )
    
    test(model, test_loader, criterion, device)
    
    # we move the inference file applicable to the specific architecture to the model's directory
    # so that it is packaged together
    shutil.move(f'/opt/ml/code/inference{args.arch}.py', f'/opt/ml/model/inference.py')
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
        '--arch',
        type=str,
        default='vgg'
    )
    args=parser.parse_args()
    print(args)
    main(args)