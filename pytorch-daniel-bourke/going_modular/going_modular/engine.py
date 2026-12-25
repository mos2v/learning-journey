
"""Contains functions for training and testing a PyTorch model"""

from typing import Tuple
from torch.utils.data import DataLoader
from torch import nn
import torch
from tqdm.auto import tqdm

def train_step(model: nn.Module,
               dataloader: DataLoader,
               loss_fn: nn.Module,
               optimizer: torch.optim.Optimizer,
               accuracy_fn,
               device: torch.device) -> Tuple[float, float]:
    """Trains a PyTorch model for a single epoch

    Turns a target PyTorch model to training mode and then runs through
    all of the required training steps (forward pass, loss calculation, optimizer step)

    Args:
        model: A PyTorch model to be trained
        dataloader: A DataLoader instance for the model to be trained on
        loss_fn: A PyTorch loss function to minimize
        optimizer: A PyTorch optimizer to help minimize the loss function
        accuracy_fn: A torchmetrics metric that calculates accuracy 
        device: A target device to compute on (e.g. "cuda" or "cpu")

    Returns:
        A tuple of training loss and training accuracy metrics
        In the form (train_loss, train_accuracy)"""
    model.train()
    train_loss, train_acc = 0, 0

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        y_pred = model(X)

        loss = loss_fn(y_pred, y)
        train_loss += loss.item()
        train_acc += accuracy_fn(y_pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    train_loss /= len(dataloader)
    train_acc /= len(dataloader)

    return train_loss, train_acc

def test_step(model: nn.Module,
               dataloader: DataLoader,
               loss_fn: nn.Module,
               accuracy_fn,
               device: torch.device) -> Tuple[float, float]:
    """Tests a PyTorch model for a single epoch

    Turns a target PyTorch model to "eval" mode and then performs
    a forward pass on a testing dataset

    Args:
        model: A PyTorch model to be trained
        dataloader: A DataLoader instance for the model to be tested on
        loss_fn: A PyTorch loss function to minimize
        accuracy_fn: A torchmetrics metric that calculates accuracy 
        device: A target device to compute on (e.g. "cuda" or "cpu")

        Returns:
            A tuple of testing loss and testing accuracy metrics
            In the form (test_loss, test_accuracy)"""
    model.eval()
    test_loss, test_acc = 0, 0

    with torch.inference_mode():
        for batch, (X, y) in enumerate(dataloader):
            X, y = X.to(device), y.to(device)

            test_pred = model(X)

            loss = loss_fn(test_pred, y)
            test_loss += loss.item()
            test_acc += accuracy_fn(test_pred, y)

        test_loss /= len(dataloader)
        test_acc /= len(dataloader)
    return test_loss, test_acc

def train(model: nn.Module,
          train_dataloader: DataLoader,
          test_dataloader: DataLoader,
          optimizer: torch.optim.Optimizer,
          loss_fn: nn.CrossEntropyLoss,
          epochs: int,
          accuracy_fn,
          device: torch.device):
    """Trains and tests a PyTorch model

    Passes a target PyTorch models train_step() and test_step() functions for a number
    of epochs, training and testing the model in the same loop
    Calculates, prints and stores evaluation metrics throughout

    Args:
        model: A PyTorch model to be trained
        train_dataloader: A DataLoader instance for the model to be trained on
        test_dataloader: A DataLoader instance for the model to be tested on
        optimizer: A PyTorch optimizer to help minimize the loss function
        loss_fn: A PyTorch loss function to minimize
        epochs: An integer indicating how many epochs to train for
        accuracy_fn: A torchmetrics metric that calculates accuracy 
        device: A target device to compute on (e.g. "cuda" or "cpu")

    Returns:
        A dictionary of training and testing loss as also training and testing 
        accuracy metrics. Each has a value in a list for each
        epoch In the form:
        {train_loss: [...],
         train_acc: [...],
         test_loss: [...],
         test_acc: [...]}
    """

    results = {"train_loss": [],
               "train_acc": [],
               "test_loss": [],
               "test_acc": []}

    for epoch in tqdm(range(epochs)):
        train_loss, train_acc = train_step(model=model,
                                           dataloader=train_dataloader,
                                           loss_fn=loss_fn,
                                           optimizer=optimizer,
                                           accuracy_fn=accuracy_fn,
                                           device=device)
        test_loss, test_acc = test_step(model=model,
                                            dataloader=test_dataloader,
                                            loss_fn=loss_fn,
                                            accuracy_fn=accuracy_fn,
                                            device=device)

        print(f"Epoch: {epoch+1} | Train Loss: {train_loss:.4f} | Train acc: {train_acc:.4f}% | Test Loss: {test_loss:.4f} | Test acc: {test_acc:.4f}%")
        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc.item())
        results["test_loss"].append(test_loss)
        results["test_acc"].append(test_acc.item())
    return results
