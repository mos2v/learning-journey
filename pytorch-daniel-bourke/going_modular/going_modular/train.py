
"""
Trains a PyTorch image classification model using device-agnostic code
"""
import os
import torch
from torchvision import transforms
import data_setup, engine, model_builder, utils
from torch import nn
from torchmetrics import Accuracy
from timeit import default_timer

NUM_EPOCHS = 5
BATCH_SIZE = 32
HIDDEN_UNITS = 10
LR = 0.001


train_dir = "data/pizza_steak_sushi/train"
test_dir = "data/pizza_steak_sushi/test"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data_transform = transforms.Compose([
    transforms.Resize(size=(64, 64)),
    transforms.ToTensor()
])
train_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(train_dir=train_dir,
                                                                              test_dir=test_dir,
                                                                              transform=data_transform,
                                                                              batch_size=BATCH_SIZE)

model = model_builder.TinyVGG(input_shape=3,
                              hidden_units=HIDDEN_UNITS,
                              output_shape=len(class_names)).to(device)

accuracy_fn = Accuracy(task='multiclass', num_classes=len(class_names)).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(params=model.parameters(), lr=LR)

start_time = default_timer()

model_results = engine.train(model=model,
                             train_dataloader=train_dataloader,
                             test_dataloader=test_dataloader,
                             optimizer=optimizer,
                             loss_fn=loss_fn,
                             epochs=NUM_EPOCHS,
                             accuracy_fn=accuracy_fn,
                             device=device)

end_time = default_timer()
print(f"[INFO] Total training time: {end_time-start_time:.3f} seconds")

utils.save_model(model=model,
                 target_dir='models',
                model_name='05_going_modular_tinyvgg_model.pth')
