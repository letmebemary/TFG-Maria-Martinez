import os
import torch
import pytorch_lightning as pl
import numpy as np
import wandb
import sys

from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR100
from pytorch_lightning.loggers import WandbLogger

# Agrega o directorio src ao path para importar módulos propios
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src'))
sys.path.append(src_dir)

from simpleClassifier import SimpleClassifier
from lightningModuleSimple import SimpleClassifierModule


# --- Preparación dos datos ---
dataset_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'datasets'))

# Transformacións con e sen data augmentation
aug_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.RandomHorizontalFlip()
])
transform = transforms.Compose([transforms.ToTensor()])

# Definición dos datasets e dataloaders
train_dataset = CIFAR100(root=dataset_dir, train=True, transform=aug_transform)
test_dataset = CIFAR100(root=dataset_dir, train=False, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=512)

# Obtemos a forma da entrada a partir dun exemplo do dataset
example, _ = train_dataset[0]
input_shape = example.size()

# Número de épocas de adestramento
cl_epochs = 350


# --- Definición do modelo ---
simple_model = SimpleClassifier(
    input_dim=np.prod(input_shape),   # dimensión total de entrada
    hidden_dim1=400, hidden_dim2=200, hidden_dim3=100, hidden_dim4=40,
    num_classes=100
)

# Módulo Lightning que encapsula o modelo, perda e optimizador
classifier_module = SimpleClassifierModule(
    model=simple_model,
    num_classes=100,
    learning_rate=1e-3
)


# --- Logger e Trainer ---
wandb_logger = WandbLogger(
    project="simpleClasiff_CIFAR100",
    name="simpleClasiff_CIFAR100"
)

trainer_dfs = pl.Trainer(
    devices="auto",
    accelerator="auto",
    max_epochs=cl_epochs,
    logger=wandb_logger,
)


# --- Adestramento e avaliación ---
trainer_dfs.fit(classifier_module, train_loader)
trainer_dfs.test(classifier_module, dataloaders=test_loader)


# --- Gardar modelo ---
torch.save(classifier_module.state_dict(), "classifier_model_CIFAR100.pth")
print("Modelo gardado como 'classifier_model_CIFAR100.pth'")

# Pechar sesión en Weights & Biases
wandb.finish()