import os
import sys
from torchvision import transforms
from torchvision.datasets import CIFAR10

# ---------------------------------------------------------
# Engadir o directorio src ao path para importar módulos propios
# ---------------------------------------------------------
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src'))
sys.path.append(src_dir)

# ---------------------------------------------------------
# Importar a clase de execución e os modelos
# ---------------------------------------------------------
from main_class import Execution
from dfs import DDS_Classifier
from conv_autoencoder import UNet

# ---------------------------------------------------------
# Directorio onde se atopan os datasets
# ---------------------------------------------------------
dataset_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'datasets'))

# ---------------------------------------------------------
# Transformacións dos datos
# - Augmentación para o train (flip horizontal)
# - Transformación básica para o test
# ---------------------------------------------------------
aug_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.RandomHorizontalFlip()
])
transform = transforms.Compose([
    transforms.ToTensor()
])

# ---------------------------------------------------------
# Carga do dataset CIFAR10
# ---------------------------------------------------------
train_dataset = CIFAR10(root=dataset_dir, train=True, transform=aug_transform)
test_dataset = CIFAR10(root=dataset_dir, train=False, transform=aug_transform)

# ---------------------------------------------------------
# Configuración do experimento
# ---------------------------------------------------------
execution = Execution(
    dataset=train_dataset,               # Dataset de adestramento
    dataset_name="CIFAR10",             # Nome do dataset
    test_dataset=test_dataset,           # Dataset de proba
    validation_size=0, 
    dfs_model_module=DDS_Classifier,    # Modelo DDS con UNet
    dfs_model_module_kwargs={            # Parámetros do modelo principal
        "autoencoder": UNet,
        "n_features_to_select": 10,      # Número de features a seleccionar
        "zeta": 1.0,
        "training_strategy": 0,
        "baseline": False,
        "gamma": .1,
        "enc_channels": {'input_channels':3, 'output_channels': 3, 'base_channels':16},
        "penalty_loss": False
    },
    cl_epochs=250,                       # Número de épocas
    batch_size=512,                       # Tamaño do batch
    num_experiments=5,                   # Número de experimentos repetidos
    project_name="dfs_CIFAR10_cesga",    # Nome do proxecto en WandB
    experiment_name="dfs_conv"           # Nome do experimento en WandB
)

# ---------------------------------------------------------
# Execución do experimento
# ---------------------------------------------------------
if __name__ == "__main__":
    execution.run_experiments()
