import os
import sys
from torchvision import transforms
from torchvision.datasets import CIFAR100

# ---------------------------------------------------------
# Engadimos o directorio src ao path para importar módulos propios
# ---------------------------------------------------------
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src'))
sys.path.append(src_dir)

# ---------------------------------------------------------
# Importación da clase Execution e do modelo DDS_Classifier
# xunto co autoencoder UNet
# ---------------------------------------------------------
from main_class import Execution
from dfs import DDS_Classifier
from conv_autoencoder import UNet

# ---------------------------------------------------------
# Preparación do directorio de datasets
# ---------------------------------------------------------
dataset_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'datasets'))

# Transformacións de datos:
# - Augmentación para o train (flip horizontal)
# - Transformación básica para o test (ou tamén augmentado aquí)
aug_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.RandomHorizontalFlip()
])
transform = transforms.Compose([
    transforms.ToTensor()
])

# Carga do dataset CIFAR100
train_dataset = CIFAR100(root=dataset_dir, train=True, transform=aug_transform)
test_dataset = CIFAR100(root=dataset_dir, train=False, transform=aug_transform)

# ---------------------------------------------------------
# Configuración do experimento
# ---------------------------------------------------------
execution = Execution(
    dataset=train_dataset,               # Dataset de adestramento
    dataset_name="CIFAR10",              # Nome do dataset (nota: aquí pon CIFAR10, pero debera ser CIFAR100)
    test_dataset=test_dataset,           # Dataset de proba
    validation_size=None, 
    dfs_model_module=DDS_Classifier,    # Modelo principal DDS con autoencoder UNet
    dfs_model_module_kwargs={            # Parámetros do modelo DFS
        "autoencoder": UNet,             # Tipo de autoencoder
        "n_features_to_select": 10,      # Número de features a seleccionar
        "zeta": 1.0,                     # Parámetro de regularización
        "training_strategy": 0,          # Estratexia de adestramento
        "baseline": False,               # Non se usa baseline
        "gamma": .1,                     
        "enc_channels": {'input_channels':3, 'output_channels': 3, 'base_channels':16},
        "penalty_loss": False
    },
    privacy_model_module_kwargs={        # Parámetros para o modelo de privacidade (se existe)
        "autoencoder": UNet,
        "enc_channels": {'input_channels':3, 'output_channels': 3, 'base_channels':16}
    },
    cl_epochs=250,                       # Número de épocas de adestramento
    batch_size=512,                       # Tamaño do batch
    num_experiments=5,                   # Número de experimentos repetidos
    project_name="dfs_CIFAR100",         # Nome do proxecto en WandB
    experiment_name="dfs_conv"           # Nome do experimento en WandB
)

# ---------------------------------------------------------
# Execución do experimento
# ---------------------------------------------------------
if __name__ == "__main__":
    execution.run_experiments()
