import os
import sys
from torchvision import transforms
from torchvision.datasets import CIFAR100
import ssl

# Evita problemas con certificados SSL ao descargar o dataset
ssl._create_default_https_context = ssl._create_unverified_context

# ---------------------------------------------------------
# Engadimos o directorio src ao path para importar módulos propios
# ---------------------------------------------------------
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src'))
sys.path.append(src_dir)

# ---------------------------------------------------------
# Importación da clase Execution que xestiona os experimentos
# e do modelo DDS_Classifier xunto co autoencoder SimpleAutoencoder
# ---------------------------------------------------------
from main_class import Execution
from dfs import DDS_Classifier
from simple_autoencoder import SimpleAutoencoder

# ---------------------------------------------------------
# Preparación do directorio de datasets
# ---------------------------------------------------------
dataset_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'datasets'))

# Transformacións de datos
aug_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.RandomHorizontalFlip()  # Augmentación: flip horizontal aleatorio
])
transform = transforms.Compose([
    transforms.ToTensor()               # Transformación básica sen augmentación
])

# Carga do dataset CIFAR100
train_dataset = CIFAR100(root=dataset_dir, train=True, transform=aug_transform)
test_dataset = CIFAR100(root=dataset_dir, train=False, transform=transform)

# ---------------------------------------------------------
# Configuración do experimento
# ---------------------------------------------------------
execution = Execution(
    dataset=train_dataset,               # Dataset de adestramento
    dataset_name="CIFAR10",              # Nome do dataset (nota: debería ser CIFAR100)
    test_dataset=test_dataset,           # Dataset de proba
    validation_size=0,         
    dfs_model_module=DDS_Classifier,     # Modelo DDS con autoencoder
    dfs_model_module_kwargs={            # Parámetros do modelo
        "autoencoder": SimpleAutoencoder, # Tipo de autoencoder
        "n_features_to_select": 1,        # Número de features a seleccionar
        "zeta": 1.0,                      # Parámetro de regularización do DDS
        "training_strategy": 0,            # Estratexia de adestramento
        "enc_channels": {'input_channels':3, 'output_channels': 3, 'base_channels':16},
        "baseline": False,
        "gamma": .1,
        "penalty_loss": False
    },
    cl_epochs=350,                        # Número de épocas de adestramento
    batch_size=512,                       # Tamaño do batch
    num_experiments=5,                    # Número de experimentos repetidos
    project_name="dfs_CIFAR100_cesga",   # Nome do proxecto en WandB
    experiment_name="dfs_simple"          # Nome do experimento en WandB
)

# ---------------------------------------------------------
# Execución do experimento
# ---------------------------------------------------------
if __name__ == "__main__":
    execution.run_experiments()
