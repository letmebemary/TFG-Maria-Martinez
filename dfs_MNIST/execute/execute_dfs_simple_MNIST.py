import os
import sys
from torchvision import transforms
from torchvision.datasets import MNIST

# Agrega o directorio src ao path para importar módulos propios
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src'))
sys.path.append(src_dir)

# Importa a clase Execution que orquesta os experimentos
from main_class import Execution

# Importa o modelo DDS e un autoencoder simple
from dfs import DDS_Classifier
from simple_autoencoder import SimpleAutoencoder

# Función auxiliar para normalizar MNIST
from utils import normalize_mnist

# ---------------------------------------------------------
# Preparación do dataset MNIST
# ---------------------------------------------------------
dataset_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'datasets'))

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(normalize_mnist)  # Normaliza os píxeles de MNIST
])

train_dataset = MNIST(root=dataset_dir, train=True, transform=transform)
test_dataset = MNIST(root=dataset_dir, train=False, transform=transform)

# ---------------------------------------------------------
# Configuración da execución do experimento
# ---------------------------------------------------------
execution = Execution(
    dataset=train_dataset,               # Dataset de adestramento
    dataset_name="MNIST",                # Nome do dataset
    test_dataset=test_dataset,           # Dataset de test
    validation_size=0,         
    dfs_model_module=DDS_Classifier,     # Modelo DDS
    dfs_model_module_kwargs={            # Argumentos do modelo
        "autoencoder": SimpleAutoencoder,
        "n_features_to_select": 1,
        "zeta" : 1.0,
        "training_strategy": 0,
        "baseline": False,
        "gamma": 0.1,
        "penalty_loss": False
    },
    cl_epochs=100,                       # Número de épocas de adestramento
    batch_size=512,                       # Tamaño do batch
    num_experiments=5,                   # Número de experimentos repetidos
    project_name="dfs_MNIST",            # Nome do proxecto en WandB
    experiment_name="dfs_simple"         # Nome do experimento en WandB
)

# ---------------------------------------------------------
# Execución do experimento
# ---------------------------------------------------------
if __name__ == "__main__":
    execution.run_experiments()
