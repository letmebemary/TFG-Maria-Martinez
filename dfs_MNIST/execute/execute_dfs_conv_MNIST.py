
import os
import sys

from torchvision import transforms
from torchvision.datasets import MNIST

# Se obtiene la ruta absoluta del código fuente y se agrega a sys.path
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src'))
sys.path.append(src_dir)

from main_class import Execution

from dfs import DDS_Classifier
from conv_autoencoder import UNet

from utils import normalize_mnist



dataset_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'datasets'))
transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(normalize_mnist)
        ])

train_dataset = MNIST(root=dataset_dir, train=True, transform=transform)
test_dataset = MNIST(root=dataset_dir, train=False, transform=transform)


execution = Execution(dataset = train_dataset,
                      dataset_name = "MNIST",
                      test_dataset = test_dataset,
                      validation_size = 0.2,
                      dfs_model_module = DDS_Classifier,
                      dfs_model_module_kwargs = {
                          "autoencoder": UNet,
                          "n_features_to_select": 1,
                          "zeta" : 1.0,
                      },
                      cl_epochs = 100,
                      batch_size = 512,
                      num_experiments = 5,
                      project_name = "dfs_MNIST",
                      experiment_name = "dfs_conv")



if __name__ == "__main__":
    execution.run_experiments()


import os
import sys
from torchvision import transforms
from torchvision.datasets import MNIST

# ---------------------------------------------------------
# Engadimos o directorio src ao path para poder importar módulos propios
# ---------------------------------------------------------
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src'))
sys.path.append(src_dir)

# ---------------------------------------------------------
# Importación da clase Execution que xestiona os experimentos
# e do modelo DDS_Classifier xunto co autoencoder UNet
# ---------------------------------------------------------
from main_class import Execution
from dfs import DDS_Classifier
from conv_autoencoder import UNet

# Función auxiliar para normalizar MNIST
from utils import normalize_mnist

# ---------------------------------------------------------
# Preparación do dataset MNIST con transformacións
# ---------------------------------------------------------
dataset_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'datasets'))

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(normalize_mnist)  # Normaliza os píxeles entre 0 e 1
])

# Carga dos datasets de adestramento e test
train_dataset = MNIST(root=dataset_dir, train=True, transform=transform)
test_dataset = MNIST(root=dataset_dir, train=False, transform=transform)

# ---------------------------------------------------------
# Configuración do experimento con Execution
# ---------------------------------------------------------
execution = Execution(
    dataset=train_dataset,               # Dataset de adestramento
    dataset_name="MNIST",                # Nome do dataset
    test_dataset=test_dataset,           # Dataset de proba
    validation_size=0,      
    dfs_model_module=DDS_Classifier,     # Modelo DDS con autoencoder
    dfs_model_module_kwargs={            # Parámetros do modelo
        "autoencoder": UNet,             # Autoencoder tipo UNet (convolucional)
        "n_features_to_select": 1,       # Número de features a seleccionar
        "zeta" : 1.0,                    # Parámetro de regularización do DDS
    },
    cl_epochs=100,                       # Número de épocas de adestramento
    batch_size=512,                       # Tamaño do batch
    num_experiments=5,                   # Número de experimentos repetidos
    project_name="dfs_MNIST",            # Nome do proxecto en WandB
    experiment_name="dfs_conv"           # Nome do experimento en WandB
)

# ---------------------------------------------------------
# Execución do experimento
# ---------------------------------------------------------
if __name__ == "__main__":
    execution.run_experiments()
