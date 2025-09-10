import os
import sys
from torchvision import transforms
from torchvision.datasets import MNIST

# --- Configuración de rutas ---
# Engadimos o directorio `src` ao PYTHONPATH para poder importar módulos locais
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src'))
sys.path.append(src_dir)

# --- Importación de módulos do proxecto ---
from main_test_adv import Test
from dfs import DDS_Classifier
from simple_autoencoder import SimpleAutoencoder
from utils import normalize_mnist

# --- Ruta ao dataset ---
dataset_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'datasets'))

# --- Transformacións aplicadas ao dataset ---
transform = transforms.Compose([
    transforms.ToTensor(),             # Convértese a tensor
    transforms.Lambda(normalize_mnist) # Normalización específica de MNIST
])

# --- Carga do dataset de test ---
test_dataset = MNIST(
    root=dataset_dir,
    train=False,
    transform=transform
)

# --- Configuración da execución ---
execution = Test(
    dataset=test_dataset,
    dataset_name="MNIST",
    test_dataset=test_dataset,
    validation_size=0.2,
    dfs_model_module=DDS_Classifier,
    dfs_model_module_kwargs={
        "autoencoder": SimpleAutoencoder,
        "n_features_to_select": 100,  # Número de features a seleccionar
        "zeta": 1.0                   # Parámetro de regularización
    },
    cl_epochs=100,
    batch_size=512,
    project_name="dfs_MNIST",
    experiment_name="dfs_simple"
)

# --- Lanzamento da proba ---
if __name__ == "__main__":
    execution.run_experiments()
    # Execútase a proba do modelo DFS fronte a ataques adversariais
