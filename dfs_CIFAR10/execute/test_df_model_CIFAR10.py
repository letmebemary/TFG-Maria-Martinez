import os
import sys
from torchvision import transforms
from torchvision.datasets import CIFAR10

# --- Configuración de rutas ---
# Engadimos o directorio `src` ao PYTHONPATH para poder importar módulos locais
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src'))
sys.path.append(src_dir)

# --- Importación de módulos do proxecto ---
from main_test_adv import Test
from dfs import DDS_Classifier
from conv_autoencoder import UNet  # Autoencoder convolucional 
# from simple_autoencoder import SimpleAutoencoder  # Autoencoder simple

# --- Ruta ao dataset ---
dataset_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'datasets'))

# --- Transformacións aplicadas ao dataset ---
transform = transforms.Compose([
    transforms.ToTensor(),  
])

# --- Carga do dataset de test ---
test_dataset = CIFAR10(
    root=dataset_dir,
    train=False,
    transform=transform
)

# --- Configuración da execución ---
execution = Test(
    dataset=test_dataset,
    dataset_name="CIFAR10",
    test_dataset=test_dataset,
    validation_size=None,   
    dfs_model_module=DDS_Classifier,
    dfs_model_module_kwargs={
        "autoencoder": UNet,                   
        "n_features_to_select": 10,            
        "zeta": 1.0,                           
        "training_strategy": 0,                
        "baseline": False,                     
        "gamma": 0.1,                          
        "enc_channels": {                      
            'input_channels': 3,
            'output_channels': 3,
            'base_channels': 16
        },
        "penalty_loss": False                  
    },
    cl_epochs=1,             
    batch_size=512,          
    num_experiments=5,       
    project_name="dfs_CIFAR10",
    experiment_name="dfs_simple"
)

# --- Lanzamento da proba ---
if __name__ == "__main__":
    execution.run_experiments()
    # Execútase a proba do modelo DFS fronte a ataques adversarios en CIFAR-10
