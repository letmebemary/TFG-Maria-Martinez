import torch
import numpy as np
from typing import Optional, Dict, Union, Tuple
from torch.utils.data import DataLoader, Dataset, Subset
import pytorch_lightning as pl
from sklearn.metrics import classification_report
from imblearn.metrics import specificity_score

# Importación dos métodos de ataque adversario
from attacks.fast_gradient_method import fast_gradient_method
from attacks.projected_gradient_descent import projected_gradient_descent
from attacks.carlini_wagner_l2 import carlini_wagner_l2
from attacks.spsa import spsa
from attacks.sparse_l1_descent import sparse_l1_descent


def calculate_distortion_metrics(original, adversarial):
    """
    Calcula métricas de distorsión entre imaxes orixinais e adversarias.
    Asume que `original` e `adversarial` son tensores en rango [0,1] co formato CHW.
    """
    # Escalar de [0,1] → [0,255] e converter a numpy
    original_np = (original * 255).cpu().numpy().astype(np.uint8)
    adversarial_np = (adversarial.detach() * 255).cpu().numpy().astype(np.uint8)
    
    # Converter de CHW → HWC se a imaxe ten 3 canles
    if original_np.shape[0] == 3:
        original_np = np.transpose(original_np, (1, 2, 0))
        adversarial_np = np.transpose(adversarial_np, (1, 2, 0))
    
    # Diferencia entre imaxes
    diff = adversarial_np.astype(np.float32) - original_np.astype(np.float32)
    
    # Métricas físicas de distorsión
    L2_norm = np.sqrt(np.sum(diff ** 2))
    L_inf_norm = np.max(np.abs(diff))
    mse = np.mean(diff ** 2)
    PSNR = 10 * np.log10((255 ** 2) / mse) if mse > 0 else float('inf')
    
    return {
        "L2_norm": L2_norm,
        "L_inf_norm": L_inf_norm,
        "PSNR": PSNR,
    }


class Test:
    """
    Clase para probar un modelo de selección de características (DFS) 
    fronte a ataques adversarios en datasets de imaxes.
    """
    def __init__(self,
                 dataset: Dataset,
                 dataset_name: str,
                 dfs_model_module: pl.LightningModule,
                 dfs_model_module_kwargs: Dict = {},
                 test_dataset: Optional[Dataset] = None,
                 validation_size: Optional[float] = None,
                 test_size: Optional[float] = 0.2,
                 collate_preprocessing_fn: Optional[callable] = None,
                 loaders_workers: int = 1,
                 cl_epochs: int = 100,
                 log_interval: Optional[int] = None,
                 seed: int = 42,
                 n_features: int = 10,
                 zeta: float = 0.0,
                 num_experiments: int = 5,
                 batch_size: Union[int, Tuple[int, int, int]] = 512,
                 project_name: str = "dfs_xxx",
                 experiment_name: str = "dfs_xxx"):
        
        # Almacenamos configuración xeral
        self.dataset = dataset
        self.dataset_name = dataset_name
        self.test_dataset = test_dataset
        self.collate_fn = collate_preprocessing_fn
        self.loaders_workers = loaders_workers

        # Dimensión da entrada a partir dun exemplo do dataset
        example, _ = dataset[0]
        self.input_dim = example.size()

        # Gardamos kwargs do modelo DFS, engadindo dimensión e parámetros fixos
        self.dfs_model_module = dfs_model_module
        self.dfs_model_module_kwargs = dfs_model_module_kwargs
        self.dfs_model_module_kwargs["input_dim"] = self.input_dim
        self.dfs_model_module_kwargs['n_features_to_select'] = n_features 
        self.dfs_model_module_kwargs['zeta'] = zeta

        # Parámetros de reproducibilidade e configuración
        self.seed = seed
        self.cl_epochs = cl_epochs
        self.num_experiments = num_experiments
        self.n_features = n_features
        self.zeta = zeta

        # Configuración do batch size
        if isinstance(batch_size, int):
            self.batch_size = (batch_size, batch_size, batch_size)
        elif isinstance(batch_size, tuple):
            self.batch_size = batch_size
        
        # Outros parámetros
        self.log_interval = log_interval
        self.validation_size = validation_size
        self.test_size = test_size
        self.project_name = project_name
        self.experiment_name = experiment_name

    def run_experiments(self, **trainer_kwargs):
    
        """Carga o modelo gardado e avalíao no dataset de test."""
        dfs_model = self.dfs_model_module(**self.dfs_model_module_kwargs)

        # Ruta do modelo previamente adestrado
        model_path = f"dfs_model_{self.n_features}features.pth"
        dfs_model.load_state_dict(torch.load(model_path, weights_only=True))
        dfs_model.eval()

        print(f"🔎 Proba do modelo DFS con {self.n_features} features e zeta={self.zeta}")
        self.evaluate_model(dfs_model, self.test_dataset, self.n_features)

    def evaluate_model(self, model, test_dataset, n_features):
        """
        Avaliación do modelo con e sen ataques adversarios.
        """
        # Usamos só un subconxunto do test (primeiras 1000 mostras)
        subset_indices = list(range(1000))
        subset_test_dataset = Subset(test_dataset, subset_indices)
        test_loader = DataLoader(
            subset_test_dataset,
            batch_size=self.batch_size[2],
            shuffle=False,
            num_workers=self.loaders_workers,
            collate_fn=self.collate_fn
        )
        
        # Definición dos ataques adversarios
        attack_methods = {
            'Carlini': lambda m, x: carlini_wagner_l2(m, x, 10),
            'SparseL1': lambda m, x: sparse_l1_descent(m, x, 15, 1, 20),
            'PGD': lambda m, x: projected_gradient_descent(m, x, 0.2, 0.02, 20, np.inf),
            'FGM': lambda m, x: fast_gradient_method(m, x, 0.2, np.inf),
            'SPSA': lambda m, x: spsa(m, x, 3, 20)
        }

        # Listas para gardar resultados
        all_labels = []
        all_preds_original = []
        attack_preds = {name: [] for name in attack_methods.keys()}
        distortion_metrics = {name: [] for name in attack_methods.keys()}

        # Iteramos sobre o test
        for images, labels in test_loader:
            # Predicións sen ataque
            all_labels.append(labels.cpu().numpy())
            preds_original = self.get_predictions(model, images)
            all_preds_original.append(preds_original.cpu().numpy())

            # Predicións con cada ataque
            for attack_name, attack_fn in attack_methods.items():
                adv_images = attack_fn(model, images)
                attack_preds[attack_name].append(
                    self.get_predictions(model, adv_images).cpu().numpy()
                )

                # Métricas de distorsión por cada imaxe
                for orig, adv in zip(images, adv_images):
                    metrics = calculate_distortion_metrics(orig, adv)
                    distortion_metrics[attack_name].append(metrics)

        # Concatenamos resultados
        all_labels = np.concatenate(all_labels)
        all_preds_original = np.concatenate(all_preds_original)
        attack_preds = {name: np.concatenate(preds) for name, preds in attack_preds.items()}

        # Gardamos reporte sen ataque
        self.save_metrics(all_labels, all_preds_original, "original", n_features)

        # Gardamos reporte con ataques
        for attack_name, preds in attack_preds.items():
            self.save_metrics(all_labels, preds, attack_name, n_features, distortion_metrics[attack_name])

    def get_predictions(self, model, images):
        """Obtén a clase predita a partir das probabilidades do modelo."""
        outputs = model(images)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=1)
        return torch.argmax(probabilities, dim=1)

    def save_metrics(self, labels, preds, attack_name, n_features, distortion_metrics_list=None):
        """
        Gárdase un ficheiro .txt co informe de clasificación e métricas de distorsión.
        """
        target_names = [f'{i}' for i in range(10)]
        report = classification_report(labels, preds, target_names=target_names)
        specificity = specificity_score(labels, preds, average='macro')

        # Se hai métricas de distorsión, calcúlase a media
        distortion_report = ""
        if distortion_metrics_list is not None and len(distortion_metrics_list) > 0:
            L2_vals = [m["L2_norm"] for m in distortion_metrics_list]
            L_inf_vals = [m["L_inf_norm"] for m in distortion_metrics_list]
            PSNR_vals = [m["PSNR"] for m in distortion_metrics_list]

            distortion_report = (
                f"\nDistorsión Promedio:\n"
                f"L2 Norm: {np.mean(L2_vals):.4f}\n"
                f"L_inf Norm: {np.mean(L_inf_vals):.4f}\n"
                f"PSNR: {np.mean(PSNR_vals):.4f}\n"
            )

        # Nome do ficheiro de saída
        filename = f"classification_report_{attack_name}_{n_features}features.txt"
        with open(filename, "w") as f:
            f.write(report)
            f.write("\n\n")
            f.write(f"Specificity: {specificity}\n")
            if distortion_report:
                f.write(distortion_report)
