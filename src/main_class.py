import torch
import random
import numpy as np
from typing import Optional, Dict, Union, Tuple
from torch.utils.data import DataLoader, Dataset, random_split

import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger

from callbacks import StrategyCallback, HeatmapLogger, LogMetricsCallback, DeltaDecay
import wandb


class Execution:
    """
    Clase que orquesta a execución dun experimento de clasificación DFS.
    Permite definir o número de características (n_features) e o parámetro zeta.
    """

    def __init__(self,
                 dataset: Dataset,
                 dataset_name: str,
                 dfs_model_module: pl.LightningModule,
                 dfs_model_module_kwargs: Dict = {},
                 zeta: float = 1.0,
                 n_features: int = 10,
                 test_dataset: Optional[Dataset] = None,
                 validation_size: Optional[float] = None,
                 test_size: Optional[float] = 0.2,
                 collate_preprocessing_fn: Optional[callable] = None,
                 loaders_workers: int = 1,
                 cl_epochs: int = 100,
                 log_interval: Optional[int] = None,
                 seed: int = 42,
                 batch_size: Union[int, Tuple[int, int, int]] = 512,
                 project_name: str = "dfs_xxx",
                 experiment_name: str = "dfs_xxx"):

        # Gardar datasets
        self.dataset = dataset
        self.test_dataset = test_dataset
        self.dataset_name = dataset_name

        # Gardar parámetros de características e zeta
        self.n_features = n_features
        self.zeta = zeta

        # Configuración de DataLoader
        self.collate_fn = collate_preprocessing_fn
        self.loaders_workers = loaders_workers
        self.validation_size = validation_size
        self.test_size = test_size

        # Obter dimensión de entrada do modelo
        example, _ = dataset[0]
        self.input_dim = example.size()

        # Modelo DFS
        self.dfs_model_module = dfs_model_module
        self.dfs_model_module_kwargs = dfs_model_module_kwargs
        self.dfs_model_module_kwargs["input_dim"] = self.input_dim
        self.dfs_model_module_kwargs["zeta"] = self.zeta
        self.dfs_model_module_kwargs["n_features_to_select"] = self.n_features

        # Sementes para reproducibilidade
        self.seed = seed
        self._set_seeds(self.seed)

        # Estratexia e epochs
        self.strategy = self.dfs_model_module_kwargs.get('training_strategy', 0)
        self.cl_epochs = cl_epochs if self.strategy in [0, 1, 4] else cl_epochs * 2

        # Parámetros adicionais
        self.delta = self.dfs_model_module_kwargs.get('delta', 1)
        self.project_name = project_name
        self.experiment_name = experiment_name

        # Batch size
        if isinstance(batch_size, int):
            self.batch_size = (batch_size, batch_size, batch_size)
        else:
            self.batch_size = batch_size

    def _set_seeds(self, seed):
        """Fixa sementes para reproducibilidade."""
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        random.seed(seed)

    def get_loaders(self):
        """Xera DataLoaders de train, val e test."""
        total_size = len(self.dataset)
        test_len = int(total_size * self.test_size)
        train_len = total_size - test_len
        train_dataset, test_dataset = random_split(self.dataset, [train_len, test_len])

        # Validación opcional
        if self.validation_size:
            val_len = int(train_len * self.validation_size)
            train_len = train_len - val_len
            train_dataset, val_dataset = random_split(train_dataset, [train_len, val_len])
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size[1],
                                    shuffle=False, num_workers=self.loaders_workers,
                                    collate_fn=self.collate_fn)
        else:
            val_loader = None

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size[0],
                                  shuffle=True, num_workers=self.loaders_workers,
                                  collate_fn=self.collate_fn)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size[2],
                                 shuffle=False, num_workers=self.loaders_workers,
                                 collate_fn=self.collate_fn)

        return train_loader, val_loader, test_loader

    def run_experiment(self, **trainer_kwargs):
        """Orquesta un único experimento."""
        # Fixar sementes aleatorias
        exp_seed = np.random.randint(0, 1000)
        self._set_seeds(exp_seed)

        print(f'\n- Número de GPUs dispoñibles: {torch.cuda.device_count()}')
        print(f'- Número de epochs: {self.cl_epochs}')
        print(f'- Estratexia de entrenamento: {self.strategy}')

        # Obter DataLoaders
        train_loader, val_loader, test_loader = self.get_loaders()

        # Ejecutar un experimento
        self._train_and_test(train_loader, val_loader, test_loader, **trainer_kwargs)

    def _train_and_test(self, train_loader, val_loader, test_loader, **trainer_kwargs):
        """Entrena e avalía o modelo DFS."""

        # Logger de wandb
        wandb_logger = WandbLogger(project=self.project_name,
                                   name=self.experiment_name)
        wandb_logger.log_hyperparams({'dataset': self.dataset_name,
                                      'batch_size': self.batch_size,
                                      'cl_epochs': self.cl_epochs})

        # Definir o modelo
        dfs_model = self.dfs_model_module(**self.dfs_model_module_kwargs)
        print(f"Features to select: {self.dfs_model_module_kwargs['n_features_to_select']} | Zeta: {self.dfs_model_module_kwargs['zeta']}")

        # Callbacks
        strategyCallback = StrategyCallback(self.cl_epochs)
        heatmapLogger = HeatmapLogger()
        logMetricsCallback_cl = LogMetricsCallback(fase="classification")
        delta_decay = DeltaDecay(self.delta, self.cl_epochs, self.strategy)

        # Trainer
        trainer = pl.Trainer(devices="auto",
                             accelerator="auto",
                             max_epochs=self.cl_epochs,
                             logger=wandb_logger,
                             callbacks=[strategyCallback, heatmapLogger, logMetricsCallback_cl, delta_decay],
                             **trainer_kwargs)

        # Entrenamento
        trainer.fit(dfs_model, train_loader, val_loader)

        # Avaliación
        trainer.test(dfs_model, test_loader)

        # Gardar modelo
        torch.save(dfs_model.state_dict(), f"dfs_model_{self.n_features}features.pth")
        print(f"Modelo gardado como 'dfs_model_{self.n_features}features.pth'")

        wandb.finish()
