
import torch
import numpy as np
import torchmetrics
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from typing import Union, Sequence, Optional

from conv_autoencoder import UNet
from simple_autoencoder import SimpleAutoencoder
from dds_model import DDS
from l2x import Sample_Concrete

    

class DDS_Classifier(pl.LightningModule):
    def __init__(self, 
                 autoencoder: nn.Module, 
                 n_features_to_select: int, 
                 input_dim: Union[torch.Size, Sequence[int], int],
                 method: Optional[str] = 'dds',
                 baseline: Optional[bool] = False,
                 training_strategy: Optional[int] = 0,
                 times_training_dds_over_bias: Optional[int] = 3,
                 penalty_loss: Optional[bool] = False,
                 hidden_dims = {'hidden_dim1': 200, 'hidden_dim2': 100, 'hidden_dim3': 50, 'hidden_dim4': 20}, 
                 enc_channels = {'input_channels':1, 'output_channels': 1, 'base_channels':16}, 
                 num_classes = 10, 
                 alpha = 0.1, beta = 2/3, delta_min = .2, delta_decay = .975, landa = 0.3, zeta = 10,
                 learning_rate = 1e-3,
                 step_size = 200, gamma = 0.2,
                 experiment_number = None):
        
        super(DDS_Classifier, self).__init__()

        self.baseline = baseline
                
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.n_features_to_select = n_features_to_select
        self.alpha = alpha
        self.beta = beta
        self.delta_min = delta_min
        self.delta_decay = delta_decay
        self.delta = 1.
        self.landa = landa
        self.zeta = zeta
        self.learning_rate = learning_rate
        self.step_size = step_size
        self.gamma = gamma
        self.experiment_number = experiment_number
        self.training_strategy = None if training_strategy == 0 else training_strategy
        self.times_training_dds_over_bias = times_training_dds_over_bias
        self.penalty_loss = penalty_loss

        self.accuracy = nn.ModuleDict({
            'train_acc': torchmetrics.Accuracy(task="multiclass", num_classes=self.num_classes),
            'test_acc': torchmetrics.Accuracy(task="multiclass", num_classes=self.num_classes)
        })

        self.loss_function = nn.CrossEntropyLoss()

        self.step_outputs = {'train':[],'test':[]} #para almacenar o loss

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.times_selected = {'train': torch.zeros(self.input_dim, device = device), 
                               'test': torch.zeros(self.input_dim, device = device)} 

        # Se definen os modelos autoencoder, dds, l2x, bias e clasificador
        if autoencoder == UNet:
            autoencoder_kwargs = enc_channels
        else:
            autoencoder_kwargs = {'input_dim': np.prod(self.input_dim)}
            autoencoder_kwargs.update(hidden_dims)

        self.dds_autoencoder = autoencoder(**autoencoder_kwargs)
        self.bias = autoencoder(**autoencoder_kwargs)

        self.method = method
        self.dds = DDS(n_features_to_select = self.n_features_to_select, alpha = self.alpha, beta = self.beta, delta = self.delta)
        self.l2x = Sample_Concrete(k = self.n_features_to_select)

        self.classifier = nn.Sequential(
            nn.Linear(np.prod(self.input_dim), self.num_classes)
        )

        self.save_hyperparameters()

        self.phase = 'classification'
        

    def forward(self, x):
        # Primeiro aplseica o dds autoencoder
        encoded = self.dds_autoencoder(x)

        if self.method == 'dds' and not self.baseline:
            s, m = self.dds(encoded)

            # Calculo da penalización do loss
            penalty = F.binary_cross_entropy(torch.clamp(self.n_features_to_select * s, 0, 1), m)

            if self.training_strategy:
                b = self.bias(x)
                masked_data = s*m*(x+b)
            else:
                masked_data = s*m*x
        else:
            if not self.baseline:
                m = self.l2x(encoded)
                masked_data = m*x
            else:
                masked_data = x
                m = torch.ones(x.size(), device=x.device)
            
            penalty = torch.zeros(x.size(), device=x.device)
            s = torch.ones(x.size(), device=x.device)
        
        # Aplicar clasificador sobre a entrada aplanada
        masked_data = masked_data.view(masked_data.size(0), -1)
        output = self.classifier(masked_data)

        return output, penalty, m, s
        

    def shared_step(self, batch, stage):
        x, y = batch
        y_hat, penalty, mask, s = self(x)

        loss = self.loss_function(y_hat, y)

        if self.penalty_loss:
            penalty_vals = self.landa*torch.sum(nn.ReLU()(penalty - 1))
            loss += penalty_vals.mean()

        # nova pérdida entre s e mask
        loss += self.zeta * penalty
        
        self.step_outputs[stage].append(loss)

        # Cálculo da precisión
        probabilities = torch.softmax(y_hat, dim=1)
        predictions = torch.argmax(probabilities, dim=1)
        self.accuracy[f'{stage}_acc'].update(predictions, y)

        # Actualización de cantas veces se seleccionou cada feature
        self.times_selected[stage] += mask.sum(dim=0)

        return loss

    def shared_epoch_end(self, stage):
        acc = self.accuracy[f'{stage}_acc'].compute()
        print(f'{stage}_acc = {acc:.4f}')
        self.accuracy[f'{stage}_acc'].reset()

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, "train")            

    def test_step(self, batch, batch_idx):
        return self.shared_step(batch, "test")

    def on_train_epoch_end(self) -> None:
        self.delta = max(self.delta_min, self.delta_decay * self.delta)
        self.dds.delta = self.delta



    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=self.step_size, gamma=self.gamma)
        return [optimizer], [scheduler]


