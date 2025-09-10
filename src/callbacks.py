
# Se definen los callbacks

import wandb
import torch
import numpy as np
import io
import matplotlib.pyplot as plt

from pytorch_lightning.callbacks import Callback

from utils import denormalize_mnist, denormalize_cifar10



### CALLBACK PARA MANEJAR ESTRATEGIAS DE ENTRENAMIENTO

class StrategyCallback(Callback):
    def __init__(self, epochs):
        super().__init__()
        self.epochs = epochs

    def on_train_epoch_start(self, trainer, pl_module):
        '''
        Cuando se emplea la estrategia 2, orquesta el entrenamiento para entrenar primero el dds y luego el bias
        '''
        current_epoch = trainer.current_epoch

        if pl_module.training_strategy == 2:
            if current_epoch < self.epochs // 2: #primera parte del entrenamiento
                for param in pl_module.bias.parameters():
                    param.requires_grad = False
            else: #segunda parte del entrenamiento
                if current_epoch == self.epochs // 2: # reinicia el learning rate y el scheduler
                    for group in trainer.optimizers[0].param_groups:
                        group['lr'] = pl_module.learning_rate
                    new_scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizers[0], 
                                                             step_size=pl_module.step_size, gamma=pl_module.gamma)
                    pl_module.schedulers = [new_scheduler] #se reinicia el scheduler cuando se empieza a entrenar el bias

                for param in pl_module.dds_autoencoder.parameters():
                    param.requires_grad = False
                for param in pl_module.dds.parameters():
                    param.requires_grad = False
                for param in pl_module.bias.parameters():
                    param.requires_grad = True


    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        '''
        Cuando se emplea la estrategia 3, orquesta el entrenamiento para entrenar el bias 
        '''
        if pl_module.training_strategy == 3:
            times_training_dds_over_bias = pl_module.times_training_dds_over_bias
            p_dds = 1 / (1 + times_training_dds_over_bias) #se establecen los porcentajes
            p_bias = 1 - p_dds

            freeze_bias = np.random.choice([True, False], p=[p_bias, p_dds])
            if freeze_bias:
                for param in pl_module.bias.parameters():
                    param.requires_grad = False
                for param in pl_module.dds_autoencoder.parameters():
                    param.requires_grad = True
                for param in pl_module.dds.parameters():
                    param.requires_grad = True
            else:
                for param in pl_module.dds_autoencoder.parameters():
                    param.requires_grad = False
                for param in pl_module.dds.parameters():
                    param.requires_grad = False
                for param in pl_module.bias.parameters():
                    param.requires_grad = True



### CALLBACK PARA LOGGEAR MAPAS DE CALOR

class HeatmapLogger(Callback):
    def __init__(self):
        super().__init__()
        self.names = {'train': 'Entrenamiento', 'val': 'Validación', 'test': 'Test'}

    def log_heatmaps(self, pl_module, stage):
        tensor = pl_module.times_selected[stage]

        # Calcula el número de canales
        num_channels = tensor.shape[0]

        # Crea una figura con una fila de subplots
        fig, axs = plt.subplots(1, num_channels, figsize=(num_channels*4, 4))

        # Añade un título general a la figura
        plt.suptitle(self.names[stage], fontsize=16)

        # Para cada canal en el tensor
        for i in range(num_channels):
            # Selecciona el subplot correspondiente
            ax = axs[i] if num_channels > 1 else axs

            channel = tensor[i].cpu()

            # Crea el mapa de calor
            cax = ax.imshow(channel.detach().numpy(), cmap='Blues')
            colorbar = fig.colorbar(cax, ax=ax)

            colorbar.locator = plt.MaxNLocator(integer=True) #se indica que los ticks de la barra de color sean enteros
            colorbar.update_ticks()

            ax.set_title(f'Channel {i}')

        # Ajusta la separación entre los subplots
        plt.subplots_adjust(wspace=0.5)

        # Guarda la figura en un buffer
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)

        # Loggea la imagen en wandb
        wandb.log({f'{stage}_times_selected': wandb.Image(plt)})

        # Cierra la figura para evitar que se muestren gráficos superpuestos
        plt.close(fig)

    def on_train_end(self, trainer, pl_module):
        self.log_heatmaps(pl_module, 'train')

    def on_validation_end(self, trainer, pl_module):
        self.log_heatmaps(pl_module, 'val')

    def on_test_end(self, trainer, pl_module):
        self.log_heatmaps(pl_module, 'test')



### CALLBACK PARA LOGGEAR METRICAS

class LogMetricsCallback(Callback):
    def __init__(self, fase):
        super().__init__()
        self.fase = fase

    def shared_epoch_end(self, stage, trainer, pl_module):
        metrics = {}

        if self.fase == 'classification':
            # Se obtiene el valor del accuracy
            avg_accuracy = pl_module.accuracy[f'{stage}_acc'].compute()
            metrics[f'{self.fase}_{stage}_accuracy'] = avg_accuracy

            # Se resetea la métrica de precisión
            pl_module.accuracy[f'{stage}_acc'].reset()


        # Se obtiene el valor del loss
        avg_loss = torch.stack(pl_module.step_outputs[stage]).mean()
        metrics[f'{self.fase}_{stage}_loss'] = avg_loss

        pl_module.step_outputs[stage] = [] #se reinicia el objeto que almacena el loss
            
        # Se loggean las métricas
        pl_module.log_dict(metrics, on_epoch=True, prog_bar=True, sync_dist=True)


    def on_train_epoch_end(self, trainer, pl_module):
        self.shared_epoch_end("train", trainer, pl_module)

    def on_validation_epoch_end(self, trainer, pl_module):
        self.shared_epoch_end("val", trainer, pl_module)

    def on_test_epoch_end(self, trainer, pl_module):
        self.shared_epoch_end("test", trainer, pl_module)



### CALLBACK PARA delta DECAY

class DeltaDecay(Callback):
    def __init__(self, delta, cl_epochs, strategy):
        super().__init__()
        self.delta = delta
        self.half_epochs = cl_epochs // 4 if strategy == 2 else cl_epochs // 2
        self.delta_reduction = self.delta / self.half_epochs  #cantidad a reducir 'delta' en cada epoch
        self.strategy = strategy

    def shared_epoch_start(self, stage, trainer, pl_module):
        current_epoch = trainer.current_epoch

        if self.strategy == 2: #se 
            current_epoch = current_epoch%(self.half_epochs*2)
            if current_epoch == 0:
                pl_module.delta = self.delta #se reinicia para cuando empiece a entrenar el Bias
        
        if current_epoch >= 1 and current_epoch < self.half_epochs and pl_module.delta > 0.1:
            pl_module.delta -= self.delta_reduction
        elif current_epoch == self.half_epochs:
            pl_module.delta = 0.1 #para evitar problemas de redondeo
        
        
    def on_train_epoch_start(self, trainer, pl_module):
        self.shared_epoch_start("train", trainer, pl_module)













