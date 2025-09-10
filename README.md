# DFS
Implementación das probas para o análise da robustez dun modelo de selección de características dinámico ante
ataques adversarios, do TFG de María Martínez Sotelo.

### Estructura

O código estrutúrase en tres carpetas segundo o dataset que se emprega: `dfs_MNIST`, `dfs_CIFAR10` e `dfs_CIFAR100`.

Dentro de cada unha destas carpetas, atopamos dúas carpetas máis. Unha que contén o conxunto de datos do experimento, chamada datasets, e outra que inclúe os arquivos para executar as diferentes aproximacións. Esta última carpeta chámase `execute` e contén 5 archivos *.py*:

- `execute_dfs_simple_{dataset}.py` para executar o modelo empregando un autoencoder simple.
- `execute_dfs_conv_{dataset}.py` para executar o modelo empregando un autoencoder convolucional Unet.
- `execute_simple_classifier_{dataset}.py` para executar o modelo de clasificador convencional sen selección de características.
- `test_dfs_model_{dataset}.py` para executar as probas do modelo de selección de características fronte a ataques adversarios.
- `test_simple_classifier_{dataset}.py` para executar as probas do modelo de clasificador convencional sen selección de características fronte a ataques adversarios.


NOTA: os datasets deben descargarse previamente.

### Conxunto de Datos

Os datos utilizados neste proxecto son o conxunto MNIST, o conxunto CIFAR10 e CIFAR100, os cales obtéñense directamente de *torchvision.datasets*.
