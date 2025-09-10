
# Se definen funciones útiles que se emplearán durante los experimentos


### FUNCIONES PARA NORMALIZAR Y DESNORMALIZAR
# Para MNIST
def normalize_mnist(tensor):
    return (tensor - 0.1307) / 0.3081

def denormalize_mnist(tensor):
    return tensor * 0.3081 + 0.1307

