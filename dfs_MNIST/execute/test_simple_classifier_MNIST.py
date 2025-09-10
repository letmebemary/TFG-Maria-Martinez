import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import MNIST
from torchvision import transforms
from utils import normalize_mnist
from simpleClassifier import SimpleClassifier
from lightningModuleSimple import SimpleClassifierModule

# Agrega o directorio src ao path para importar módulos propios
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src'))
sys.path.append(src_dir)

# Ataques adversarios
from attacks.fast_gradient_method import fast_gradient_method
from attacks.projected_gradient_descent import projected_gradient_descent
from attacks.carlini_wagner_l2 import carlini_wagner_l2
from attacks.sparse_l1_descent import sparse_l1_descent
from attacks.spsa import spsa

# Metricas
from sklearn.metrics import classification_report
from imblearn.metrics import specificity_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def calculate_distortion_metrics(original, adversarial):
    original_np = (original * 255).cpu().numpy().astype(np.uint8)
    adversarial_np = (adversarial.detach() * 255).cpu().numpy().astype(np.uint8)

    if original_np.shape[0] == 3:
        original_np = np.transpose(original_np, (1, 2, 0))
        adversarial_np = np.transpose(adversarial_np, (1, 2, 0))

    diff = adversarial_np.astype(np.float32) - original_np.astype(np.float32)

    L2_norm = np.sqrt(np.sum(diff ** 2))
    L_inf_norm = np.max(np.abs(diff))
    mse = np.mean(diff ** 2)
    PSNR = 10 * np.log10((255 ** 2) / mse) if mse > 0 else float('inf')

    return {
        "L2_norm": L2_norm,
        "L_inf_norm": L_inf_norm,
        "PSNR": PSNR,
    }


def get_predictions(model, images):
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=1) if isinstance(outputs, tuple) else torch.nn.functional.softmax(outputs, dim=1)
    return torch.argmax(probabilities, dim=1)


def evaluate_with_adversarial_attacks(model, test_loader, output_dir="adv_results"):
    os.makedirs(output_dir, exist_ok=True)

    model.to(device)
    model.eval()

    attack_methods = {
        'FGM': lambda m, x: fast_gradient_method(m, x, 0.2, np.inf),
        'PGD': lambda m, x: projected_gradient_descent(m, x, 0.2, 0.02, 20, np.inf),
        'Carlini': lambda m, x: carlini_wagner_l2(m, x, 100),
        'SparseL1': lambda m, x: sparse_l1_descent(m, x, 15, 1, 20),
        'SPSA': lambda m, x: spsa(m, x, 3, 20)
    }

    all_labels = []
    all_preds_original = []
    attack_preds = {name: [] for name in attack_methods}
    distortion_metrics = {name: [] for name in attack_methods}

    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        all_labels.append(labels.cpu().numpy())

        preds_original = get_predictions(model, images)
        all_preds_original.append(preds_original.cpu().numpy())

        for attack_name, attack_fn in attack_methods.items():
            adv_images = attack_fn(model, images)
            preds_adv = get_predictions(model, adv_images)
            attack_preds[attack_name].append(preds_adv.cpu().numpy())

            for orig, adv in zip(images, adv_images):
                distortion = calculate_distortion_metrics(orig, adv)
                distortion_metrics[attack_name].append(distortion)

    all_labels = np.concatenate(all_labels)
    all_preds_original = np.concatenate(all_preds_original)
    attack_preds = {name: np.concatenate(preds) for name, preds in attack_preds.items()}

    # Guardar resultados sen ataque
    save_metrics(all_labels, all_preds_original, "original", output_dir)

    # Guardar resultados con ataque
    for attack_name, preds in attack_preds.items():
        save_metrics(all_labels, preds, attack_name, output_dir, distortion_metrics[attack_name])


def save_metrics(labels, preds, attack_name, output_dir, distortion_metrics_list=None):
    report = classification_report(labels, preds, digits=4)
    specificity = specificity_score(labels, preds, average='macro')

    filename = os.path.join(output_dir, f"classification_report_MNIST_{attack_name}.txt")
    with open(filename, "w") as f:
        f.write(f"Attack: {attack_name}\n\n")
        f.write(report)
        f.write(f"\nSpecificity: {specificity:.4f}\n")

        if distortion_metrics_list:
            L2_vals = [m["L2_norm"] for m in distortion_metrics_list]
            L_inf_vals = [m["L_inf_norm"] for m in distortion_metrics_list]
            PSNR_vals = [m["PSNR"] for m in distortion_metrics_list]

            f.write("\n--- Distortion Metrics ---\n")
            f.write(f"L2 Mean: {np.mean(L2_vals):.4f}\n")
            f.write(f"L_inf Mean: {np.mean(L_inf_vals):.4f}\n")
            f.write(f"PSNR Mean: {np.mean(PSNR_vals):.4f}\n")


if __name__ == "__main__":

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(normalize_mnist)
    ])

# --- Preparación dos datos ---
    dataset_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'datasets'))
    test_dataset = MNIST(root=dataset_dir, train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

    # Modelo base
    example, _ = test_dataset[0]
    input_shape = example.size()

    model = SimpleClassifier(
        input_dim=np.prod(input_shape),
        hidden_dim1=400, hidden_dim2=200, hidden_dim3=100, hidden_dim4=40,
        num_classes=10
    )
    classifier_module = SimpleClassifierModule(model=model, num_classes=10, learning_rate=1e-3)
    classifier_module.load_state_dict(torch.load("classifier_model_MNIST.pth"))
    classifier_module.eval()

    # Evaluación con ataques adversariales
    evaluate_with_adversarial_attacks(classifier_module, test_loader)
