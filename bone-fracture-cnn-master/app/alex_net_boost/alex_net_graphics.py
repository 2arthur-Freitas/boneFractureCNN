import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import torch
from torchvision import datasets, transforms

from app.alex_net.alex_net import AlexNet

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
FIG_SIZE = (12, 8)
DPI = 300

def load_results():
    if not os.path.exists('alexnet_results.pkl'):
        raise FileNotFoundError("alexnet_results.pkl não encontrado. Rode o treinamento primeiro.")
    with open('alexnet_results.pkl', 'rb') as f:
        return pickle.load(f)

def plot_training_curves(results):
    epochs = range(1, len(results['train_losses']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIG_SIZE)
    ax1.plot(epochs, results['train_losses'], 'b-', label='Train Loss')
    ax1.plot(epochs, results['val_losses'], 'r-', label='Val Loss')
    ax1.set_title('Curvas de Loss')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    ax2.plot(epochs, results['train_accuracies'], 'b-', label='Train Acc')
    ax2.plot(epochs, results['val_accuracies'], 'r-', label='Val Acc')
    ax2.set_title('Curvas de Accuracy')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig('alexnet_training_curves.png', dpi=DPI, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)
    plt.figure(figsize=FIG_SIZE)
    sns.heatmap(cm_norm, annot=cm, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                vmin=0, vmax=1,
                cbar_kws={'label': 'Proporção de Acerto por Classe Verdadeira'})
    plt.title('Matriz de Confusão')
    plt.xlabel('Predito')
    plt.ylabel('Verdadeiro')
    plt.tight_layout()
    plt.savefig('alexnet_confusion_matrix.png', dpi=DPI, bbox_inches='tight')
    plt.close()


def plot_metrics_per_class(report_dict, class_names):
    precision = [report_dict[cls]['precision'] for cls in class_names]
    recall = [report_dict[cls]['recall'] for cls in class_names]
    f1 = [report_dict[cls]['f1-score'] for cls in class_names]
    x = np.arange(len(class_names))
    width = 0.25
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.bar(x - width, precision, width, label='Precision')
    ax.bar(x, recall, width, label='Recall')
    ax.bar(x + width, f1, width, label='F1-Score')
    ax.set_xlabel('Classes')
    ax.set_ylabel('Scores')
    ax.set_title('Métricas por Classe')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig('alexnet_metrics_per_class.png', dpi=DPI, bbox_inches='tight')
    plt.close()

def plot_predictions_distribution(y_true, y_pred, class_names):
    true_counts = np.bincount(y_true, minlength=len(class_names))
    pred_counts = np.bincount(y_pred, minlength=len(class_names))
    x = np.arange(len(class_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.bar(x - width/2, true_counts, width, label='Labels Verdadeiros')
    ax.bar(x + width/2, pred_counts, width, label='Predições')
    ax.set_xlabel('Classes')
    ax.set_ylabel('Contagem')
    ax.set_title('Distribuição de Labels vs Predições')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig('alexnet_predictions_distribution.png', dpi=DPI, bbox_inches='tight')
    plt.close()

def plot_overfitting_check(results):
    epochs = range(1, len(results['train_losses']) + 1)
    train_val_diff_loss = np.array(results['train_losses']) - np.array(results['val_losses'])
    train_val_diff_acc = np.abs(np.array(results['train_accuracies']) - np.array(results['val_accuracies']))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIG_SIZE)
    ax1.plot(epochs, train_val_diff_loss, 'g-', label='Diff Loss')
    ax1.axhline(y=0, color='r', linestyle='--')
    ax1.set_title('Diferença de Loss (Train - Val)')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Diferença')
    ax1.legend()
    ax1.grid(True)
    ax2.plot(epochs, train_val_diff_acc, 'g-', label='Diff Acc (%)')
    ax2.axhline(y=0, color='r', linestyle='--')
    ax2.set_title('Diferença de Accuracy (Abs Train - Val)')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Diferença (%)')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig('alexnet_overfitting_check.png', dpi=DPI, bbox_inches='tight')
    plt.close()

def plot_convolutional_feature_maps():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AlexNet(num_classes=3)
    model_path = 'best_alexnet_model.pth' if os.path.exists('best_alexnet_model.pth') else 'alexnet_fractures.pth'
    if not os.path.exists(model_path):
        print(f"⚠️ {model_path} não encontrado. Pulando feature maps.")
        return
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    data_dir = '../data_filtered/val'
    if not os.path.exists(data_dir):
        print("⚠️ Dataset val não encontrado em ../data_filtered/val. Pulando feature maps.")
        return

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    if len(dataset) == 0:
        print("⚠️ Dataset val vazio. Pulando feature maps.")
        return

    img, label = dataset[0]
    img = img.unsqueeze(0).to(device)

    conv1_output = None
    def hook_fn(module, input, output):
        nonlocal conv1_output
        conv1_output = output

    hook = model.features[0].register_forward_hook(hook_fn)

    with torch.no_grad():
        _ = model(img)

    hook.remove()

    if conv1_output is None:
        print("⚠️ Falha ao capturar feature maps. Pulando.")
        return

    num_channels_to_plot = 16
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.ravel()

    for i in range(num_channels_to_plot):
        if i < conv1_output.shape[1]:
            fmap = conv1_output[0, i].cpu().detach().numpy()
            im = axes[i].imshow(fmap, cmap='viridis', aspect='auto')
            axes[i].set_title(f'Canal {i+1}')
            axes[i].axis('off')
            plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
        else:
            axes[i].axis('off')

    plt.suptitle(f'Feature Maps da Conv1 (imagem: classe {dataset.classes[label]})', fontsize=16)
    plt.tight_layout()
    plt.savefig('alexnet_convolutional_feature_maps.png', dpi=DPI, bbox_inches='tight')
    plt.close()
    print("✓ Gráfico de Feature Maps salvo: alexnet_convolutional_feature_maps.png")

def main():
    print("=== Gerando Gráficos de Análise para AlexNet ===")
    try:
        results = load_results()
        class_names = results['class_names']
        y_true = results['val_labels']
        y_pred = results['val_preds']

        # Gera relatório de classificação dinamicamente
        report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

        plot_training_curves(results)
        print("✓ Curvas de Loss/Accuracy")

        plot_confusion_matrix(y_true, y_pred, class_names)
        print("✓ Matriz de Confusão")

        plot_metrics_per_class(report_dict, class_names)
        print("✓ Métricas por Classe")

        plot_predictions_distribution(y_true, y_pred, class_names)
        print("✓ Distribuição Predições")

        plot_overfitting_check(results)
        print("✓ Overfitting Check")

        print("⚠️ Dados de probabilidades não encontrados. Pulando ROC e Precision-Recall Curves.")

        plot_convolutional_feature_maps()
        print("✓ Feature Maps Convolucionais (Conv1)")

        print("\n=== Gráficos gerados com sucesso! ===")
    except Exception as e:
        print(f"✗ Erro na geração de gráficos: {e}")
        print("Verifique se alexnet_results.pkl, modelo .pth e dataset val existem.")

if __name__ == "__main__":
    main()