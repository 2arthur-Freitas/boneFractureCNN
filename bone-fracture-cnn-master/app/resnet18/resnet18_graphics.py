# -*- coding: utf-8 -*-
# plot_modelo_livre_results.py
# Gera gráficos de análise para Modelo Livre Híbrido (corrigido: loaders sempre definidos)

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from collections import Counter

# Import da classe correta do modelo (baseado no código fornecido)
from app.resnet18.resnet18 import ModeloLivreHibrido  # Confirme se o path está correto

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
FIG_SIZE = (12, 8)
DPI = 300
CLASSES = ['comminuted', 'oblique_displaced', 'transverse_displaced']
DATA_DIR = '../data_filtered'  # Diretório global padrão para os dados
RESULTS_FILE = 'modelo_livre_hibrido_results.pkl'  # Nome exato do pickle gerado
MODEL_FILE = 'best_modelo_livre_hibrido.pth'  # Nome exato do .pth gerado


def load_results():
    if not os.path.exists(RESULTS_FILE):
        raise FileNotFoundError(f"{RESULTS_FILE} não encontrado. Rode o treinamento primeiro.")
    with open(RESULTS_FILE, 'rb') as f:
        return pickle.load(f)


def load_model_and_compute_metrics(data_dir=DATA_DIR):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Usando dispositivo: {device}")

    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"{MODEL_FILE} não encontrado.")

    # Instancie o modelo CORRETO (ModeloLivreHibrido do código fornecido)
    model = ModeloLivreHibrido(num_classes=3)

    # Carregue o state_dict (direto, sem 'state_dict' wrapper no seu código)
    state_dict = torch.load(MODEL_FILE, map_location=device)

    print(f"Chaves no state_dict (primeiras 10): {list(state_dict.keys())[:10]}")  # Debug: verifique as chaves
    print(
        f"Exemplo de shapes: features.0.weight: {state_dict.get('features.0.weight', 'N/A').shape if 'features.0.weight' in state_dict else 'N/A'}")  # Debug shape

    try:
        missing_keys, unexpected_keys = model.load_state_dict(state_dict,
                                                              strict=True)  # strict=True agora, pois classes compatíveis
        if missing_keys or unexpected_keys:
            print(
                f"⚠️ Mismatches: Ausentes={len(missing_keys) if missing_keys else 0}, Extras={len(unexpected_keys) if unexpected_keys else 0}")
        print("✓ State_dict carregado com sucesso.")
    except Exception as load_err:
        print(f"✗ Erro ao carregar state_dict: {load_err}")
        print("SOLUÇÃO: Verifique se o import de ModeloLivreHibrido está correto e o .pth é compatível.")
        # Fallback: tente strict=False
        try:
            model.load_state_dict(state_dict, strict=False)
            print("✓ Carregado com strict=False (algumas camadas ignoradas).")
        except:
            raise
        raise load_err  # Re-raise se fallback falhar

    model.to(device).eval()

    # Carregue results para pegar val_accs e num_epochs
    results = load_results()
    num_epochs = len(results['train_losses'])
    val_accs = results['val_accs']  # Usa do pickle (já disponível!)

    # SEMPRE carregue datasets e loaders (corrigido: fora do if-else)
    print("Carregando datasets e loaders...")
    # Transforms (exatos do seu código de treinamento)
    val_tf = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    train_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Datasets
    train_path = os.path.join(data_dir, 'train')
    val_path = os.path.join(data_dir, 'val')
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        raise FileNotFoundError(f"Diretórios train/val não encontrados em {data_dir}.")

    train_ds = datasets.ImageFolder(train_path, train_tf)
    val_ds = datasets.ImageFolder(val_path, val_tf)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(f"Datasets vazios: train={len(train_ds)}, val={len(val_ds)}.")

    # Ajuste classes se necessário (ImageFolder usa nomes de pastas; assuma que batem com CLASSES)
    if train_ds.classes != CLASSES:
        print(f"⚠️ Classes detectadas: {train_ds.classes} (esperado: {CLASSES}). Usando CLASSES fixas.")

    train_ld = DataLoader(train_ds, 32, shuffle=False, num_workers=0)  # num_workers=0 para CPU/debug
    val_ld = DataLoader(val_ds, 32, shuffle=False, num_workers=0)
    print(f"Loaders criados: train={len(train_ld)}, val={len(val_ld)}")

    # Tenta usar train_accs do pickle; fallback para aproximação
    if 'train_accs' in results and len(results['train_accs']) == num_epochs:
        train_accs = results['train_accs']
        print(f"✓ Usando train_accs reais do pickle: {train_accs[:5]}... (última: {train_accs[-1]:.4f})")
        if len(set(train_accs)) == 1:
            print("⚠️ train_accs variada? Não – todos iguais (curva reta).")
    else:
        print("⚠️ train_accs não encontrado no pickle. Calculando aproximação (linha reta).")
        # Compute train accuracies finais (uma vez, repete para epochs - aproximação)
        print("Calculando accuracy final do train...")
        correct_train = 0
        total_train = 0
        with torch.no_grad():
            for inputs, labels in train_ld:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                correct_train += (preds == labels).sum().item()
                total_train += labels.size(0)
        train_acc_final = correct_train / total_train
        train_accs = [train_acc_final] * num_epochs  # Repete (aproximação)
        print(f"Train Acc final calculada (usada para todas épocas): {train_acc_final:.4f}")

    # SEMPRE compute val metrics (y_true, y_pred) - agora val_ld sempre existe
    print("Calculando y_true/y_pred do val...")
    y_true, y_pred = [], []
    with torch.no_grad():
        for inputs, labels in val_ld:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    print(f"Val Acc do pickle (última): {val_accs[-1]:.4f}")
    print(f"Val Acc calculada: {accuracy_score(y_true, y_pred):.4f}")

    return train_accs, val_accs, y_true, y_pred, model, device


def plot_training_curves(results, train_accs, val_accs):
    epochs = range(1, len(results['train_losses']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIG_SIZE)
    ax1.plot(epochs, results['train_losses'], 'b-', label='Train Loss')
    ax1.plot(epochs, results['val_losses'], 'r-', label='Val Loss')
    ax1.set_title('Curvas de Loss')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    # Accuracy plot: Label dinâmico e estilo baseado no tipo (reta = tracejada)
    if len(set(train_accs)) > 1:
        ax2.plot(epochs, train_accs, 'b-', label='Train Acc ')
    else:
        ax2.plot(epochs, train_accs, 'b--', label='Train Acc Final (aproximação constante)')  # Tracejada para indicar reta
    ax2.plot(epochs, val_accs, 'r-', label='Val Acc')
    ax2.set_title('Curvas de Accuracy')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig('modelo_livre_hibrido_training_curves.png', dpi=DPI, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)

    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)

    plt.figure(figsize=FIG_SIZE)
    sns.heatmap(cm_norm, annot=cm, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                vmin=0, vmax=1,  # Melhora contraste: 0% = claro, 100% = escuro
                cbar_kws={'label': 'Proporção de Acerto por Classe Verdadeira'})
    plt.title('Matriz de Confusão (Contagens Absolutas | Cores por % de Acerto por Classe)')
    plt.xlabel('Predito')
    plt.ylabel('Verdadeiro')
    plt.xticks(rotation=45, ha='right')  # Rotaciona labels longos
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('modelo_livre_hibrido_confusion_matrix.png', dpi=DPI, bbox_inches='tight')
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
    ax.set_xticklabels(class_names, rotation=45, ha='right')  # Rotaciona para nomes longos
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('modelo_livre_hibrido_metrics_per_class.png', dpi=DPI, bbox_inches='tight')
    plt.close()


def plot_predictions_distribution(y_true, y_pred, class_names):
    true_counts = np.bincount(y_true, minlength=len(class_names))
    pred_counts = np.bincount(y_pred, minlength=len(class_names))
    x = np.arange(len(class_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.bar(x - width / 2, true_counts, width, label='Labels Verdadeiros')
    ax.bar(x + width / 2, pred_counts, width, label='Predições')
    ax.set_xlabel('Classes')
    ax.set_ylabel('Contagem')
    ax.set_title('Distribuição de Labels vs Predições')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('modelo_livre_hibrido_predictions_distribution.png', dpi=DPI, bbox_inches='tight')
    plt.close()


def plot_overfitting_check(results, train_accs, val_accs):
    epochs = range(1, len(results['train_losses']) + 1)
    train_val_diff_loss = np.array(results['train_losses']) - np.array(results['val_losses'])
    train_val_diff_acc = np.abs(np.array(train_accs) - np.array(val_accs))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIG_SIZE)
    ax1.plot(epochs, train_val_diff_loss, 'g-', label='Diff Loss')
    ax1.axhline(y=0, color='r', linestyle='--')
    ax1.set_title('Diferença de Loss (Train - Val)')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Diferença')
    ax1.legend()
    ax1.grid(True)
    ax2.plot(epochs, train_val_diff_acc, 'g-', label='Diff Acc')
    ax2.axhline(y=0, color='r', linestyle='--')
    ax2.set_title('Diferença de Accuracy (Abs Train - Val)')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Diferença')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig('modelo_livre_hibrido_overfitting_check.png', dpi=DPI, bbox_inches='tight')
    plt.close()


def plot_convolutional_feature_maps(model, device, data_dir=DATA_DIR):
    val_dir = os.path.join(data_dir, 'val')
    if not os.path.exists(val_dir):
        print(f"⚠️ Dataset val não encontrado em {val_dir}. Pulando feature maps.")
        return

    tf = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    dataset = datasets.ImageFolder(val_dir, tf)
    if len(dataset) == 0:
        print("⚠️ Dataset val vazio. Pulando feature maps.")
        return

    img, label = dataset[0]
    img = img.unsqueeze(0).to(device)

    conv1_output = None

    def hook_fn(module, input, output):
        nonlocal conv1_output
        conv1_output = output

    # Para ResNet: features[0] é conv1 (7x7, 64 canais)
    try:
        hook = model.features[0].register_forward_hook(hook_fn)  # Exato para o seu modelo
        print("✓ Hook registrado em features[0] (conv1 do ResNet).")
    except Exception as hook_err:
        print(f"⚠️ Erro no hook: {hook_err}. Pulando feature maps.")
        return

    with torch.no_grad():
        _ = model(img)

    hook.remove()

    if conv1_output is None:
        print("⚠️ Falha ao capturar feature maps. Pulando.")
        return

    num_channels_to_plot = min(16, conv1_output.shape[1])  # ResNet conv1 tem 64 canais
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.ravel()

    for i in range(16):
        if i < num_channels_to_plot:
            fmap = conv1_output[0, i].cpu().detach().numpy()
            im = axes[i].imshow(fmap, cmap='viridis', aspect='auto')
            axes[i].set_title(f'Canal {i + 1}')
            axes[i].axis('off')
            plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
        else:
            axes[i].axis('off')

    plt.suptitle(f'Feature Maps da Conv1 (ResNet) (classe: {CLASSES[label]})', fontsize=16)
    plt.tight_layout()
    plt.savefig('modelo_livre_hibrido_convolutional_feature_maps.png', dpi=DPI, bbox_inches='tight')
    plt.close()
    print("✓ Gráfico de Feature Maps salvo: modelo_livre_hibrido_convolutional_feature_maps.png")


def main():
    print("=== Gerando Gráficos de Análise para Modelo Livre Híbrido ===")
    try:
        results = load_results()
        print(f"Chaves no pickle: {results.keys()}")  # Para debug - remova se quiser

        train_accs, val_accs, y_true, y_pred, model, device = load_model_and_compute_metrics(DATA_DIR)
        class_names = CLASSES

        # Debug: Verifica se train_accs é reta
        if len(set(train_accs)) == 1:
            print(f"⚠️ Train Acc é constante ({train_accs[0]:.4f}) – linha reta no gráfico (aproximação). Para curvas reais, adicione train_accs no trainer.")

        report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)

        plot_training_curves(results, train_accs, val_accs)
        print("✓ Curvas de Loss/Accuracy (Train Acc: aproximação se reta)")

        plot_confusion_matrix(y_true, y_pred, class_names)
        print("✓ Matriz de Confusão")

        plot_metrics_per_class(report_dict, class_names)
        print("✓ Métricas por Classe")

        plot_predictions_distribution(y_true, y_pred, class_names)
        print("✓ Distribuição Predições")

        plot_overfitting_check(results, train_accs, val_accs)
        print("✓ Overfitting Check")

        print("⚠️ Dados de probabilidades não encontrados. Pulando ROC e Precision-Recall Curves.")

        plot_convolutional_feature_maps(model, device, DATA_DIR)
        print("✓ Feature Maps Convolucionais (Conv1)")

        print("\n=== Gráficos gerados com sucesso! ===")
        print("Arquivos: *.png no diretório atual.")
    except Exception as e:
        print(f"✗ Erro na geração de gráficos: {e}")
        print(f"Verifique se {RESULTS_FILE}, {MODEL_FILE} e {DATA_DIR}/val existem.")
        print("Dica: Certifique-se de que o import de ModeloLivreHibrido está correto no resnet18.py.")


if __name__ == "__main__":
    main()
