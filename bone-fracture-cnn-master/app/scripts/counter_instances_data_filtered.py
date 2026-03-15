import os
import glob
from collections import Counter
import pandas as pd

base_dir = '../data_filtered'

class_names = [
    'comminuted', 'oblique_displaced', 'transverse_displaced'
]
num_classes = len(class_names)
class_map = {0: 'comminuted', 1: 'oblique_displaced', 2: 'transverse_displaced'}


def analyze_split(split_dir):
    if not os.path.exists(split_dir):
        print(f"Erro: Diretório {split_dir} não encontrado. Verifique o caminho.")
        return None, None, None

    class_dirs = [d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))]
    print(f"\n=== Pastas de classes encontradas em {split_dir}: {class_dirs} ===")

    class_counter = Counter()
    total_images = 0
    image_extensions = ['*.png', '*.jpg', '*.jpeg']

    for class_name in class_names:
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.exists(class_dir):
            class_counter[class_name] = 0
            continue

        count = 0
        for ext in image_extensions:
            count += len(glob.glob(os.path.join(class_dir, ext)))
        class_counter[class_name] = count
        total_images += count

    for class_name in class_names:
        if class_name not in class_counter:
            class_counter[class_name] = 0

    print(f"\n=== Contagem de Imagens por Classe em {os.path.basename(split_dir)} ===")
    print(f"Total de imagens: {total_images}")
    print(f"Número de pastas de classes: {len([d for d in class_dirs if d in class_names])}")
    print("\nClasse (ID) | Contagem | Porcentagem (%)")
    print("-" * 35)
    for i, class_name in enumerate(class_names):
        count = class_counter[class_name]
        percentage = (count / total_images * 100) if total_images > 0 else 0
        print(f"{class_name} ({i:2d}) | {count:7d} | {percentage:8.2f}%")

    print(f"\n=== Análise de Desbalanceamento em {os.path.basename(split_dir)} ===")
    counts_list = [class_counter[class_name] for class_name in class_names]
    max_count = max(counts_list)
    min_count = min(c for c in counts_list if c > 0) if any(c > 0 for c in counts_list) else 0
    if max_count > 0 and min_count > 0:
        imbalance_ratio = max_count / min_count
        print(f"Classe mais comum: {max_count} imagens")
        print(f"Classe menos comum: {min_count} imagens")
        print(f"Índice de desbalanceamento (max/min): {imbalance_ratio:.2f}")
        if imbalance_ratio > 5:
            print("Aviso: Dataset altamente desbalanceado! Use class weights ou oversampling para melhorar o modelo.")
        else:
            print("Dataset razoavelmente balanceado.")
    else:
        print("Nenhuma imagem encontrada. Verifique as pastas.")

    return class_counter, total_images, counts_list


train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')

print("=== Análise do Dataset Filtrado (data_filtered) ===")
train_counter, train_total, train_counts = analyze_split(train_dir)
val_counter, val_total, val_counts = analyze_split(val_dir)

if train_total > 0 and val_total > 0:
    print(f"\n=== Resumo Geral ===")
    print(f"Total train: {train_total} imagens | Total val: {val_total} imagens")
    print(f"Proporção train/val: {train_total / val_total:.2f}:1")
    overall_imbalance = max(train_counts + val_counts) / min(c for c in train_counts + val_counts if c > 0)
    print(f"Desbalanceamento geral (max/min): {overall_imbalance:.2f}")

try:
    train_data = {
        'Class_ID': list(range(num_classes)),
        'Class_Name': class_names,
        'Count': [train_counter[class_name] for class_name in class_names],
        'Percentage': [(train_counter[class_name] / train_total * 100) if train_total > 0 else 0 for class_name in
                       class_names]
    }
    train_df = pd.DataFrame(train_data)
    train_df.to_csv('train_filtered_counts.csv', index=False)

    val_data = {
        'Class_ID': list(range(num_classes)),
        'Class_Name': class_names,
        'Count': [val_counter[class_name] for class_name in class_names],
        'Percentage': [(val_counter[class_name] / val_total * 100) if val_total > 0 else 0 for class_name in
                       class_names]
    }
    val_df = pd.DataFrame(val_data)
    val_df.to_csv('val_filtered_counts.csv', index=False)

    print("\nContagens salvas em 'train_filtered_counts.csv' e 'val_filtered_counts.csv' (pandas instalado).")
except ImportError:
    print("\nPandas não instalado. Instale com 'pip install pandas' para salvar CSVs.")
