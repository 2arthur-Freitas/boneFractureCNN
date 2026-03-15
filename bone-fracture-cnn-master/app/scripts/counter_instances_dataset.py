
import os
import glob
from collections import Counter
import pandas as pd  # Opcional; instale com pip install pandas

base_dir = '../../dataset/hbfmid'

class_names = [
    'Comminuted', 'Greenstick', 'Healthy', 'Linear', 'Oblique Displaced',
    'Oblique', 'Segmental', 'Spiral', 'Transverse Displaced', 'Transverse'
]
num_classes = len(class_names)  # 10
class_map = {i: name for i, name in enumerate(class_names)}


def analyze_split(split_name):
    images_dir = os.path.join(base_dir, split_name, 'images')
    labels_dir = os.path.join(base_dir, split_name, 'labels')

    print(f"Debug: Procurando em images_dir: {images_dir}")
    print(f"Debug: Procurando em labels_dir: {labels_dir}")

    if not os.path.exists(images_dir):
        print(f"Aviso: Diretório de imagens {images_dir} não encontrado. Definindo contagens como 0 para {split_name}.")
        return Counter(), 0, [0] * num_classes, 0

    image_extensions = ['*.jpg', '*.png', '*.jpeg']
    total_images = 0
    for ext in image_extensions:
        total_images += len(glob.glob(os.path.join(images_dir, ext)))

    if not os.path.exists(labels_dir):
        print(f"Aviso: Diretório de labels {labels_dir} não encontrado. Pulando contagem de classes (todas=0).")
        return Counter(), total_images, [0] * num_classes, 0

    class_counter = Counter()
    total_instances = 0
    label_files = glob.glob(os.path.join(labels_dir, '*.txt'))

    for label_file in label_files:
        try:
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:  # class_id x y w h (normalizados 0-1)
                        class_id = int(parts[0])
                        if 0 <= class_id < num_classes:  # Filtra classes 0-9
                            class_counter[class_id] += 1
                            total_instances += 1
        except Exception as e:
            print(f"Aviso: Erro ao ler {label_file}: {e}")

    named_counter = Counter()
    instance_counts = [0] * num_classes
    for i in range(num_classes):
        count = class_counter.get(i, 0)
        named_counter[class_names[i]] = count
        instance_counts[i] = count

    num_labels = len(label_files)
    if num_labels != total_images:
        print(f"Aviso em {split_name}: {num_labels} labels vs. {total_images} imagens. Verifique correspondência.")

    print(f"\n=== Análise de {split_name.upper()} (YOLOv8) ===")
    print(f"Diretório imagens: {images_dir}")
    print(f"Diretório labels: {labels_dir}")
    print(f"Total de imagens: {total_images}")
    print(f"Total de arquivos de labels: {num_labels}")
    print(f"Total de instâncias de detecção: {total_instances}")
    print(f"Número de classes usadas: {num_classes}")
    print("\nClasse (ID) | Instâncias | Porcentagem (%)")
    print("-" * 40)
    for i, class_name in enumerate(class_names):
        count = instance_counts[i]
        percentage = (count / total_instances * 100) if total_instances > 0 else 0
        print(f"{class_name} ({i:2d}) | {count:9d} | {percentage:8.2f}%")

    print(f"\n=== Análise de Desbalanceamento em {split_name.upper()} ===")
    max_count = max(instance_counts)
    min_count = min(c for c in instance_counts if c > 0) if any(c > 0 for c in instance_counts) else 0
    if max_count > 0 and min_count > 0:
        max_idx = instance_counts.index(max_count)
        min_idx = [i for i, c in enumerate(instance_counts) if c == min_count][0]  # Primeiro min
        imbalance_ratio = max_count / min_count
        print(f"Classe mais comum: {max_count} instâncias ({class_names[max_idx]})")
        print(f"Classe menos comum: {min_count} instâncias ({class_names[min_idx]})")
        print(f"Índice de desbalanceamento (max/min): {imbalance_ratio:.2f}")
        if imbalance_ratio > 5:
            print("Aviso: Dataset altamente desbalanceado! Use class weights no YOLOv8 (cls_pw em yaml) ou augmentação.")
        else:
            print("Dataset razoavelmente balanceado para detecção.")
    else:
        print("Nenhuma instância de detecção encontrada. Verifique os labels .txt (podem estar vazios).")

    return named_counter, total_images, instance_counts, total_instances


train_name = 'train'
val_name = 'valid'
test_name = 'test'

print("=== Análise do Dataset YOLOv8 (de Roboflow - bon-fracture-detection v2) ===")
train_counter, train_images, train_instances, train_total_inst = analyze_split(train_name)
val_counter, val_images, val_instances, val_total_inst = analyze_split(val_name)

print(f"\n=== Resumo Geral (YOLOv8) ===")
train_images = train_images or 0  # Garante int, não None
val_images = val_images or 0
train_total_inst = train_total_inst or 0
val_total_inst = val_total_inst or 0

print(f"Total imagens train: {train_images} | Total imagens valid: {val_images}")
if val_images > 0:
    print(f"Proporção train/valid (imagens): {train_images / val_images:.2f}:1")
print(f"Total instâncias train: {train_total_inst} | Total instâncias valid: {val_total_inst}")

all_instances = train_instances + val_instances
non_zero = [c for c in all_instances if c > 0]
if non_zero:
    overall_imbalance = max(all_instances) / min(non_zero)
    print(f"Desbalanceamento geral (instâncias max/min): {overall_imbalance:.2f}")
else:
    print("Nenhuma instância encontrada no dataset.")

try:
    train_data = {
        'Class_ID': list(range(num_classes)),
        'Class_Name': class_names,
        'Instances_Train': train_instances,
        'Percentage_Train': [(train_instances[i] / train_total_inst * 100) if train_total_inst > 0 else 0 for i in range(num_classes)],
        'Total_Images_Train': [train_images] * num_classes
    }
    train_df = pd.DataFrame(train_data)
    train_df.to_csv('train_yolo_counts.csv', index=False)

    val_data = {
        'Class_ID': list(range(num_classes)),
        'Class_Name': class_names,
        'Instances_Valid': val_instances,
        'Percentage_Valid': [(val_instances[i] / val_total_inst * 100) if val_total_inst > 0 else 0 for i in range(num_classes)],
        'Total_Images_Valid': [val_images] * num_classes
    }
    val_df = pd.DataFrame(val_data)
    val_df.to_csv('valid_yolo_counts.csv', index=False)

    print("\nContagens salvas em 'train_yolo_counts.csv' e 'valid_yolo_counts.csv' (pandas instalado).")
except ImportError:
    print("\nPandas não instalado. Instale com 'pip install pandas' para salvar CSVs.")
