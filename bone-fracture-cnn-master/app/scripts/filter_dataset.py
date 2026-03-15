import os
import glob
import shutil
from collections import Counter, defaultdict
from sklearn.model_selection import train_test_split  # pip install scikit-learn

base_dir = '../../dataset/hbfmid'  # Ajuste para o seu
train_img_dir = os.path.join(base_dir, 'train', 'images')
train_labels_dir = os.path.join(base_dir, 'train', 'labels')
val_img_dir = os.path.join(base_dir, 'valid', 'images')  # Tente 'valid' ou 'val'
val_labels_dir = os.path.join(base_dir, 'valid', 'labels')

class_map = {0: 'comminuted', 4: 'oblique_displaced', 8: 'transverse_displaced'}
target_classes = [0, 4, 8]

output_base = 'data_filtered'
if os.path.exists(output_base):
    shutil.rmtree(output_base)
for split in ['train', 'val']:
    for cls in class_map.values():
        os.makedirs(os.path.join(output_base, split, cls), exist_ok=True)


def extract_samples_from_split(img_dir, labels_dir, split_name, class_map, target_classes):
    label_files = sorted(glob.glob(os.path.join(labels_dir, '*.txt')))
    samples = []  # (img_path, class_name)
    processed = 0
    class_counter = Counter()
    skipped = 0

    for label_file in label_files:
        img_name = os.path.splitext(os.path.basename(label_file))[0] + '.jpg'
        img_path = os.path.join(img_dir, img_name)
        if not os.path.exists(img_path):
            continue

        with open(label_file, 'r') as f:
            lines = f.readlines()
            valid_lines = []
            for line in lines:
                if line.strip():
                    parts = line.strip().split()
                    class_id_old = int(parts[0])
                    if class_id_old in target_classes:
                        valid_lines.append(class_id_old)

        if not valid_lines:
            skipped += 1
            continue

        class_id_old = valid_lines[0]
        new_class = class_map[class_id_old]
        samples.append((img_path, new_class))
        class_counter[new_class] += 1
        processed += 1

    print(f"{split_name}: {processed} imagens válidas encontradas. Contagens: {dict(class_counter)}")
    if skipped > 0:
        print(f"  {skipped} imagens puladas (sem classes alvo).")
    return samples


def copy_and_save(samples, train_ratio=0.8, output_base='data_filtered'):
    if not samples:
        print("Nenhuma amostra para copiar.")
        return

    class_samples = defaultdict(list)
    for img_path, cls in samples:
        class_samples[cls].append(img_path)  # Só path agora, cls é chave

    train_counter = Counter()
    val_counter = Counter()
    total_copied_train = 0
    total_copied_val = 0

    for cls, img_paths in class_samples.items():
        if len(img_paths) == 0:
            continue

        train_paths, val_paths = train_test_split(img_paths, train_size=train_ratio, random_state=42)

        for i, img_path in enumerate(train_paths):
            img_name = os.path.basename(img_path)
            final_path = os.path.join(output_base, 'train', cls, f'{i:05d}_{img_name}')
            shutil.copy2(img_path, final_path)
            total_copied_train += 1
        train_counter[cls] += len(train_paths)

        for i, img_path in enumerate(val_paths):
            img_name = os.path.basename(img_path)
            final_path = os.path.join(output_base, 'val', cls, f'{i:05d}_{img_name}')
            shutil.copy2(img_path, final_path)
            total_copied_val += 1
        val_counter[cls] += len(val_paths)

    print(f"Split e cópia concluídos: {total_copied_train} imagens em train, {total_copied_val} em val.")
    print(f"Contagens train: {dict(train_counter)}")
    print(f"Contagens val: {dict(val_counter)}")


print("=== Preparação do Dataset Filtrado (v4.1) - Cópia de Imagens Originais (Qualidade 100%) ===")

try:
    train_samples = extract_samples_from_split(train_img_dir, train_labels_dir, 'train_original', class_map,
                                               target_classes)

    val_original_samples = []
    if os.path.exists(val_labels_dir) and glob.glob(os.path.join(val_labels_dir, '*.txt')):
        val_original_samples = extract_samples_from_split(val_img_dir, val_labels_dir, 'val_original', class_map,
                                                          target_classes)
        print(f"Val original encontrado: {len(val_original_samples)} amostras.")

        train_counter = Counter()
        val_counter = Counter()
        total_copied_train = 0
        total_copied_val = 0

        for i, (img_path, cls) in enumerate(train_samples):
            img_name = os.path.basename(img_path)
            final_path = os.path.join(output_base, 'train', cls, f'{i:05d}_{img_name}')
            shutil.copy2(img_path, final_path)
            train_counter[cls] += 1
            total_copied_train += 1

        for i, (img_path, cls) in enumerate(val_original_samples):
            img_name = os.path.basename(img_path)
            final_path = os.path.join(output_base, 'val', cls, f'{i:05d}_{img_name}')
            shutil.copy2(img_path, final_path)
            val_counter[cls] += 1
            total_copied_val += 1

        print(f"Cópia direta concluída: {total_copied_train} imagens em train, {total_copied_val} em val.")
        print(f"Contagens train: {dict(train_counter)}")
        print(f"Contagens val: {dict(val_counter)}")
    else:
        print("Val original não encontrado ou vazio. Fazendo split 80/20 de train.")
        copy_and_save(train_samples, train_ratio=0.8, output_base=output_base)

    print("Dataset filtrado salvo em 'data_filtered/' com imagens originais copiadas (qualidade preservada).")
    print("Dica: As imagens são full-size; o modelo redimensionará durante treinamento.")

except Exception as e:
    print(f"Erro durante processamento: {e}")
    import traceback

    traceback.print_exc()