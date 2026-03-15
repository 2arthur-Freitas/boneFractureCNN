# -*- coding: utf-8 -*-
import pickle

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import os
import seaborn as sns

class LeNet:
    def __init__(self, data_dir='data_filtered', batch_size=16, epochs=20, lr=0.001, input_size=224, num_classes=3,
                 class_names=None):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.input_size = input_size
        self.num_classes = num_classes
        self.class_names = class_names or ['comminuted', 'oblique_displaced', 'transverse_displaced']
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        self.all_preds = None
        self.all_labels = None
        self.all_probs = None
        self._setup_datasets()
        self._create_model()
        print(f"Usando device: {self.device}")

    def _setup_datasets(self):
        train_transform = transforms.Compose([
            transforms.Resize((self.input_size, self.input_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        val_transform = transforms.Compose([
            transforms.Resize((self.input_size, self.input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.train_dataset = datasets.ImageFolder(os.path.join(self.data_dir, 'train'), transform=train_transform)
        self.val_dataset = datasets.ImageFolder(os.path.join(self.data_dir, 'val'), transform=val_transform)

        self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)
        self.val_loader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False)

        print(f"Train: {len(self.train_dataset)} imagens | Val: {len(self.val_dataset)} imagens")
        print(f"Distribuição train: {torch.bincount(torch.tensor(self.train_dataset.targets))} ({self.class_names})")

    def _create_model(self):
        class LeNetModel(nn.Module):
            def __init__(self, num_classes=3, num_channels=3):
                super(LeNetModel, self).__init__()
                self.conv1 = nn.Conv2d(num_channels, 6, kernel_size=5, padding=2)
                self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
                self.relu1 = nn.ReLU()
                self.conv2 = nn.Conv2d(6, 16, kernel_size=5, padding=2)
                self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
                self.relu2 = nn.ReLU()
                self.fc1 = nn.Linear(16 * 56 * 56, 120)
                self.relu3 = nn.ReLU()
                self.fc2 = nn.Linear(120, 84)
                self.relu4 = nn.ReLU()
                self.fc3 = nn.Linear(84, num_classes)

            def forward(self, x):
                x = self.relu1(self.conv1(x))
                x = self.pool1(x)
                x = self.relu2(self.conv2(x))
                x = self.pool2(x)
                x = x.view(-1, 16 * 56 * 56)
                x = self.relu3(self.fc1(x))
                x = self.relu4(self.fc2(x))
                x = self.fc3(x)
                return x

        self.model = LeNetModel(self.num_classes, num_channels=3).to(self.device)
        print(
            f"Modelo LeNet criado: {sum(p.numel() for p in self.model.parameters())} parâmetros (inicialização aleatória)")

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

    def train_epoch(self, loader):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for inputs, labels in loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        return running_loss / len(loader), correct / total

    def val_epoch(self, loader):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        all_probs = []
        with torch.no_grad():
            for inputs, labels in loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                all_probs.extend(probs)
        self.all_preds = np.array(all_preds)
        self.all_labels = np.array(all_labels)
        self.all_probs = np.array(all_probs)
        return running_loss / len(loader), correct / total

    def train(self):
        for epoch in range(self.epochs):
            train_loss, train_acc = self.train_epoch(self.train_loader)
            val_loss, val_acc = self.val_epoch(self.val_loader)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)

            print(
                f'Epoch {epoch + 1}/{self.epochs}: Train Loss={train_loss:.4f}, Acc={train_acc:.4f} | Val Loss={val_loss:.4f}, Acc={val_acc:.4f}')

        print(f"Acc final val: {self.val_accs[-1]:.4f}")

    def visualize_layers(self):
        self.model.eval()
        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs = inputs[:1].to(self.device)
                label = labels[0].item()
                print(f"Visualizando imagem de classe {self.class_names[label]}")

                conv1_out = None
                conv2_out = None

                def conv1_hook(module, input, output):
                    nonlocal conv1_out
                    raw_out = output[0]
                    conv1_out = torch.relu(raw_out)
                    if conv1_out.dim() == 3:
                        conv1_out = conv1_out.unsqueeze(0)
                    print(f"Shape de conv1_out após hook: {conv1_out.shape}")

                def conv2_hook(module, input, output):
                    nonlocal conv2_out
                    raw_out = output[0]
                    conv2_out = torch.relu(raw_out)
                    if conv2_out.dim() == 3:
                        conv2_out = conv2_out.unsqueeze(0)
                    print(f"Shape de conv2_out após hook: {conv2_out.shape}")

                hook1 = self.model.conv1.register_forward_hook(conv1_hook)
                hook2 = self.model.conv2.register_forward_hook(conv2_hook)

                _ = self.model(inputs)

                hook1.remove()
                hook2.remove()

                if conv1_out is None or conv2_out is None:
                    print("Erro: Hooks não capturaram outputs.")
                    return

                fig = plt.figure(figsize=(15, 15))
                fig.suptitle(f'Camadas Convolucionais LeNet: Input e Feature Maps (Classe: {self.class_names[label]})',
                             fontsize=16)

                inp = inputs[0].cpu().permute(1, 2, 0).numpy()
                inp = (inp * np.array([0.229, 0.224, 0.225])) + np.array([0.485, 0.456, 0.406])
                inp = np.clip(inp, 0, 1)
                plt.subplot(5, 3, 1)
                plt.imshow(inp)
                plt.title('Input Original (224x224)')
                plt.axis('off')

                print(f"Dim de conv1_out: {conv1_out.dim()} (shape: {conv1_out.shape})")
                for i in range(min(6, conv1_out.shape[1 if conv1_out.dim() == 4 else 0])):
                    pos = i + 2
                    if conv1_out.dim() == 4:
                        map1 = conv1_out[0, i, :, :].cpu().numpy()
                    else:
                        map1 = conv1_out[i, :, :].cpu().numpy()
                    if len(map1.shape) != 2 or map1.shape[0] != 224 or map1.shape[1] != 224:
                        print(f"Aviso: Shape inválido para Conv1 Map {i + 1}: {map1.shape}. Pulando.")
                        continue
                    plt.subplot(5, 3, pos)
                    plt.imshow(map1, cmap='gray')
                    plt.title(f'Conv1 Map {i + 1} (224x224)')
                    plt.axis('off')

                print(f"Dim de conv2_out: {conv2_out.dim()} (shape: {conv2_out.shape})")
                for i in range(min(8, conv2_out.shape[1 if conv2_out.dim() == 4 else 0])):
                    pos = i + 8
                    if pos > 15:
                        break
                    if conv2_out.dim() == 4:
                        map2 = conv2_out[0, i, :, :].cpu().numpy()
                    else:
                        map2 = conv2_out[i, :, :].cpu().numpy()
                    if len(map2.shape) != 2 or map2.shape[0] != 112 or map2.shape[1] != 112:
                        print(f"Aviso: Shape inválido para Conv2 Map {i + 1}: {map2.shape}. Pulando.")
                        continue
                    plt.subplot(5, 3, pos)
                    plt.imshow(map2, cmap='gray')
                    plt.title(f'Conv2 Map {i + 1} (112x112)')
                    plt.axis('off')

                plt.tight_layout()
                plt.savefig('images/lenet_layers_visualization.png', dpi=150, bbox_inches='tight')
                plt.show()
                print("Visualização de camadas salva em 'images/lenet_layers_visualization.png'.")
                return

    def get_training_data(self):
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accs': self.train_accs,
            'val_accs': self.val_accs,
            'all_preds': self.all_preds,
            'all_labels': self.all_labels,
            'all_probs': self.all_probs,
            'class_names': self.class_names,
            'val_acc_final': self.val_accs[-1] if self.val_accs else 0
        }

    def save_results(self, filename='lenet_results.pkl'):
        results = self.get_training_data()

        results['model_params_total'] = sum(p.numel() for p in self.model.parameters())
        results['model_params_trainable'] = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        results['epochs_trained'] = len(self.train_losses)
        results['final_train_loss'] = self.train_losses[-1] if self.train_losses else 0
        results['final_val_loss'] = self.val_losses[-1] if self.val_losses else 0
        results['final_train_acc'] = self.train_accs[-1] if self.train_accs else 0
        results['final_val_acc'] = self.val_accs[-1] if self.val_accs else 0
        results['device_used'] = str(self.device)
        results['input_size'] = self.input_size
        results['num_classes'] = self.num_classes
        results['class_names'] = self.class_names
        results['train_dataset_size'] = len(self.train_dataset)
        results['val_dataset_size'] = len(self.val_dataset)
        results['batch_size'] = self.batch_size
        results['learning_rate'] = self.lr

        with open(filename, 'wb') as f:
            pickle.dump(results, f)

        print(f"✓ Todos os resultados salvos em '{filename}' com {len(results)} chaves principais.")
        print(f"  - Exemplo de chaves: {list(results.keys())[:5]}...")
        print(f"  - Tamanho do arquivo: {os.path.getsize(filename) / 1024:.1f} KB")
        print(
            f"  - Métricas finais: Train Acc={results['final_train_acc']:.4f}, Val Acc={results['final_val_acc']:.4f}")

        return results