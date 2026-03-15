import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torchvision.models import alexnet
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from collections import Counter
import os
import pickle


class AlexNet(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super(AlexNet, self).__init__()
        if pretrained:
            base_model = alexnet(pretrained=True)
            self.features = base_model.features
            self.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(256 * 6 * 6, 4096),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(4096, 4096),
                nn.ReLU(inplace=True),
                nn.Linear(4096, num_classes),
            )
            with torch.no_grad():
                self.classifier[1].weight.copy_(base_model.classifier[1].weight[:4096, :9216])
                self.classifier[1].bias.copy_(base_model.classifier[1].bias[:4096])
                self.classifier[4].weight.copy_(base_model.classifier[4].weight[:4096, :4096])
                self.classifier[4].bias.copy_(base_model.classifier[4].bias[:4096])
            print("AlexNet carregado com pesos pré-treinados do ImageNet (fine-tuning ativado)!")
        else:
            self.features = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2),
                nn.Conv2d(64, 192, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2),
                nn.Conv2d(192, 384, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(384, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2),
            )
            self.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(256 * 6 * 6, 4096),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(4096, 4096),
                nn.ReLU(inplace=True),
                nn.Linear(4096, num_classes),
            )
            print("AlexNet configurado do zero (sem pré-treino)!")

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class AlexNetTrainer:
    def __init__(self, data_dir='../data_filtered', num_classes=3, class_names=None,
                 batch_size=32, epochs=50, learning_rate=0.001, device=None,
                 model_path='alexnet_fractures.pth', results_path='alexnet_results.pkl',
                 pretrained=True):
        self.data_dir = data_dir
        self.num_classes = num_classes
        self.class_names = class_names or ['comminuted', 'oblique_displaced', 'transverse_displaced']
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.results_path = results_path
        self.pretrained = pretrained

        self.model = None
        self.train_loader = None
        self.val_loader = None
        self.class_weights = None
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []

        self.best_val_acc = 0
        self.patience = 10
        self.counter = 0

        self._setup_model()
        self._load_data()
        self._compute_class_weights()
        print(f"AlexNetTrainer inicializado (Modo Fine-Tuning). Device: {self.device}")
        print(f"Train samples: {len(self.train_loader.dataset)} | Val samples: {len(self.val_loader.dataset)}")
        print(f"Classes: {self.train_loader.dataset.classes}")

    def _setup_model(self):
        self.model = AlexNet(num_classes=self.num_classes, pretrained=self.pretrained).to(self.device)

        if self.pretrained:
            for param in self.model.features.parameters():
                param.requires_grad = False
            self.learning_rate = 0.001
            print(
                "Camadas convolucionais congeladas (fine-tuning no classifier). Para descongelar tudo, remova esta linha.")

        self.criterion = None
        self.optimizer = None
        self.scheduler = None

    def _load_data(self):
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        train_dataset = ImageFolder(os.path.join(self.data_dir, 'train'), transform=train_transform)
        val_dataset = ImageFolder(os.path.join(self.data_dir, 'val'), transform=val_transform)

        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        self.val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

    def _compute_class_weights(self):
        class_counts = Counter(self.train_loader.dataset.targets)
        total_samples = len(self.train_loader.dataset)
        self.class_weights = torch.tensor([total_samples / (self.num_classes * class_counts[i])
                                           for i in range(self.num_classes)], dtype=torch.float32)
        self.class_weights = self.class_weights.to(self.device)
        self.criterion = nn.CrossEntropyLoss(weight=self.class_weights)

        trainable_params = filter(lambda p: p.requires_grad, self.model.parameters())
        self.optimizer = optim.Adam(trainable_params, lr=self.learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', patience=5, factor=0.5)

        print(f"Class weights: {self.class_weights}")
        print(f"Número de parâmetros treináveis: {sum(p.numel() for p in self.model.parameters() if p.requires_grad)}")

    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in self.train_loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100 * correct / total
        return epoch_loss, epoch_acc

    def validate(self):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100 * correct / total
        return epoch_loss, epoch_acc, all_preds, all_labels

    def train(self):
        print("Iniciando treinamento...")
        print("(Modo Fine-Tuning com pesos do ImageNet)")

        for epoch in range(self.epochs):
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc, _, _ = self.validate()

            self.scheduler.step(val_loss)

            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)

            print(
                f'Epoch [{epoch + 1}/{self.epochs}] - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.counter = 0
                torch.save(self.model.state_dict(), 'best_alexnet_model.pth')
                print(f"Novo melhor modelo salvo! Val Acc: {val_acc:.2f}%")
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    print(f"Early stopping na época {epoch + 1}! Melhor Val Acc: {self.best_val_acc:.2f}%")
                    break

        if os.path.exists('best_alexnet_model.pth'):
            checkpoint = torch.load('best_alexnet_model.pth', map_location=self.device)
            self.model.load_state_dict(checkpoint)
            print("Melhor modelo carregado para avaliação final.")

        print("\nAvaliação Final no Val Set (com melhor modelo):")
        _, _, val_preds, val_labels = self.validate()
        val_acc = accuracy_score(val_labels, val_preds)
        f1 = f1_score(val_labels, val_preds, average='macro')
        print(f"Acurácia Geral: {val_acc * 100:.2f}%")
        print(f"F1-Score (Macro): {f1:.4f}")
        print("\nRelatório de Classificação:")
        print(classification_report(val_labels, val_preds, target_names=self.class_names, digits=4))

        cm = confusion_matrix(val_labels, val_preds)

        torch.save(self.model.state_dict(), self.model_path)
        print(f"\nModelo salvo em: {self.model_path}")

        results = {
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'val_preds': val_preds,
            'val_labels': val_labels,
            'confusion_matrix': cm.tolist(),
            'class_names': self.class_names,
            'final_val_acc': val_acc,
            'final_f1_score': f1
        }
        with open(self.results_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"Resultados salvos em: {self.results_path} (para gráficos)")

        return results


if __name__ == "__main__":
    trainer = AlexNetTrainer(
        data_dir='../data_filtered',
        num_classes=3,
        epochs=50,
        batch_size=32,
        learning_rate=0.001,
        pretrained=True
    )
    results = trainer.train()