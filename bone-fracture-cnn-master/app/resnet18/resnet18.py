import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import pickle
import os
from collections import Counter

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Usando dispositivo: {device}")

EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.0005
NUM_CLASSES = 3
CLASSES = ['comminuted', 'oblique_displaced', 'transverse_displaced']
DATA_DIR = '../data_filtered'

train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class FractureDataset(datasets.ImageFolder):
    def __init__(self, root, transform=None):
        super().__init__(root, transform=transform)
        if self.classes != CLASSES:
            print(f"⚠️ Classes detectadas no dataset: {self.classes} (esperado: {CLASSES}). Ajuste nomes de pastas.")
        self.classes = CLASSES

class ModeloLivreHibrido(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super(ModeloLivreHibrido, self).__init__()
        resnet = models.resnet18(pretrained=True)

        self.features = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
            resnet.avgpool
        )

        for module in [resnet.conv1, resnet.bn1, resnet.layer1, resnet.layer2]:
            for param in module.parameters():
                param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Dropout(0.6),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class ModeloLivreTrainerHibrido:
    def __init__(self, model, epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE):
        self.model = model.to(device)
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.device = device

        train_dataset = FractureDataset(os.path.join(DATA_DIR, 'train'), transform=train_transform)
        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        val_dataset = FractureDataset(os.path.join(DATA_DIR, 'val'), transform=val_transform)
        self.val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        print(f"Tamanho Train: {len(train_dataset)}, Val: {len(val_dataset)}")
        train_labels = np.array([label for _, label in train_dataset.samples])
        print(f"Distribuição de Classes (Train): {dict(Counter(train_labels))}")

        class_weights = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
        print(f"Class Weights: {class_weights}")
        self.class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

        self.criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        self.optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()),
                                    lr=learning_rate, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=7)

        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.train_losses = []
        self.val_losses = []
        self.val_accs = []
        self.train_accs = []

    def train(self):
        print("Iniciando treinamento do modelo livre híbrido (ResNet18 pretrained + classifier custom)...")
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(
            f"Parâmetros totais: {total_params:,} | Treináveis: {trainable_params:,} (~{trainable_params / total_params * 100:.1f}%)")

        patience_counter = 0

        for epoch in range(self.epochs):
            self.model.train()
            running_loss = 0.0
            for inputs, labels in self.train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item()

            avg_train_loss = running_loss / len(self.train_loader)
            self.train_losses.append(avg_train_loss)

            self.model.eval()
            train_correct = 0
            train_total = 0
            train_all_preds, train_all_labels = [], []
            with torch.no_grad():
                for inputs, labels in self.train_loader:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    outputs = self.model(inputs)
                    _, preds = torch.max(outputs, 1)
                    train_correct += (preds == labels).sum().item()
                    train_total += labels.size(0)
                    train_all_preds.extend(preds.cpu().numpy())
                    train_all_labels.extend(labels.cpu().numpy())
            train_acc = train_correct / train_total
            self.train_accs.append(train_acc)

            val_loss = 0.0
            all_preds, all_labels = [], []
            with torch.no_grad():
                for inputs, labels in self.val_loader:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)
                    val_loss += loss.item()

                    _, preds = torch.max(outputs, 1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

            avg_val_loss = val_loss / len(self.val_loader)
            val_acc = accuracy_score(all_labels, all_preds)
            f1 = f1_score(all_labels, all_preds, average='macro')

            self.val_losses.append(avg_val_loss)
            self.val_accs.append(val_acc)

            self.scheduler.step(avg_val_loss)

            print(
                f"Época {epoch + 1}/{self.epochs} - Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}, F1: {f1:.4f}, LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                torch.save(self.model.state_dict(), 'best_modelo_livre_hibrido.pth')
                print(f"Novo melhor modelo salvo! Acc: {val_acc:.4f}")
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= 15:
                print(f"Early stopping ativado após {epoch + 1} épocas!")
                break

            self.model.train()

        final_results = {
            'best_val_acc': self.best_val_acc,
            'best_epoch': self.best_epoch,
            'final_f1_score': f1,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accs': self.val_accs,
            'train_accs': self.train_accs
        }

        with open('modelo_livre_hibrido_results.pkl', 'wb') as f:
            pickle.dump(final_results, f)

        print(
            f"\nTreinamento concluído! Melhor Val Acc: {self.best_val_acc:.4f} (época {self.best_epoch + 1}), "
            f"Train Acc Final: {train_acc:.4f}, F1: {f1:.4f}")
        return final_results

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    model = ModeloLivreHibrido(num_classes=NUM_CLASSES)
    trainer = ModeloLivreTrainerHibrido(model, epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE)
    results = trainer.train()

    model.load_state_dict(torch.load('best_modelo_livre_hibrido.pth'))
    print("Modelo livre híbrido pronto para inferência!")
