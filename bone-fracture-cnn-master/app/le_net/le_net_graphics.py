import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay, roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize
import os
import seaborn as sns


os.makedirs('images', exist_ok=True)
os.makedirs('results', exist_ok=True)

class LeNetGraphics:
    def __init__(self, training_data):
        self.train_losses = training_data['train_losses']
        self.val_losses = training_data['val_losses']
        self.train_accs = training_data['train_accs']
        self.val_accs = training_data['val_accs']
        self.all_preds = training_data['all_preds']
        self.all_labels = training_data['all_labels']
        self.all_probs = training_data['all_probs']
        self.class_names = training_data['class_names']
        self.val_acc_final = training_data['val_acc_final']
        self.train_acc_final = training_data['train_accs'][-1] if training_data['train_accs'] else 0
        self.num_classes = len(self.class_names)
        cm = confusion_matrix(self.all_labels, self.all_preds)
        self.class_accuracies = [cm[i, i] / np.sum(cm[:, i]) if np.sum(cm[:, i]) > 0 else 0 for i in range(self.num_classes)]
        class_totals = np.bincount(self.all_labels, minlength=self.num_classes)
        self.class_accuracies = [cm[i, i] / class_totals[i] if class_totals[i] > 0 else 0 for i in range(self.num_classes)]

    def plot_simple_accuracy(self):
        # Dados para o gráfico simples
        categories = ['Val Geral'] + [f'{cls} (Val)' for cls in self.class_names]
        accuracies = [self.val_acc_final] + self.class_accuracies
        colors = ['green'] + ['blue', 'orange', 'red']

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(categories, accuracies, color=colors, alpha=0.7, edgecolor='black')
        ax.set_title('Acurácia Simples: Geral e por Classe (Val Set)', fontsize=16, fontweight='bold')
        ax.set_ylabel('Acurácia', fontsize=12)
        ax.set_ylim(0, 1)
        ax.tick_params(axis='x', rotation=45)

        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{acc*100:.1f}%', ha='center', va='bottom', fontweight='bold')

        ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Aleatório (50%)')
        ax.legend()

        plt.tight_layout()
        plt.savefig('results/simple_accuracy.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("Gráfico simples de acurácia salvo em 'results/simple_accuracy.png'.")
        print(f"Acurácia Geral Val: {self.val_acc_final*100:.2f}% | Por Classe: {[f'{acc*100:.1f}%' for acc in self.class_accuracies]}")

    def plot_curves(self):
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.val_losses, label='Val Loss')
        plt.legend()
        plt.title('Loss Curves')
        plt.subplot(1, 2, 2)
        plt.plot(self.train_accs, label='Train Acc')
        plt.plot(self.val_accs, label='Val Acc')
        plt.legend()
        plt.title('Accuracy Curves')
        plt.savefig('images/lenet_base_curves.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("Curvas de treinamento salvas em 'images/lenet_base_curves.png'.")

    def plot_confusion_matrix(self):
        cm = confusion_matrix(self.all_labels, self.all_preds)

        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_norm = np.nan_to_num(cm_norm)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm_norm, annot=cm, fmt='d', cmap='Blues',
                    xticklabels=self.class_names, yticklabels=self.class_names,
                    vmin=0, vmax=1,
                    cbar_kws={'label': 'Proporção de Acerto por Classe Verdadeira'})
        plt.title('Matriz de Confusão (Val Set) - Contagens Absolutas | Cores por % de Acerto por Classe')
        plt.xlabel('Predito')
        plt.ylabel('Verdadeiro')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("Matriz de confusão salva em 'results/confusion_matrix.png'.")

    def plot_classification_report(self):
        report = classification_report(self.all_labels, self.all_preds, target_names=self.class_names, output_dict=True)
        f1_scores = [report[name]['f1-score'] for name in self.class_names]
        precision_scores = [report[name]['precision'] for name in self.class_names]
        recall_scores = [report[name]['recall'] for name in self.class_names]

        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        metrics = {'Precision': precision_scores, 'Recall': recall_scores, 'F1-Score': f1_scores}
        colors = ['red', 'orange', 'green']
        for idx, (metric, scores) in enumerate(metrics.items()):
            bars = axs[idx].bar(self.class_names, scores, color=colors)
            axs[idx].set_title(f'{metric} por Classe (Val Set)')
            axs[idx].set_ylabel(metric)
            axs[idx].tick_params(axis='x', rotation=45)
            for bar, score in zip(bars, scores):
                axs[idx].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{score:.3f}', ha='center', va='bottom')
        plt.tight_layout()
        plt.savefig('results/classification_report.png', dpi=150, bbox_inches='tight')
        plt.show()

        macro_f1 = report['macro avg']['f1-score']
        print(f"Métricas Val: Accuracy={100*self.val_acc_final:.2f}%, Macro F1={macro_f1:.4f}")

    def plot_predictions_histogram(self):
        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        unique, counts_real = np.unique(self.all_labels, return_counts=True)
        axs[0].bar(self.class_names, counts_real, color='blue', alpha=0.7)
        axs[0].set_title('Distribuição de Classes Reais (Val)')
        axs[0].set_ylabel('Contagem')
        axs[0].tick_params(axis='x', rotation=45)

        unique, counts_pred = np.unique(self.all_preds, return_counts=True)
        axs[1].bar(self.class_names, counts_pred, color='red', alpha=0.7)
        axs[1].set_title('Distribuição de Classes Preditas (Val)')
        axs[1].set_ylabel('Contagem')
        axs[1].tick_params(axis='x', rotation=45)
        plt.tight_layout()
        plt.savefig('results/predictions_histogram.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("Histograma de predições salvo em 'results/predictions_histogram.png'.")

    def plot_roc_curve(self):
        y_true_bin = label_binarize(self.all_labels, classes=range(self.num_classes))
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        for i in range(self.num_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], self.all_probs[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])

        plt.figure(figsize=(8, 6))
        colors = ['blue', 'red', 'green']
        for i, color in zip(range(self.num_classes), colors):
            plt.plot(fpr[i], tpr[i], color=color, lw=2,
                     label=f'{self.class_names[i]} (AUC = {roc_auc[i]:.2f})')
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Curva ROC Multi-Classe (Val Set)')
        plt.legend(loc="lower right")
        plt.savefig('results/roc_curve.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("Curva ROC salva em 'results/roc_curve.png'.")

    def plot_pr_curve(self):
        y_true_bin = label_binarize(self.all_labels, classes=range(self.num_classes))
        precision = dict()
        recall = dict()
        average_precision = dict()
        for i in range(self.num_classes):
            precision[i], recall[i], _ = precision_recall_curve(y_true_bin[:, i], self.all_probs[:, i])
            average_precision[i] = average_precision_score(y_true_bin[:, i], self.all_probs[:, i])

        plt.figure(figsize=(8, 6))
        colors = ['blue', 'red', 'green']
        for i, color in zip(range(self.num_classes), colors):
            plt.plot(recall[i], precision[i], color=color, lw=2,
                     label=f'{self.class_names[i]} (AP = {average_precision[i]:.2f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Curva Precision-Recall Multi-Classe (Val Set)')
        plt.legend(loc="lower left")
        plt.savefig('results/pr_curve.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("Curva Precision-Recall salva em 'results/pr_curve.png'.")

    def generate_all_graphics(self):
        print("Gerando gráficos de resultados em 'results/'...")
        self.plot_simple_accuracy()
        self.plot_curves()
        self.plot_confusion_matrix()
        self.plot_classification_report()
        self.plot_predictions_histogram()
        self.plot_roc_curve()
        self.plot_pr_curve()
        print("Todos os gráficos gerados com sucesso!")

def main():
    pickle_file = 'lenet_results.pkl'  # Nome do arquivo pickle com os dados de treinamento
    if not os.path.exists(pickle_file):
        raise FileNotFoundError(f"{pickle_file} não encontrado. Rode o treinamento primeiro.")

    with open(pickle_file, 'rb') as f:
        training_data = pickle.load(f)

    graphics = LeNetGraphics(training_data)
    graphics.generate_all_graphics()

    print("Execução concluída! Todos os gráficos foram gerados em 'results/' e 'images/'.")

if __name__ == "__main__":
    main()
