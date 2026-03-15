import os
import torch

from app.alex_net_boost.alex_net_boost import AlexNetTrainer


def main():
    print("=== Iniciando Pipeline: Execução AlexNet via Objeto + Gráficos ===")
    print("Certifique-se de que o dataset está em '../data_filtered/' e requisitos instalados.")
    print("Treinando do zero com otimizações (oversampling para desbalanceamento).")

    print("\n=== Passo 1: Configurando Objeto AlexNetTrainer (Do Zero) ===")
    try:
        trainer = AlexNetTrainer(
            data_dir='../data_filtered',
            num_classes=3,
            class_names=['comminuted', 'oblique_displaced', 'transverse_displaced'],
            batch_size=32,
            epochs=50,
            learning_rate=0.0005,
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        )
        print("✓ Objeto AlexNetTrainer instanciado com sucesso!")
    except Exception as e:
        print(f"✗ Erro ao instanciar objeto: {e}")
        return

    print("\n=== Passo 2: Executando Treinamento via Objeto ===")
    try:
        results = trainer.train()
        print("✓ Treinamento concluído via objeto!")
        print(f"- Melhor Val Acc: {results['final_val_acc'] * 100:.2f}%")
        print(f"- F1-Score Macro: {results['final_f1_score']:.4f}")
        print("- Arquivos salvos: alexnet_fractures.pth, best_alexnet_model.pth, alexnet_results.pkl")
    except Exception as e:
        print(f"✗ Erro no treinamento via objeto: {e}")
        return

    print("\n=== Passo 3: Gerando 8 Gráficos de Análise ===")
    try:
        if os.path.exists('alexnet_results.pkl'):
            run_plotting()
            print("✓ Gráficos gerados com sucesso!")
            print("- Arquivos: alexnet_*.png (Loss/Acc, Confusion Matrix, ROC, PR, etc.)")
        else:
            print("✗ alexnet_results.pkl não encontrado. Treinamento falhou em salvar.")
    except Exception as e:
        print(f"✗ Erro na geração de gráficos: {e}")
        print("Tente rodar 'python plot_alexnet_results.py' manualmente.")

    print("\n=== Pipeline Concluído! ===")
    print("Verifique os prints do treinamento e os PNGs gerados na pasta atual.")
    print("Se F1 <0.50, o desbalanceamento persiste – considere mais dados ou transfer learning.")


if __name__ == "__main__":
    main()