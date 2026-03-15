from app.le_net.le_net import LeNet
from app.le_net.le_net_graphics import LeNetGraphics

lenet = LeNet(
    data_dir='../data_filtered',
    batch_size=32,
    epochs=50,
    lr=0.001,
    input_size=224,
    num_classes=3,
    class_names=['comminuted', 'oblique_displaced', 'transverse_displaced']
)

print("Iniciando treinamento...")
lenet.train()

print("Salvando resultados em .pkl...")
lenet.save_results('lenet_results.pkl')  # Salva tudo (losses, accs, preds, probs, etc.)

print("Gerando visualização de camadas...")
lenet.visualize_layers()

training_data = lenet.get_training_data()

graphics = LeNetGraphics(training_data)

print("Gerando gráficos...")
graphics.generate_all_graphics()

print("Execução concluída! Verifique as pastas 'images/' e 'results/' para os arquivos gerados.")
print("Resultados salvos em 'lenet_results.pkl' para uso futuro.")