# Bone Fracture CNN Classifier

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Descrição

Classificador de fraturas ósseas em raios-X usando CNNs em PyTorch. Suporta 3 classes: **comminuted**, **oblique_displaced**, **transverse_displaced**. Modelos: LeNet, AlexNet, ResNet18.

## Recursos

- Treinamento com augmentation e métricas salvas em .pkl.
- Gráficos automáticos: curvas, matriz de confusão normalizada, ROC/PR, feature maps.
- Modular: Treine um modelo e gere plots separadamente.

## Instalação

```bash
pip install torch torchvision torchaudio numpy matplotlib seaborn scikit-learn pillow

## Preparação do Dataset

O dataset não está no repositório. Baixe do Kaggle: [Human Bone Fractures Image Dataset (HBFMID)](https://www.kaggle.com/datasets/orvile/human-bone-fractures-image-dataset-hbfmid).

1. Descompacte em `dataset/`.
2. Rode o script de filtro (se necessário para limpar/renomear):
   python filter_dataset.py  # Ajuste para seu script de pré-processamento
   ```
   - Esperado: `data_filtered/train/comminuted/`, `data_filtered/val/oblique_displaced/`, etc.
   - Mínimo: 100+ imgs/classe no train; 20+ no val.

## Uso

### Treinamento e Gráficos (LeNet)
```bash
cd app/le_net
python main.py
```
- Treina LeNet (50 épocas).
- Salva `lenet_results.pkl`.
- Gera plots em `images/` e `results/`.

### Gráficos Separados (de .pkl)
```python
# generate_graphics.py
import pickle
from app.le_net.le_net_graphics import LeNetGraphics

with open('lenet_results.pkl', 'rb') as f:
    data = pickle.load(f)

graphics = LeNetGraphics(data)
graphics.generate_all_graphics()
```

### Outros Modelos
- **AlexNet**: `python app/alex_net/alex_net_boost.py posteriormente python app/alex_net/alex_net_graphics.py`
- **Híbrido**: `python app/free_model/resnet18.py posteriormente python app/free_model/resnet18_graphics.py`

## Resultados (Exemplo com Modelos)


Comparação de desempenho nos modelos testados:


![Tabela de Comparação de Resultados](results/tabela_de_comparacao_de_resultados.png)


- **LeNet**: 69.6% de acurácia no conjunto de teste. ![LeNet Results](results/lenet_results.png)

- **AlexNet**: 79.35% de acurácia no conjunto de teste. ![AlexNet Results](results/alexnet_results.png)

- **AlexNet Boost**: 98.9% de acurácia no conjunto de teste. ![AlexNet Boost Results](results/alexnet_boost_results.png)

- **ResNet18**: 93.5% de acurácia no conjunto de teste, com 100% de recall na classe comminuted (a mais difícil). ![ResNet18 Results](results/resnet18_results.png)

## Camadas Convulacionais (Feature Maps)

- Exemplo de feature maps extraídos das camadas convolucionais do modelo híbrido ResNet18. ![Feature Maps](results/feature_maps_resnet18.png)
- Exemplo de feature maps extraídos das camadas convolucionais do modelo AlexNet Boost. ![Feature Maps](results/feature_maps_alexnet_boost.png)

## Estrutura

```
bone-fracture-cnn/
├── app/
│   ├── alex_net/        # AlexNet + plots
│   ├── alex_net_boost/  # AlexNet with ImageNet + plots
│   ├── data_filtered/   # Dataset after filtering performed by /scripts
│   ├── free_model/      # Híbrido ResNet
│   ├── le_net/          # Modified Resnet18
│   └── scripts/         # Scripts to filter and analyze the dataset
└── README.md
```