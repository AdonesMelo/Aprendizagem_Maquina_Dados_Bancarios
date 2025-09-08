# 🤖 Pipeline de IA para Classificação de Ofertas
Este projeto implementa um pipeline completo de machine learning para prever se um cliente aceitará uma oferta bancária, utilizando modelos de classificação como Random Forest e KNN.

## 📁 Estrutura do Projeto
```
├── main.py                  # Script principal que executa o pipeline
├── util/
│   └── dados.py             # Funções de pré-processamento, treinamento e aplicação do modelo
├── dados/
│   ├── train.csv            # Dados de treino
│   ├── test.csv             # Dados de teste
│   └── sample_submission.csv # Previsões geradas
```

## 🚀 Como Executar
1. Instale as dependências:
```
pip install pandas scikit-learn matplotlib
```
2. Execute o script principal:
```
python main.py
```

3. Resultado:
 - Métricas de desempenho dos modelos são exibidas no terminal.
 - Curvas ROC são plotadas.
- Previsões são salvas em dados/sample_submission.csv.

## 🧠 Modelos Utilizados
```
RandomForestClassifier
```
```
KNeighborsClassifier
```
Ambos são treinados e avaliados com métricas como:
- Acurácia
- ROC AUC
- Relatório de classificação

## 🧼 Pré-processamento
- Renomeia colunas para português
- Remove variáveis irrelevantes
- Converte variáveis categóricas binárias em numéricas
- Padroniza os dados com StandardScaler

## 📊 Avaliação
O desempenho dos modelos é avaliado com:
- Acurácia
- ROC AUC
- Curvas ROC
- Relatório de classificação (precision, recall, f1-score)

## 📦 Saída
O arquivo sample_submission.csv contém:
- id: identificador do cliente
- y: previsão do modelo (0 ou 1)
