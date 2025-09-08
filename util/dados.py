import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Dicionário para renomear colunas
renomear_colunas = {
    'age': 'idade',
    'job': 'profissao',
    'marital': 'estado_civil',
    'education': 'educacao',
    'default': 'inadimplente',
    'balance': 'saldo_conta',
    'housing': 'emprestimo_moradia',
    'loan': 'emprestimo_pessoal',
    'contact': 'contato',
    'day': 'dia',
    'month': 'mes',
    'duration': 'duracao',
    'campaign': 'campanha',
    'pdays': 'dias_passados',
    'previous': 'chamadas_anteriores',
    'poutcome': 'resultado_anterior',
    'y': 'oferta'
}

def preprocessar_dados(df, treino=True):
    '''
    Pré-processa os dados brutos, renomeando colunas, removendo irrelevantes e convertendo categorias.

    Parâmetros:
    df : DataFrame
        Conjunto de dados a ser processado.
    treino : bool, opcional (default=True)
        Indica se os dados incluem a variável alvo 'oferta'.

    Retorno:
    DataFrame
        Dados prontos para modelagem.
    '''

    # Renomeia colunas
    df = df.rename(columns=renomear_colunas)

    # Remove colunas não utilizadas
    df = df.drop(['id', 'profissao', 'estado_civil', 'educacao', 'contato', 'dia', 'mes'], axis=1)

    # Converte variáveis categóricas para numéricas
    df = df.replace({
        'inadimplente': {'yes': 1, 'no': 0},
        'emprestimo_moradia': {'yes': 1, 'no': 0},
        'emprestimo_pessoal': {'yes': 1, 'no': 0},
        'resultado_anterior': {'unknown': 0, 'failure': 0, 'other': 0, 'success': 1}
    })

    # Se for treino, retorna com a coluna 'oferta'
    if treino:
        return df
    else:
        # No teste, não existe 'oferta'
        return df

def treinar_ia():
    '''
    Treina modelos de classificação (Random Forest e KNN), avalia desempenho e exibe métricas.

    Retorna:
    modelo_arvore : modelo treinado
    scaler : objeto de padronização
    '''
    dados_treino = pd.read_csv('./dados/train.csv')

    # Aplica pré-processamento nos dados (normalização, limpeza, etc.)
    dados_treino = preprocessar_dados(dados_treino, treino=True)

    # Separa a variável alvo ('oferta') das variáveis preditoras
    y = dados_treino['oferta']
    X = dados_treino.drop('oferta', axis=1)

    # Padroniza os dados (média = 0, desvio padrão = 1)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Divide os dados em treino e teste (70% treino, 30% teste)
    X_treino, X_teste, y_treino, y_teste = train_test_split(X, y, test_size=0.3, random_state=1)

    # Instancia dois modelos: Árvore de Decisão e KNN
    modelo_arvore = RandomForestClassifier(random_state=1)
    modelo_vizinhos = KNeighborsClassifier()

    # Faz previsões com os dados de teste
    modelo_arvore.fit(X_treino, y_treino)
    modelo_vizinhos.fit(X_treino, y_treino)

    # Previsões
    previsao_arvore = modelo_arvore.predict(X_teste)
    previsao_vizinhos = modelo_vizinhos.predict(X_teste)

    # Probabilidades para ROC AUC
    probas_arvore = modelo_arvore.predict_proba(X_teste)[:, 1]
    probas_vizinhos = modelo_vizinhos.predict_proba(X_teste)[:, 1]

    # Métricas
    print(f"Acurácia (Árvore): {accuracy_score(y_teste, previsao_arvore):.4f}")
    print(f"Acurácia (KNN): {accuracy_score(y_teste, previsao_vizinhos):.4f}")

    # Calcula e imprime a métrica ROC AUC
    auc_arvore = roc_auc_score(y_teste, probas_arvore)
    auc_vizinhos = roc_auc_score(y_teste, probas_vizinhos)
    print(f"ROC AUC (Árvore): {auc_arvore:.4f}")
    print(f"ROC AUC (KNN): {auc_vizinhos:.4f}")

    print("\nRelatório de Classificação (Árvore de Decisão):")
    print(classification_report(y_teste, previsao_arvore))

    # Curva ROC para visualização
    fpr, tpr, _ = roc_curve(y_teste, probas_arvore)
    plt.plot(fpr, tpr, label=f"Árvore (AUC = {auc_arvore:.2f})")
    fpr_knn, tpr_knn, _ = roc_curve(y_teste, probas_vizinhos)
    plt.plot(fpr_knn, tpr_knn, label=f"KNN (AUC = {auc_vizinhos:.2f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("Falso Positivo")
    plt.ylabel("Verdadeiro Positivo")
    plt.title("Curva ROC")
    plt.legend()
    plt.show()

    return modelo_arvore, scaler

def aplicar_modelo(modelo, scaler):
    '''
    Aplica um modelo treinado aos dados de teste, gera previsões e salva em CSV.

    Parâmetros:
    modelo : objeto com método .predict()
    scaler : objeto com método .transform()

    Retorno:
    None
    '''
    dados_teste = pd.read_csv('./dados/test.csv')

    # Aplica a função de pré-processamento nos dados de teste
    # O parâmetro treino=False indica que estamos tratando dados de teste
    dados_teste_proc = preprocessar_dados(dados_teste, treino=False)

    dados_padronizados = scaler.transform(dados_teste_proc)
    previsao = modelo.predict(dados_padronizados)

    # Cria um DataFrame com os resultados para submissão
    # A coluna 'id' é extraída novamente do arquivo original de teste
    # A coluna 'y' contém as previsões geradas pelo modelo
    submissao = pd.DataFrame({
        'id': pd.read_csv('./dados/test.csv')['id'],
        'y': previsao
    })

    submissao.to_csv('./dados/sample_submission.csv', index=False)
    print('\nPrevisões salvas em sample_submission.csv')