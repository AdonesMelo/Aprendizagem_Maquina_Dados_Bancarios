from util.dados import treinar_ia, aplicar_modelo

def main():
    '''
    Executa o pipeline completo de IA: treinamento do modelo, aplicação nos dados de teste e geração de previsões.

    Retorno:
    None
    '''
    try:
        print('Iniciando pipeline de IA...\n')

        # Treina o modelo e obtém o scaler
        modelo_arvore, scaler = treinar_ia()

        # Aplica o modelo nos dados de teste
        aplicar_modelo(modelo_arvore, scaler)

        print('\nProcesso concluído com sucesso!')

    except Exception as e:
        print(f'Erro durante execução: {e}')

if __name__ == '__main__':
    main()
