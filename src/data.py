import yfinance as yf
import pandas as pd
import os

def baixar_dados(tickers, data_inicial, data_final):
    print(f"Baixando dados de {tickers} entre {data_inicial} e {data_final}")
    dados = yf.download(tickers, start = data_inicial, end = data_final)
    precos_ajustados = dados['Adj Close']
    return precos_ajustados

def salvar_dados(df, caminho):
    df.to_csv(caminho)
    print(f"Dados salvos em {caminho}")

if __name__ == "__main__":
    # DEFINFIÇÕES
    TICKERS = ['PETR4.SA', 'VALE3.SA']
    DATA_INICIAL = '2020-01-01'
    DATA_FINAL = '2025-09-23'
    CAMINHO_RAW_DATA = 'C:\\Users\\jezor\\quant_itau_project\\raw_data\\precos_petr4_vale3.csv'

    # EXECUÇÃO
    df_precos = baixar_dados(TICKERS, DATA_INICIAL, DATA_FINAL)
    salvar_dados(df_precos, CAMINHO_RAW_DATA)

    # Inspeção
    print("\nPrimeiras linhas de dados:")
    print(df_precos.head())
    print(f"\nDimensões do DataFrame: {df_precos.shape}")
    print(f"\nValores faltantes: {df_precos.isnull().sum()}")
