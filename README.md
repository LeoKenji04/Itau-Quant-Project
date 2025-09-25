# Desafio Quant Itaú 2025 — Pares Cointegrados

## 1. Visão Geral
Este projeto implementa uma estratégia quantitativa baseada em **cointegração entre pares de ativos**.  
A hipótese é que certos pares mantêm relação de longo prazo.  
Quando o spread se desvia do equilíbrio, espera-se **reversão à média**.

## 2. Estrutura
- `src/data.py`: coleta e limpeza de dados
- `src/cointegration.py`: testes de cointegração
- `src/strategy.py`: sinais de trade (z-score)
- `src/backtest.py`: simulação e métricas
- `src/utils.py`: funções auxiliares
- `data_raw/`: dados brutos
- `data_processed/`: dados tratados
- `results/`: gráficos e métricas
- `docs/`: relatórios e prompts IA

## Como rodar