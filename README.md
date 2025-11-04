# Desafio Quant Itaú 2025 — Pares Cointegrados

## 1. Visão Geral
Este repositório implementa uma estratégia de pares baseada em cointegração. A ideia central é construir um spread entre dois ativos (usando um hedge ratio, `beta`) e aproveitar desvios significativos desse spread para operar reversões à média.

## 2. Estrutura e módulos principais
Resumo dos arquivos e módulos que compõem o projeto (use os nomes de arquivos para localizar a lógica):

- `src/data.py` — coleta e pré-processamento de dados de preços (leitura/gravação Parquet).
- `tools/incremental_downloader.py` — downloader robusto (retry, pause, rotação de proxies, suporte Tor) que salva parquets em `raw_data/`.
- `src/cointegration.py` — funções para testar cointegração e estimar hedge ratio (`beta`).
- `src/strategy.py` — implementação dos sinais (z-score do spread, thresholds, filtros de momentum, timeout, stop-loss).
- `src/features.py` — construção de features (janelas móveis, returns, indicadores) usadas pelo ML.
- `src/pairs_selection_ml.py` — pipeline de treinamento do baseline (LightGBM) para rankear e selecionar pares promissores.
- `src/backtest.py` — simulação dos trades, cálculo de métricas e geração de relatórios visuais / logs em `models/backtest_reports/`.
- `src/main.py` — orquestração do pipeline completo: dataset, baseline, seleção de pares, treino DRL (opcional) e backtest.
- `src/utils.py` — funções utilitárias reutilizadas pelo código.

- `src/agents/train_drl.py` — código para treinar agente DRL (PPO via `stable-baselines3`), se desejado.
- `src/envs/pairs_env.py` — ambiente customizado para simulação/treino do agente DRL.

- `models/` — onde os modelos treinados são salvos; também usado para relatórios de backtest: `models/backtest_reports/`.
- `raw_data/` — cache de parquets por ticker e master `prices_all_*.parquet`.
- `docs/` — documentação e material didático (ex.: `docs/README_TEACHING.md`).

## 3. Como rodar (resumo rápido — PowerShell / Windows)
Siga estes passos básicos para executar o pipeline localmente ou rodar em outra máquina durante a noite.

1) Instalar dependências (recomendado criar um ambiente dedicado):

```powershell
py -3 -m pip install --user -r requirements.txt
py -3 -m pip install --user matplotlib seaborn psutil pyarrow
```

2) Rodar em modo dry-run (rápido, não treina DRL pesado):

```powershell
py -3 src\main.py --dry-run
```

3) Rodar pipeline completo (pode treinar DRL; cuidado com timesteps/potência computacional):

```powershell
py -3 src\main.py
```

4) Executar apenas o downloader (ex.: em outra máquina) e salvar cache em `raw_data/`:

```powershell
py -3 tools\incremental_downloader.py --sample 10 --pause 1 --jitter 0
```

Se você tiver bloqueios da Yahoo Finance, rode com proxies ou Tor:

```powershell
py -3 tools\incremental_downloader.py --proxies-file proxies.txt
# ou
py -3 tools\incremental_downloader.py --use-tor
```

5) Rodar overnight em outra máquina e garantir que relatórios sejam salvos:

Defina onde os relatórios devem ir (opcional, se não definido o padrão é `models/backtest_reports/`):

```powershell
setx BACKTEST_REPORT_DIR "C:\Path\To\Itau-Quant-Project\models\backtest_reports"
```

Inicie o processo e direcione logs de console para arquivos:

```powershell
Start-Process -NoNewWindow -FilePath py -ArgumentList 'src\main.py --drl-timesteps 5000' -RedirectStandardOutput 'run_stdout.log' -RedirectStandardError 'run_stderr.log'
```

## 4. Saída esperada e relatórios

Ao final dos backtests, cada execução gera uma pasta em `models/backtest_reports/<nome>/` com:

- `equity_curve.png`, `drawdown.png`, `price_with_signals.png`, `returns_hist.png`, `rolling_sharpe.png`
- `trades.csv` — histórico detalhado dos trades (entry, exit, pnl, duração)
- `metrics.json` / `metrics.txt` — resumo das métricas (CAGR, Vol, Sharpe, MaxDD, HitRate, NumTrades)
- `run_info.json` — timestamp e info do ambiente (python, plataforma, memória quando disponível)

## 5. Problemas comuns e como resolver

- Erro de leitura Parquet: instale `pyarrow` (`py -3 -m pip install --user pyarrow`).
- Dependências faltando (ex.: `stable-baselines3`, `torch`, `gymnasium`): instale conforme necessidade para treinar DRL.
- Yahoo Finance retornando 403/CAPTCHA: use `tools/incremental_downloader.py` com `--proxies-file` ou `--use-tor`.

## 6. Sugestões rápidas

- Use `--dry-run` após alterações de código para evitar treinos/baixos longos por engano.
- Garanta nomes únicos para backtests (o `main` pode ser ajustado para isso) para evitar sobrescrita de relatórios.
- Considere compactar (`zip`) a pasta `models/backtest_reports/` ao final se for transferir para outra máquina.

---

Se quiser, eu atualizo o `src/main.py` para gerar nomes de pasta únicos por par automaticamente (recomendado para runs em lote). Deseja que eu aplique essa alteração agora? 
