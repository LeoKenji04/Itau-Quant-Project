# Itau-Quant-Project — Explicação Didática

Este documento é uma versão didática e estendida do README do projeto. Foi escrito como se estivéssemos em uma sala de aula — linguagem clara e exemplos visuais (conceituais) para quem está começando.

## 1 — Intuição principal

Imagine dois ativos que, por alguma razão, se movem juntos no longo prazo: por exemplo, duas ações do mesmo setor ou um ativo e um derivativo ligado a ele. Mesmo que as cotações oscilem, a diferença entre eles (o "spread") tende a flutuar em torno de uma média.

Quando o spread se afasta muito dessa média, a hipótese é que ele vai voltar — essa é a ideia central por trás da estratégia de pares: aproveitar a reversão à média do spread.

## 2 — Componentes básicos (em linguagem simples)

- Hedge ratio (`beta`): um número que diz quantas unidades de Y neutralizam o risco de X. Ex.: se `beta = 1.5`, então para cada 1 unidade de X você usaria 1.5 unidades de Y para criar o spread.

- Spread: a diferença ajustada entre X e Y:

  $$spread_t = price^X_t - \beta_t \times price^Y_t$$

- Z-score: padronização do spread — é como dizer "quantos desvios padrão o spread está longe da média". Formula:

  $$z_t = \frac{spread_t - \mu}{\sigma}$$

  onde $\mu$ e $\sigma$ são a média móvel e o desvio padrão do spread.

- Sinais: quando $z$ fica muito alto (por exemplo, $>2$) nós abrimos posição esperando reversão; quando $z$ volta para perto de zero (por exemplo, $<0.5$) fechamos.

## 3 — Arquitetura do código (mapa rápido)

- `src/data.py` — coleta dados (Yahoo), lida com fusos, pré-processa e escreve parquets em `raw_data/`.
- `tools/incremental_downloader.py` — downloader robusto (retry, proxy/Tor fallback).
- `src/cointegration.py` — funções para testar cointegração e estimar `beta`.
- `src/strategy.py` — função(s) que transformam z-score e indicadores em sinais de entrada/saída; aplica filtros extra (momentum, timeout, stop-loss).
- `src/features.py` — constrói features a partir dos preços (janelas móveis, returns, rank features etc.).
- `src/pairs_selection_ml.py` — treina um baseline (LightGBM) para priorizar pares promissores.
- `agents/train_drl.py` — código para treinar agente DRL (PPO) caso queira explorar políticas dinâmicas.
- `src/backtest.py` — executa backtest, calcula métricas e gera relatórios gráficos e logs em `models/backtest_reports/`.
- `src/main.py` — orquestrador: monta dataset, treina baseline, seleciona pares, treina DRL (opcional) e executa backtest.

## 4 — Pipeline em etapas (com exemplos simples)

1) Ler/baixar preços → alinha datas entre ativos.
2) Estimar cointegracao / beta → construir spread.
3) Calcular z-score do spread (janela móvel) → sinalizar entradas e saídas.
4) Filtrar sinais (momentum/stop-loss/timeout) → reduzir ruído.
5) Treinar baseline (LightGBM) para rankear pares.
6) (Opcional) Treinar DRL para execução/alloc.
7) Backtest final → gerar relatórios visuais e logs.

## 5 — O que o `backtest` salva (e por que é útil)

Ao rodar um backtest você terá uma pasta por backtest contendo:

- `equity_curve.png`: mostra o capital ao longo do tempo. Se estiver subindo com poucos saltos, é bom.
- `drawdown.png`: mostra perdas desde picos. Útil para ver riscos de cauda.
- `price_with_signals.png`: visualização intuitiva de onde entramos/saímos.
- `returns_hist.png`: ajuda a ver se há grande assimetria (riscos extremos).
- `rolling_sharpe.png`: estabilidade da performance ao longo do tempo.
- `trades.csv`: histórico de trades (entry, exit, pnl, duração).
- `metrics.json` / `metrics.txt`: resumo numérico (CAGR, Vol, Sharpe, MaxDD, HitRate).

Estes arquivos permitem que você conte uma história simples: quantos trades, quais funcionaram, qual a perda máxima, e se o sistema é consistente.

## 6 — Como rodar (passo a passo) — exemplos para Windows (PowerShell)

1) Instalar dependências (recomendo criar um ambiente dedicado):

```powershell
py -3 -m pip install --user -r requirements.txt
py -3 -m pip install --user matplotlib seaborn psutil pyarrow
```

2) Rodar `main` em modo rápido (dry-run) para checar que tudo está alinhado:

```powershell
py -3 src\main.py --dry-run
```

3) Rodar pipeline completo (atenção ao tempo/recursos):

```powershell
py -3 src\main.py
```

4) Rodar overnight em outra máquina e salvar relatórios:

```powershell
setx BACKTEST_REPORT_DIR "C:\Users\You\Itau-Quant-Project\models\backtest_reports"
Start-Process -NoNewWindow -FilePath py -ArgumentList 'src\main.py --drl-timesteps 5000' -RedirectStandardOutput 'run_stdout.log' -RedirectStandardError 'run_stderr.log'
```

Dicas: use `--drl-timesteps` baixo (ex.: 5000) para testes. Para produção aumente conforme recurso disponível.

## 7 — Interpretação rápida (como explicar para alguém aprendendo)

- Equity subindo e drawdown controlado: sinal de estabilidade.
- Equity com saltos profundos: pode haver risco de concentração; inspecione `trades.csv`.
- Baixo número de trades: métricas como Sharpe ficam instáveis (poucos eventos).

## 8 — Problemas frequentes e soluções rápidas

- "No module named pyarrow" → `py -3 -m pip install --user pyarrow`
- Yahoo Finance retorna 403/CAPTCHA → use `tools/incremental_downloader.py` com `--proxies-file` ou `--use-tor`.
- Falta de índices ou tickers no cache → verifique `raw_data/` e execute downloader em modo amostra (`--sample`).

## 9 — Próximos passos que eu posso aplicar para você (automático)

- Atualizar `src/main.py` para passar nomes únicos por par e garantir que cada backtest gere uma pasta separada.
- Criar `models/backtest_reports/README.md` curto que descreve os arquivos gerados (para apresentação).
- Gerar um notebook auto-analisador que abre todas as pastas de backtest e gera um dashboard resumido.

Se quiser que eu execute alguma dessas alterações — por exemplo atualizar o `main` para salvar relatórios com nomes únicos — diga qual prefere que eu faça e eu aplico em seguida.
