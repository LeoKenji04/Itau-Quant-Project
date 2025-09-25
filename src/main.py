from src.data import baixar_dados
from src.utils import calcular_spread_ols, calcular_zscore
from src.cointegration import testar_cointegracao
import matplotlib.pyplot as plt

df = baixar_dados(['PETR4.SA', 'VALE3.SA'], '2020-01-01', '2025-09-23')

pvalor = testar_cointegracao(df['PETR4.SA'], df['VALE3.SA'])
print(f"P-valor de cointegração: {pvalor}")

JANELA_SPREAD = 60
spread, beta_series = calcular_spread_ols(df['PETR4.SA'], df['VALE3.SA'], JANELA_SPREAD)

zcore = calcular_zscore(spread, JANELA_SPREAD)

plt.figure(figsize=(12,8))
plt.subplot(211)
plt.title('Spread PETR4 vs VALE3')
plt.plot(spread)
plt.subplot(212)
plt.title('Z-score do Spread')
plt.plot(zscore)
plt.axhline(y=1.8, color='r', linestyle='--', label='Entrada Short')
plt.axhline(y=-1.8, color='g', linestyle='--', label='Entrada Long')
plt.axhline(y=0, color='k', linestyle='-', label='Saída')
plt.legend()
plt.tight_layout()
plt.savefig('../results/primeiro_teste_spread_zscore.png')
plt.show()