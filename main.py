# ===========================================================
# Workshop 3 — Portfolio Insurance Strategies
# Pierre Clauss (Python translation by Huoshi)
# ===========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

# ------------------------
# 1. Parameters
# ------------------------
mu = 0.05          # annualized expected return (5%)
sigma = 0.20       # annualized volatility (20%)
rf = 0.02          # risk-free rate (2%)
strike = 100       # initial capital
stress = 0.20      # 20% stress
tol = 0.0          # tolerance (for multiplier adjustment)
mat = 1            # maturity in years
delta = 1/12       # monthly steps
nsimul = 10000     # Monte-Carlo paths

n = int(mat / delta)
rf1 = (1 + rf)**delta - 1
mu1 = (1 + mu)**delta - 1
sigma1 = sigma * np.sqrt(delta)

# ------------------------
# 2. Monte Carlo simulation of returns
# ------------------------
u = np.random.rand(n, nsimul)
r = norm.ppf(u, mu1, sigma1)    # risky asset returns
rRNP = norm.ppf(u, rf1, sigma1) # risk-neutral returns

equity = np.zeros((n+1, nsimul))
equityRNP = np.zeros((n+1, nsimul))
equity[0, :] = strike
equityRNP[0, :] = strike

for i in range(n):
    equity[i+1, :] = equity[i, :] * (1 + r[i, :])
    equityRNP[i+1, :] = equityRNP[i, :] * (1 + rRNP[i, :])

# ------------------------
# 3. Call option pricing (Black-Scholes)
# ------------------------
call = np.zeros((n+1, nsimul))
for j in range(nsimul):
    call[n, j] = max(0, equityRNP[n, j] - strike)

for i in range(n):
    ttm = mat - i * delta
    d0 = ((rf - sigma**2 / 2) * ttm + np.log(equityRNP[i, :] / strike)) / (sigma * np.sqrt(ttm))
    d1 = d0 + sigma * np.sqrt(ttm)
    call[i, :] = equityRNP[i, :] * norm.cdf(d1) - strike * np.exp(-rf * ttm) * norm.cdf(d0)

# ------------------------
# 4. Floor values (risk-free asset)
# ------------------------
floor = np.zeros(n+1)
for i in range(n+1):
    floor[i] = strike / (1 + rf)**(mat - i*delta)

# ------------------------
# 5. OBPI simulation
# ------------------------
obpi_call = np.zeros((n+1, nsimul))
robpi_call = np.zeros((n, nsimul))
obpi_call[0, :] = strike
gearing = (obpi_call[0, 0] - floor[0]) / call[0, 0]

for i in range(n):
    obpi_call[i+1, :] = floor[i+1] + gearing * call[i+1, :]
    robpi_call[i, :] = obpi_call[i+1, :] / obpi_call[i, :] - 1

# ------------------------
# 6. CPPI simulation
# ------------------------
cppi = np.zeros((n+1, nsimul))
rcppi = np.zeros((n, nsimul))
cushion = np.zeros((n+1, nsimul))
multiplier = np.zeros((n+1, nsimul))
expo_exante = np.zeros((n+1, nsimul))
expo_expost = np.zeros((n+1, nsimul))

cppi[0, :] = strike
cushion[0, :] = cppi[0, :] - floor[0]
multiplier[0, :] = 1 / stress
expo_exante[0, :] = multiplier[0, :] * cushion[0, :]
expo_expost[0, :] = expo_exante[0, :]

boundary_inf = multiplier[0, 0] * (1 - tol)
boundary_sup = multiplier[0, 0] * (1 + tol)

for i in range(n):
    expo_exante[i+1, :] = expo_expost[i, :] * equity[i+1, :] / equity[i, :]
    cppi[i+1, :] = expo_exante[i+1, :] + (cppi[i, :] - expo_expost[i, :]) * floor[i+1] / floor[i]
    cushion[i+1, :] = cppi[i+1, :] - floor[i+1]
    multiplier[i+1, :] = expo_exante[i+1, :] / np.where(cushion[i+1, :] == 0, np.nan, cushion[i+1, :])
    multiplier[i+1, np.isnan(multiplier[i+1, :])] = multiplier[0, 0]
    expo_expost[i+1, :] = np.where(
        (multiplier[i+1, :] < boundary_inf) | (multiplier[i+1, :] > boundary_sup),
        multiplier[0, 0],
        multiplier[i+1, :]
    ) * np.where(cushion[i+1, :] < 0, 0, cushion[i+1, :])
    rcppi[i, :] = cppi[i+1, :] / cppi[i, :] - 1

# ------------------------
# 7. Monte Carlo results
# ------------------------
fin_return = np.zeros((nsimul, 3))
price = np.zeros((nsimul, 3))
vol = np.zeros((nsimul, 3))
insur = np.zeros((nsimul, 3))

for j in range(nsimul):
    price[j, 0] = equity[n, j]
    price[j, 1] = obpi_call[n, j]
    price[j, 2] = cppi[n, j]
    fin_return[j, 0] = (equity[n, j] / strike)**(1/mat) - 1
    fin_return[j, 1] = (obpi_call[n, j] / strike)**(1/mat) - 1
    fin_return[j, 2] = (cppi[n, j] / strike)**(1/mat) - 1
    vol[j, 0] = np.std(r[:, j]) / np.sqrt(delta)
    vol[j, 1] = np.std(robpi_call[:, j]) / np.sqrt(delta)
    vol[j, 2] = np.std(rcppi[:, j]) / np.sqrt(delta)
    insur[j, 0] = 1 if price[j, 0] >= strike else 0
    insur[j, 1] = 1 if price[j, 1] >= strike else 0
    insur[j, 2] = 1 if price[j, 2] >= strike else 0

ret_MC = fin_return.mean(axis=0)
vol_MC = vol.mean(axis=0)
insur_MC = insur.mean(axis=0)

results = pd.DataFrame({
    "Equity":   [ret_MC[0], vol_MC[0], insur_MC[0]],
    "OBPI":     [ret_MC[1], vol_MC[1], insur_MC[1]],
    "CPPI":     [ret_MC[2], vol_MC[2], insur_MC[2]]
}, index=["Annualised return", "Volatility", "Insurance rate"])

print("\n===== Monte Carlo Summary =====")
print(results.applymap(lambda x: f"{x:.4f}").to_string())

# ------------------------
# 8. Histograms
# ------------------------
plt.figure(figsize=(10,3))
plt.subplot(1,3,1)
plt.hist(equity[n, :], bins=100, color="gray")
plt.title("Equity prices at maturity")

plt.subplot(1,3,2)
plt.hist(obpi_call[n, :], bins=100, color="blue")
plt.title("OBPI prices at maturity")

plt.subplot(1,3,3)
plt.hist(cppi[n, :], bins=100, color="green")
plt.title("CPPI prices at maturity")

plt.tight_layout()
plt.show()
