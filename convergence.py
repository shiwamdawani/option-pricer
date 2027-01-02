import matplotlib.pyplot as plt
import numpy as np

from black_scholes import black_scholes
from pricer import price_with_error

exact = black_scholes(100, 100, 0.05, 0.20, 1)
sizes = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]

prices = []
errors = []
for n in sizes:
    price, error = price_with_error(100, 100, 0.05, 0.20, 1, n=n)
    prices.append(price)
    errors.append(error)

prices = np.array(prices)
errors = np.array(errors)

plt.figure(figsize=(8, 5))
plt.fill_between(sizes, prices - 1.96 * errors, prices + 1.96 * errors,
                 alpha=0.25, label="95% confidence interval")
plt.plot(sizes, prices, marker="o", label="Monte Carlo price")
plt.axhline(exact, color="black", linestyle="--", label=f"Black-Scholes ({exact:.2f})")
plt.xscale("log")
plt.xlabel("Number of simulations (log scale)")
plt.ylabel("Call option price ($)")
plt.title("The Monte Carlo price settles on the exact answer")
plt.legend()
plt.savefig("convergence.png", dpi=150, bbox_inches="tight")
print("Saved convergence.png")