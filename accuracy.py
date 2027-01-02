from black_scholes import black_scholes
from pricer import price_with_error

exact = black_scholes(100, 100, 0.05, 0.20, 1)
print(f"Exact: {exact:.4f}")

for n in (100, 10_000, 1_000_000):
    price, error = price_with_error(100, 100, 0.05, 0.20, 1, n=n)
    low = price - 1.96 * error
    high = price + 1.96 * error
    print(f"n = {n:>9,}: {price:.4f}, error {error:.4f}, range {low:.4f} to {high:.4f}")