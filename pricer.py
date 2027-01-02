import numpy as np


def simulate_final_prices(S, r, sigma, T, n=1_000_000, seed=42):
    
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n)
    drift = (r - 0.5 * sigma**2) * T
    shock = sigma * np.sqrt(T) * Z
    return S * np.exp(drift + shock)


def price_with_error(S, K, r, sigma, T, kind="call", n=1_000_000, seed=42):
    """Return the Monte Carlo price and its standard error."""
    final_price = simulate_final_prices(S, r, sigma, T, n, seed)

    if kind == "call":
        payoff = np.maximum(final_price - K, 0)
    elif kind == "put":
        payoff = np.maximum(K - final_price, 0)
    else:
        raise ValueError("kind must be 'call' or 'put'")

    discounted = np.exp(-r * T) * payoff
    price = discounted.mean()
    error = discounted.std(ddof=1) / np.sqrt(n)
    return price, error


def price_option(S, K, r, sigma, T, kind="call", n=1_000_000, seed=42):
    """Return the Monte Carlo price of a European call or put."""
    price, error = price_with_error(S, K, r, sigma, T, kind, n, seed)
    return price


if __name__ == "__main__":
    for K in (80, 100, 120):
        call = price_option(S=100, K=K, r=0.05, sigma=0.20, T=1)
        put = price_option(S=100, K=K, r=0.05, sigma=0.20, T=1, kind="put")
        print(f"Strike {K}: call {call:.2f}, put {put:.2f}")
        print(f"   call - put    = {call - put:.2f}")
        print(f"   S - K*e^(-rT) = {100 - K * np.exp(-0.05):.2f}")
       

    
          
          