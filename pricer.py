import numpy as np


def simulate_final_prices(S, r, sigma, T, n=1_000_000, seed=42):
    
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n)
    drift = (r - 0.5 * sigma**2) * T
    shock = sigma * np.sqrt(T) * Z
    return S * np.exp(drift + shock)


def price_option(S, K, r, sigma, T, kind="call", n=1_000_000, seed=42):
    
    final_price = simulate_final_prices(S, r, sigma, T, n, seed)

    if kind == "call":
        payoff = np.maximum(final_price - K, 0)
    elif kind == "put":
        payoff = np.maximum(K - final_price, 0)
    else:
        raise ValueError("kind must be 'call' or 'put'")

    return np.exp(-r * T) * payoff.mean()



if __name__ == "__main__":
    print("Call:", price_option(S=100, K=100 , r=0.05, sigma=0.20, T=1))
    print("Put: ", price_option(S=100, K=100 , r=0.05, sigma=0.20, T=1, kind="put"))
       

    
          
          