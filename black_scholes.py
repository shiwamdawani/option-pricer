import numpy as np
from scipy.stats import norm

def black_scholes(S, K, r, sigma, T, kind="call"):
    """Return the exact Black-Scholes price of a European call or put."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if kind == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif kind == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    else:
        raise ValueError("kind must be 'call' or 'put'")


if __name__ == "__main__":
    print("Call:", black_scholes(S=100, K=100, r=0.05, sigma=0.20, T=1))
    print("Put: ", black_scholes(S=100, K=100, r=0.05, sigma=0.20, T=1, kind="put"))