# Monte Carlo Option Pricer: My Notes

**The project in one sentence:** my program works out the fair price of an option by simulating a million possible future share prices and averaging what the option would pay.

## Day 1: Options and Monte Carlo

### Calls and puts

| | Call | Put |
|---|---|---|
| Right to | Buy at the strike | Sell at the strike |
| Gains when the price | Rises | Falls |
| Payoff | max(S - K, 0) | max(K - S, 0) |
| Share ends at $130, strike $100 | $30 | $0 |
| Share ends at $70, strike $100 | $0 | $30 |
| Most the buyer can lose | The fee | The fee |

- A call is like reserving a price. A put is like insurance.
- Memory trick: **call** it towards you (buy), **put** it away from you (sell).
- In the payoff formulas, S means the share price at the end.

### Three prices to keep apart

| Price | What it is | In my code |
|---|---|---|
| Strike price | The fixed price written into the deal | `K` |
| Market price | What the share is worth at the end | `final_price` |
| Option price | The fee paid today for the deal | `price` |

### Payoff and profit

- Payoff = what the option pays at the end.
- Profit = payoff - fee (ignoring interest on the fee).
- Example: a call with strike $100 costs $10.45, so the share must end above $110.45 to make a profit.

### In, at and out of the money (for a call)

- In the money: share price above the strike.
- At the money: share price about equal to the strike.
- Out of the money: share price below the strike.

### Monte Carlo pricing

1. Simulate many possible final prices.
2. Work out the payoff for each one.
3. Take the average.
4. Discount it to today by multiplying by e^(-rT), because money later is worth less than money now.

**Why it works:** the law of large numbers. The average of many independent random trials gets close to the true average. More simulations means less disagreement between runs.

## Day 2: How stock prices move

### Why not just use rng.normal(105, 20)?

- It allows negative prices, which are impossible for a share.
- It moves the price by dollar amounts, but shares move in percentages.

### The formula: geometric Brownian motion (GBM)

    final price = S * e^((r - 0.5 * sigma^2) * T + sigma * sqrt(T) * Z)

| Symbol | Meaning |
|---|---|
| S | Share price today |
| r | Interest rate per year |
| sigma | Volatility per year (how uncertain the price is) |
| T | Time in years |
| Z | Random luck: normal distribution, mean 0, standard deviation 1 |

The strike K is not in this formula. It only affects the payoff.

### Drift and shock

- **Drift** = (r - 0.5 * sigma^2) * T. Steady growth, the same in every simulated future.
- **Shock** = sigma * sqrt(T) * Z. Random luck, different in every simulated future.
- Picture walking a dog: the steady walk is the drift, and the dog darting about is the shock.

### Why each part is there

- **e^(...)** keeps the price positive and makes moves work as percentages.
- **sqrt(T)**: variances add over time, so the standard deviation grows with the square root of time. Four years is twice as uncertain as one.
- **-0.5 * sigma^2** cancels the upward push that random shocks give the average. This keeps the average final price at S * e^(rT).
- **Growing at r**, not my own forecast: the option's risk can be hedged by trading the share, so its fair price doesn't depend on anyone's view. This is called risk-neutral pricing.

### Derivation (for reference, no need to memorise)

1. Steady compounding gives S * e^(rT).
2. Many small independent random growths add up to something approximately normal (central limit theorem), with standard deviation sigma * sqrt(T).
3. The average of e^(aZ) is e^(a^2 / 2). With a = sigma * sqrt(T), the average is pushed up by e^(0.5 * sigma^2 * T), so we subtract 0.5 * sigma^2 * T in the exponent.

### What changes the price of a call?

Starting point: S = 100, K = 100, r = 0.05, sigma = 0.20, T = 1. Price is about 10.45.

| Change | New price | Why |
|---|---|---|
| K from 100 to 120 | about 3.25 | Fewer futures pay out, and they pay less |
| sigma from 0.20 to 0.40 | about 18.02 | More upside, while the payoff still can't go below 0 |
| T from 1 to 2 | about 16.13 | More growth and more uncertainty, which outweigh the extra discounting |

These sensitivities are called the Greeks. Volatility is vega, and time is theta.

### Weaknesses of the model

- It assumes volatility is constant.
- It assumes prices never jump suddenly.

Real markets break both. GBM is a standard starting point, not a law of nature.

### Where it comes from

GBM for share prices was popularised by Paul Samuelson in the 1960s, and it is the price model behind the Black-Scholes formula (1973). Textbook: John Hull, *Options, Futures, and Other Derivatives*.

### My code so far (day02.py)

```python
import numpy as np

rng = np.random.default_rng(42)
S, r, sigma, T = 100, 0.05, 0.20, 1
K = 100   # strike price

# Simulate final share prices (geometric Brownian motion)
Z = rng.standard_normal(1_000_000)
drift = (r - 0.5 * sigma**2) * T
shock = sigma * np.sqrt(T) * Z
final_price = S * np.exp(drift + shock)

# Price the call option
payoff = np.maximum(final_price - K, 0)
price = np.exp(-r * T) * payoff.mean()
print(price)
```

### Python reference

| Code | Meaning |
|---|---|
| `np.random.default_rng(42)` | NumPy's standard random number generator. 42 is the seed, which makes results repeatable |
| `rng.normal(105, 20, size=n)` | n random numbers with mean 105 and standard deviation 20 |
| `rng.standard_normal(n)` | n random numbers with mean 0 and standard deviation 1 |
| `np.maximum(x, 0)` | Replaces negative values with 0 |
| `(final_price > K).mean()` | Fraction of futures where the call pays out |

## Day 3: Building the pricer

### Functions

A function takes inputs and returns an answer, so I can price any option without editing the code.

| Function | What it does |
|---|---|
| `simulate_final_prices(S, r, sigma, T)` | Simulates a million final share prices |
| `price_option(S, K, r, sigma, T, kind)` | Works out the payoffs, averages them and discounts |

| Code | Meaning |
|---|---|
| `def` | Defines a function |
| `kind="call"` | A default value, used if I don't give one |
| `return` | Hands back the answer |
| `raise ValueError(...)` | Stops with a clear message if the input is wrong |
| `if __name__ == "__main__":` | Runs only when I run this file directly, not when another file imports it |
| `f"{call:.2f}"` | Prints a value to 2 decimal places |

**European option:** can only be used on the final date.

### Why do calls and puts have different prices?

The simulated share prices are the same, but the payoffs are opposite. A call pays when the share ends above the strike, and a put pays when it ends below.

With S = K = 100, the call is worth more because the share grows on average at the interest rate. If r = 0, both are worth about 7.97.

### Changing the strike (S = 100, r = 0.05, sigma = 0.20, T = 1)

| Strike | Call | Put | Call - put |
|---|---|---|---|
| 80 | 24.60 | 0.69 | 23.91 |
| 100 | 10.45 | 5.57 | 4.88 |
| 120 | 3.25 | 17.39 | -14.14 |

A higher strike makes a call cheaper (I pay more) and a put more expensive (I receive more).

### Put-call parity

    call - put = S - K * e^(-rT)

- Buying a call and selling a put at the same strike means I will buy the share at K, whether it ends above or below.
- The outcome is certain, so volatility doesn't affect the difference.
- It is a useful check: if the two sides don't match, something is wrong with the code. A simulation matches closely, not exactly.

### Git and GitHub

Repository: https://github.com/shiwamdawani/option-pricer

    git add pricer.py notes.md
    git commit -m "Describe what changed"
    git push

`add` chooses the files, `commit` saves a version, and `push` uploads it.

## Interview answers to practise

**What is Monte Carlo simulation?**
You simulate many random outcomes and average the results. By the law of large numbers, the average gets close to the true value as you add more trials.

**Why does higher volatility make an option more valuable?**
The payoff can't go below zero, but it can keep growing. A wider spread adds upside without adding downside.

**How did you model the share price?**
I used geometric Brownian motion. It takes today's price, the interest rate, volatility and time, and applies random percentage growth, so prices stay positive. Its main limitation is that it assumes constant volatility.

**What is put-call parity?**
Buying a call and selling a put at the same strike means you will definitely buy the share at that strike. So the difference in their prices is S - K * e^(-rT), which doesn't depend on volatility. I used it to check my pricer.

## In my own words

Fill these in without looking at the notes above.

- What is the difference between a call and a put?
- What is the strike price?
- What does my code calculate?
- Why does Monte Carlo work?
- What are drift and shock?
- Why do we subtract 0.5 * sigma^2?
- What is wrong with this model?
- Why do a call and a put have different prices?
- Why doesn't volatility affect call - put?
