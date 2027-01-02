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

### GitHub

Repository: https://github.com/shiwamdawani/option-pricer (commands are in the Git reference section)

## Day 4: Black-Scholes and testing

### Three things to keep apart

| | What it is | Its job |
|---|---|---|
| Geometric Brownian motion | A model | Describes how the share price moves |
| Monte Carlo | A method | Simulates many futures from the model and averages the payoffs |
| Black-Scholes | A formula | Works out the same average exactly |

### The formula

    Call = S * N(d1) - K * e^(-rT) * N(d2)
    Put  = K * e^(-rT) * N(-d2) - S * N(-d1)

    d1 = (ln(S / K) + (r + 0.5 * sigma^2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

- In words: what I expect to receive minus what I expect to pay, in today's money.
- N(x) is the chance that a standard normal number is below x. In Python: `norm.cdf(x)`.
- N(d2) is the chance the call pays out in the model (about 56% in my example).
- Volatility **is** an input (sigma). The answer is the same every time because there are no random numbers, not because volatility is ignored.

### My results (S = K = 100, r = 0.05, sigma = 0.20, T = 1)

| | Monte Carlo | Black-Scholes | Difference |
|---|---|---|---|
| Call | 10.4532 | 10.4506 | 0.0026 |
| Put | 5.5723 | 5.5735 | 0.0012 |

The match shows my **code** is right. It doesn't show that the **model** fits real markets, because both methods use the same assumptions.

### Testing

Run all tests with `python3 -m pytest`.

| Code | Meaning |
|---|---|
| `assert` | This must be true, or the test fails |
| `@pytest.mark.parametrize` | Repeats a test with different inputs |
| `pytest.approx` | Compares decimals, allowing tiny rounding differences |
| `pytest.raises(ValueError)` | Checks that bad input gives an error |

When I removed `- 0.5 * sigma**2` on purpose, the 6 comparison tests failed. The parity test still passed because it only uses `black_scholes.py`. A test only protects the code it runs.

## Day 5: How wrong is my answer?

### Standard error

    standard error = standard deviation of the discounted payoffs / sqrt(n)

- It measures how much my price would typically move if I ran it again with new random numbers.
- It comes from the simulation itself, so I don't need an exact answer to compare with.
- The error falls with the **square root** of n. 4 times as many simulations halves the error, and 100 times as many makes it 10 times smaller.

### 95% confidence interval

    price +/- 1.96 * standard error

If I repeated the whole simulation many times, about 95% of the ranges would contain the true price. About 5% would miss it, even when the code is right.

### My results (call, S = K = 100, r = 0.05, sigma = 0.20, T = 1, exact price 10.4506)

| Simulations | Price | Standard error | 95% range | Exact price inside? |
|---|---|---|---|---|
| 100 | 7.8258 | 1.0120 | 5.84 to 9.81 | No |
| 10,000 | 10.3452 | 0.1477 | 10.06 to 10.63 | Yes |
| 1,000,000 | 10.4532 | 0.0147 | 10.42 to 10.48 | Yes |

### My chart

![Monte Carlo price against number of simulations](convergence.png)

The shaded area gets narrower because the error shrinks, and the blue line gets closer to the true value.

### Useful to remember

- After changing code, run `python3 -m pytest` to check nothing broke.
- Python only reads **saved** files. A dot on the tab means unsaved changes.
- `python3 -m pytest`: here `-m` means "run this installed module". In `git commit -m`, it means "message".

## Git reference

Git saves versions of my code on my computer. GitHub stores a copy online.

**Every time I change something**

| Command | What it does |
|---|---|
| `git status` | Shows what has changed. Safe to run any time |
| `git add pricer.py` | Chooses a file to go in the next version |
| `git commit -m "Message"` | Saves a version on my computer, with a note |
| `git push` | Uploads my saved versions to GitHub |

**Looking back**

| Command | What it does |
|---|---|
| `git diff` | Shows the lines I changed but haven't added yet |
| `git log --oneline` | Lists my saved versions (press q to exit) |

**One-time setup**

| Command | What it does |
|---|---|
| `git config --global user.name "..."` | Sets the name on my commits |
| `git init` | Starts tracking a folder |
| `git branch -M main` | Names the main branch "main" |
| `git remote add origin <link>` | Links the folder to a GitHub repository |
| `git push -u origin main` | First upload. After this, `git push` is enough |

**Careful:** `git restore pricer.py` throws away unsaved-in-Git changes to that file. They can't be recovered with Git.

## Interview answers to practise

**What is Monte Carlo simulation?**
You simulate many random outcomes and average the results. By the law of large numbers, the average gets close to the true value as you add more trials.

**Why does higher volatility make an option more valuable?**
The payoff can't go below zero, but it can keep growing. A wider spread adds upside without adding downside.

**How did you model the share price?**
I used geometric Brownian motion. It takes today's price, the interest rate, volatility and time, and applies random percentage growth, so prices stay positive. Its main limitation is that it assumes constant volatility.

**What is put-call parity?**
Buying a call and selling a put at the same strike means you will definitely buy the share at that strike. So the difference in their prices is S - K * e^(-rT), which doesn't depend on volatility. I used it to check my pricer.

**How do you know your pricer is right?**
I compared it with the Black-Scholes formula, which gives the exact price under the same assumptions. I wrote automated tests for calls and puts at three strikes.

**If Black-Scholes is exact, why use Monte Carlo?**
For a European option, Black-Scholes is faster and exact, so I used it to check my code. Monte Carlo is useful for options without a simple formula, such as Asian options, because I only need to simulate the path and change the payoff.

**How accurate is your simulation?**
I report a 95% confidence interval with each price. With a million simulations the standard error is about 1.5 cents. The error falls with the square root of the number of simulations, so halving it takes four times as many.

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
- What is the difference between Brownian motion, Monte Carlo and Black-Scholes?
- Why does Black-Scholes give the same answer every time?
- What is a standard error?
- Why can a 95% confidence interval miss the true price?
