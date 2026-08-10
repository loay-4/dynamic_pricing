# Dynamic pricing under uncertain demand

Setting a price for a single product over a finite selling season, with limited
stock and demand that is price-sensitive, seasonal and noisy. The project compares
an operations-research baseline, a contextual bandit and PPO against an **exactly
computed optimal policy**, so that every reported number is a distance from a known
best rather than from another heuristic.

The environment implements the Gymnasium interface. The comparison runs from one
command and its figures regenerate from saved run data.

## The problem

Each period `t` the agent picks a price `p` from a discrete grid and observes
realised demand. Expected demand is constant-elasticity in price, modulated by a
seasonal factor:

```
lambda(p, t) = D0 * (p / p_ref)^(-e) * s(t),    s(t) = 1 + a * sin(2*pi*(t + phase)/T)
```

Realised demand is Poisson around that rate, itself perturbed by a mean-one
log-normal shock — Poisson for the integer, arrival-like nature of unit sales, the
log-normal for the overdispersion that real retail series show and a pure Poisson
model understates.

Stock is finite and is never replenished. Sales are `min(demand, stock)`, the reward
is `(p - c) * sales`, and unsold units at the end of the season are worth a salvage
value below cost. The objective is undiscounted total margin over the season.

**The inventory constraint is what makes this a sequential problem.** Without it,
the periods decouple: constant-elasticity demand with a margin objective has the
closed-form optimum `p* = c * e / (e - 1)`, independent of time and of demand level,
so the optimal policy is a constant price and there is nothing to learn. With finite
stock, a unit sold cheaply today is a unit unavailable during the mid-season demand
peak, and the price has to ration inventory over time.

This also gives two regimes worth having. `configs/env/unconstrained.yaml` removes
the stock limit, where the closed form above is the right answer and the test suite
checks the baselines against it. `configs/env/seasonal.yaml` is the constrained
problem, where the optimum has no closed form and is computed numerically.

## Results

Expected margin per season, computed exactly. Learners are trained over 6 seeds;
intervals are 95% Student-t across those runs. The oracles are deterministic, so
they have no interval.

| Method | Knows demand | Expected margin | % of optimal | Regret |
|---|---|---|---|---|
| Optimal (DP) | yes | 4481.8 | 100.0% | 0.0 |
| Static price (oracle) | yes | 4386.4 | 97.9% | 95.4 |
| **PPO** | **no** | **4359.4** [4324.4, 4394.4] | **97.3%** | **122.4** |
| Contextual bandit | no | 2425.1 [2142.8, 2707.4] | 54.1% | 2056.7 |
| Myopic (oracle) | yes | 2370.7 | 52.9% | 2111.1 |

![Regret against the optimum](results/seasonal_comparison/regret_curves.png)

![Expected margin by method](results/seasonal_comparison/method_comparison.png)

### PPO matches a model-based oracle without being given the model

PPO reaches 97.3% of optimal from interaction alone, closing 94.2% of the gap
between the myopic policy and the optimum. It lands statistically level with the
static oracle, which was handed the true demand parameters: the difference is −27.1
margin with p = 0.10 against the static value, and PPO's confidence interval spans
it. Learning the demand response from scratch costs approximately nothing here
relative to knowing it.

What PPO does *not* do is capture the remaining 2.1% that separates the best
constant price from the optimum. That is the part of the problem that requires
timing stock releases against the season, and it is where the interesting headroom
lies.

### The bandit plateaus at the myopic ceiling, by construction

The contextual bandit reaches 54.1%, statistically indistinguishable from the myopic
oracle at 52.9% (+54.4, p = 0.64). This is not a tuning failure. A bandit estimates
the immediate reward of each arm per context, so its optimum *is* the greedy policy,
however much data it collects. It sells out in 100% of seasons — the same failure
mode as myopic, reached from the opposite direction, with no demand model but the
same blindness to the future.

The comparison is worth having precisely for this: the bandit-to-PPO difference
(1934 margin, Cohen's d = 10.1, p < 0.0001) measures what temporal credit assignment
is worth on this problem, holding the "must learn demand from data" constraint fixed.

The bandit is also far less reliable across seeds — 11.1% relative standard deviation
against PPO's 0.76% — because its estimates for rarely-visited contexts stay noisy.

### The policy heatmap shows why PPO stops where it does

![Optimal and learned policy surfaces](results/seasonal_comparison/policy_heatmaps.png)

The optimal policy varies smoothly across the whole state space, from 10 when stock
is plentiful late to 40 when it is scarce early, and it is monotone in both
arguments: price falls as stock accumulates, and falls as the season runs out.

PPO learned something much flatter — essentially two price levels around 22 and 24,
with a mild increase around the mid-season peak. It behaves close to a constant
price, which is exactly consistent with scoring level with the static oracle.

The reason is visible once you ask which states are actually reachable. Starting
from full stock, a good policy only ever visits a narrow diagonal band of this
surface; "10% stock at period 0" never occurs, so no gradient ever arrives there.
PPO only needs to be right on the band it visits, and on that band a near-flat
policy is nearly optimal. The large uncoloured differences in the left panel are
mostly in states that do not matter for the value from a full-stock start — so the
figure overstates how wrong PPO is, while correctly showing that it did not learn
the stock-dependent structure.

### Behaviour

![Realised price paths](results/seasonal_comparison/price_paths.png)

| Method | Units sold | Leftover | Seasons ending in stockout |
|---|---|---|---|
| Optimal (DP) | 295.1 | 4.9 | 24% |
| Static (oracle) | 273.4 | 26.6 | 21% |
| PPO | 291.2 | 8.8 | 64% |
| Contextual bandit | 300.0 | 0.0 | 100% |
| Myopic (oracle) | 300.0 | 0.0 | 100% |

The greedy methods price at 15 while stock lasts, sell out around period 16, and
then charge nothing at all because there is nothing left to sell — the price spike
at the end of the myopic line is the average over the few seasons still holding
stock. The optimal policy starts near 23 and drifts up into the peak, ending with
almost everything sold and very little written off. PPO sits close to it but
stocks out more often, which is the price of not raising prices as stock thins.

## Methodology

**Policies are scored exactly, not by simulation.** The Markov state is the pair
`(period, remaining stock)`, and both coordinates are finite, so any policy —
tabular, bandit or neural — can be compiled into a lookup table and evaluated by
backward induction. The result is the policy's exact expected margin, with no Monte
Carlo error at all. This matters for the comparison: the differences between the
good methods here are on the order of 2% of margin, and simulation noise would
otherwise be the same size as the effect being measured. It also means the spread
reported across runs is attributable **entirely to training randomness**, which is
the quantity a reader should care about.

Simulation is still used, but for description rather than inference: stockout rates,
units sold, and realised price paths, where the point is the distribution of
outcomes rather than a mean.

**Regret** is defined as `V*(0, stock_0) - V_pi(0, stock_0)`: the optimal expected
season margin minus the policy's, both exact. The reference `V*` comes from backward
induction over the true model, so it is a genuine optimum and not a strong
heuristic. Regret is therefore zero only for the optimal policy, and is directly
readable as lost margin per season.

**Seeds and runs.** Everything descends from one `base_seed` in the experiment
config. Per-run seeds are derived by `SeedSequence` spawning rather than by
`base_seed + i`, since consecutive integers can produce correlated streams and the
statistics treat the runs as independent. Learners are trained over 6 independent
runs; confidence intervals are Student-t across those runs, which is the right unit
of analysis because episodes within a run share a trained policy.

**Oracles versus learners.** The myopic, static and DP policies are given the true
demand parameters. They are not competing methods — they are references that
separate two different sources of loss:

| Method | Knows demand model | Reasons about the future |
|---|---|---|
| Myopic | yes | no |
| Static | yes | no (one price all season) |
| DP | yes | yes — optimal |
| Contextual bandit | no | no |
| PPO | no | yes |

Reading the table down the rows isolates the cost of each missing capability. The
myopic-to-DP gap is the price of ignoring the future *given* a perfect demand model;
the bandit-to-PPO gap is the same thing for a method that has to learn demand too.

### Choosing the environment parameters

The first version of this environment was accidentally degenerate, and it is worth
recording how, because the failure is easy to miss. With a generous salvage value
the optimal strategy was to price high, sell about two thirds of the stock at a fat
margin and write off the rest. The inventory constraint never bound, so there was no
shadow price on stock, and the best constant price achieved the DP optimum **to the
decimal** — dynamic programming gained exactly nothing, and the entire comparison
would have been measuring nothing.

Exact policy evaluation is what exposed it: two methods agreeing to four significant
figures is not something simulation noise would have made visible.

Sweeping stock level, salvage value, demand noise and demand scale gives the
gradient one would expect analytically — the value of adapting price rises as stock
tightens, as noise grows, as salvage value falls, and as the scale of the problem
shrinks:

| Stock | Salvage | Noise | Adaptation gap |
|---|---|---|---|
| 500 | 2.5 | 0.25 | 1.30% |
| 500 | 0.0 | 0.25 | 2.21% |
| 500 | 0.0 | 0.40 | 2.55% |
| 800 | 2.5 | 0.25 | 0.43% |

The shipped configuration sits at a 2.13% adaptation gap. **That small number is the
correct answer, not a weak result.** Gallego and van Ryzin showed that fixed-price
policies are asymptotically optimal for this class of problem, with the gap
shrinking as the scale grows — which the sweep reproduces. A reader who expected
dynamic pricing to beat static pricing by 30% would be expecting something the
theory says should not happen.

It does have a consequence for the experimental design: an effect of 2% cannot be
established by comparing means by eye, which is why the exact evaluation and the
interval reporting are doing real work here rather than decorating the result.

**Significance.** Learners are compared with Welch's t-test — unpaired, because runs
of two different algorithms share only a seed index, which does not make them
comparable observations, and unequal-variance because a converged learner is far
more consistent across seeds than one still exploring. Effect size is reported as
Cohen's d alongside the p-value, since with 6 runs a p-value alone says little.

## Architecture

```mermaid
flowchart LR
    subgraph cfg[configs]
        A[env YAML] --> B[frozen dataclasses]
        A2[agent YAML] --> B
        A3[experiment YAML] --> B
    end

    subgraph train[training - batch, heavy]
        C[PricingEnv<br/>Gymnasium] --> D[agents<br/>myopic / static / DP<br/>bandit / PPO]
        D --> E[exact evaluation<br/>backward induction]
        E --> F[(results.json)]
        D --> G[(policy.json<br/>price table)]
    end

    subgraph serve[serving - online, light]
        G --> H[FastAPI<br/>POST /price]
    end

    F --> I[figures]
    B --> C
    B --> D
```

### Why training and serving are separated

The two halves have genuinely different resource and deployment profiles. Training
is a batch job: it wants PyTorch, several CPU cores, minutes of runtime, and it runs
on a schedule. Serving a price is a dictionary lookup that has to answer in
milliseconds, scale with request volume, and stay up.

Putting them in one service would force the online path to carry the training
stack's dependencies and memory footprint for no benefit, and would couple the
release cadence of a slow batch job to that of a latency-sensitive endpoint.

The split is made concrete by the **exported policy table** rather than merely
asserted. Because the state space is finite, a trained policy compiles into a JSON
table of price decisions (~79 KB for this configuration). The serving layer loads
that table and imports numpy, FastAPI and the standard library — no PyTorch, no
Stable-Baselines3, no simulator. This is visible in `pyproject.toml`, where the
`serve` extra genuinely does not include torch, and it applies uniformly to every
agent: DP, bandit and PPO all export the same artifact.

What this deliberately is *not*: a microservice landscape. One product, one
endpoint, one batch job, no message broker, no feature store. The table is a file,
not a database. For a single-product demo, anything more would be cost without
benefit — and the export step is only sound because the state space is small, which
is a property of this problem, not a general pattern.

## Project structure

```
├── configs/
│   ├── env/            seasonal (main), unconstrained (analytic validation)
│   ├── agent/          hyperparameters; `kind` selects the implementation
│   └── experiment/     default (6 runs), quick (pipeline check)
├── src/dynpricing/
│   ├── config.py       frozen dataclasses + strict YAML loader
│   ├── seeding.py      SeedSequence-based seed derivation
│   ├── cli.py          experiment / plots / export / calibrate / serve
│   ├── env/
│   │   ├── demand.py       demand model: sampler and exact pmf
│   │   ├── pricing_env.py  Gymnasium environment
│   │   ├── sales.py        precomputed sales tables shared by the planners
│   │   └── calibration.py  optional log-log fit to real data
│   ├── agents/
│   │   ├── base.py         Policy protocol, PolicyTable, table export
│   │   ├── baselines.py    myopic and static oracles
│   │   ├── dp.py           backward induction: solve and evaluate
│   │   ├── bandit.py       contextual bandit (UCB)
│   │   ├── ppo.py          Stable-Baselines3 wrapper
│   │   └── registry.py     name -> agent
│   ├── training/
│   │   └── experiment.py   multi-seed run loop, writes results.json
│   ├── evaluation/
│   │   ├── rollout.py      episode simulation
│   │   ├── stats.py        confidence intervals, Welch's t-test
│   │   └── plots.py        figures from saved results
│   └── serving/
│       └── app.py          FastAPI over an exported policy table
└── tests/
```

## Reproducing

```bash
python3 -m pip install -e ".[rl,serve,dev]"

make test                # unit and integration tests
make experiment          # full comparison, writes results and figures
make plots               # redraw figures from saved results.json
```

`make experiment` takes roughly ten minutes on a laptop CPU, most of it PPO across
six seeds. `make quick` runs the same pipeline with a reduced protocol in well under
a minute — useful for checking the plumbing, too few runs for conclusions.

Exact versions are pinned in `requirements.lock.txt`. Every result in this README
comes from `configs/experiment/default.yaml` with `base_seed: 20240501`.

Serving a trained policy:

```bash
python3 -m dynpricing.cli export --agent dp --out results/policy.json
python3 -m dynpricing.cli serve --policy results/policy.json

curl -X POST localhost:8000/price -H 'content-type: application/json' \
     -d '{"period": 0, "inventory": 300}'
# {"price":23.0,"period":0,"inventory":300,"policy":"dp"}
```

Fitting demand parameters to your own price/sales CSV:

```bash
python3 -m dynpricing.cli calibrate data/sales.csv
```

## Design decisions

| Decision | Choice | Trade-off accepted |
|---|---|---|
| Config system | Frozen dataclasses + strict YAML loader | Hydra gives composition and multirun for free, but adds a framework layer and rewrites the working directory. For a handful of configs, ~150 lines of loader buys typed access, validation at construction, and unknown keys as errors rather than silent defaults. |
| Action space | Discrete price grid | A continuous action would suit PPO better, but a grid keeps the DP reference tractable, matches how retailers actually price, and lets every method share one action space. Resolution is a config parameter. |
| Demand noise | Poisson plus log-normal shock | Two sources rather than one, which costs a Gauss-Hermite quadrature in the pmf. Pure Poisson would understate the dispersion real sales data shows. |
| Evaluation | Exact backward induction | Only possible because the state space is small; would not generalise to a high-dimensional problem. In exchange, evaluation noise is exactly zero. |
| Episode end | `terminated`, never `truncated` | The season ending is intrinsic to the MDP, not an external time limit. Marking it truncated would tell PPO to bootstrap a continuation value past the end of the season. |
| PPO discount | `gamma = 1.0` | The objective is undiscounted margin over a fixed horizon. Any discount would optimise a different problem than the baselines solve and make the regret comparison invalid. |
| Reward scaling | Divide by 100 in training only | A per-period margin in the hundreds lets PPO's value loss dominate its policy loss. Scaling is a numerical convenience and leaves the optimal policy unchanged. |
| Serving artifact | Exported price table, not a model checkpoint | Loses the ability to serve a policy over states the table does not cover. Buys an online path with no deep-learning dependencies. |
| Bandit context | Discretised `(period, stock bucket)` | Coarser than a learned representation, but keeps the method a genuine bandit and makes its structural limitation legible rather than hidden in a function approximator. |

## Limitations

- **Demand parameters are stationary and known to the oracles.** The interesting
  real-world case is a non-stationary elasticity, which would break the DP reference
  and require the belief state to be part of the problem.
- **No competitor prices, no cross-product effects, no reference-price effects.**
  Customers here have no memory of past prices; in reality a markdown changes what
  buyers consider expensive later.
- **The calibration path is implemented but not applied to a public dataset.** The
  fit is a log-log OLS, and observational pricing data is endogenous — prices
  respond to expected demand, so the estimate is biased towards zero. Doing this
  properly needs an instrument or deliberate price experimentation; the module says
  so in its docstring rather than presenting the fit as causal.
- **PPO is not tuned.** Hyperparameters are reasonable defaults, chosen once and
  left alone. Given the heatmap, the more promising change is not a hyperparameter
  sweep but randomising the initial inventory at reset, so that training visits the
  low-stock states where the optimal policy is most distinctive. That is the next
  thing I would try.
- **One environment configuration.** The conclusions are specific to this
  parameterisation. The parameter sweep above shows the direction of the
  sensitivities but is not a full study.
- **Six runs per learner.** Enough to separate the bandit from PPO by a mile, not
  enough to resolve the 27-margin difference between PPO and the static oracle;
  that comparison lands at p = 0.10 and should be read as "no detected difference"
  rather than as equivalence.
