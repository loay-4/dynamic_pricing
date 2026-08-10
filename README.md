# Dynamic pricing under uncertain demand

Setting a price for a single product over a finite selling season, with limited stock and demand that is price-sensitive, seasonal and noisy. The project compares an operations-research baseline, a contextual bandit and PPO against an exactly computed optimal policy, so that every reported number is a distance from a known best rather than from another heuristic.

The environment implements the Gymnasium interface. The comparison runs from one command and its figures regenerate from saved run data.

> **How to read this README.** The original project write-up assumed familiarity with the pricing model, with reinforcement-learning tooling, and with the statistics used to report results. This version keeps all of that but stops to define each moving part the first time it appears — the symbols in the demand model, the Gymnasium interface, seeds, confidence intervals, t-tests, regret, and the salvage value — so the document is self-contained. Defined terms are introduced in **bold** where they are first explained.

---

## The problem

Each period `t` the agent picks a price `p` from a discrete grid and observes realised demand. Expected demand is constant-elasticity in price, modulated by a seasonal factor:

```
lambda(p, t) = D0 * (p / p_ref)^(-e) * s(t)
s(t)        = 1 + a * sin(2*pi*(t + phase)/T)
```

Realised demand is Poisson around that rate, itself perturbed by a mean-one log-normal shock — Poisson for the integer, arrival-like nature of unit sales, the log-normal for the overdispersion that real retail series show and a pure Poisson model understates.

Stock is finite and is never replenished. Sales are `min(demand, stock)`, the reward is `(p - c) * sales`, and unsold units at the end of the season are worth a salvage value below cost. The objective is undiscounted total margin over the season.

### What the symbols mean

Before going further, here is every quantity in the model, in plain terms.

**`p` — the price.** This is the decision variable, the one thing the agent controls. Each period it chooses `p` from the discrete price grid. Everything else follows from that choice.

**`c` — the unit cost.** What one unit of the product costs you. It is fixed, not chosen. It appears in the margin `(p - c)` on every sale — sell above cost and you earn the difference — and it anchors the closed-form optimum below. The salvage value sits *below* `c`, which is what makes leftover stock a genuine loss.

**`lambda(p, t)` — the expected demand rate.** Not actual demand, but its mean: how many units you would sell on average at price `p` in period `t`. It is the bridge between the price you set and what actually sells. The name is conventional — `lambda` is the standard symbol for the rate of a Poisson distribution, which is exactly what it feeds. The formula has three parts:

- `D0` — the base demand level, a scale factor.
- `(p / p_ref)^(-e)` — the price response. `p_ref` is a reference price for normalisation, and the negative exponent means higher price drives demand down.
- `s(t)` — the seasonal factor, oscillating over time between roughly `1 - a` and `1 + a`, producing the mid-season peak.

Crucially, `lambda` is only the *mean*. Actual demand is drawn around it — Poisson for the integer count, then perturbed by the log-normal shock — so the same price in the same period does not sell the same amount twice.

**`e` — the price elasticity of demand.** This measures how strongly demand reacts to price, in percentage terms: by what percent quantity changes when price changes by one percent. Under the constant-elasticity form `(p/p_ref)^(-e)`, `e` *is* that percentage, and it stays constant across the whole price range (hence "constant elasticity"):

- `e = 1` → a 1% price rise cuts demand by 1%.
- `e = 2` → a 1% price rise cuts demand by 2% (elastic — customers react strongly).
- `e = 0.5` → a 1% price rise cuts demand by only 0.5% (inelastic).

`e` is quoted as a positive number; the minus sign in the exponent is what makes demand fall as price rises. For the problem to make sense you need `e > 1` (elastic demand), for the reason that becomes visible in `p*` next.

**`c(salvage)` — the salvage value.** What one *unit left unsold at the end of the season* is still worth. A finite selling window means leftover stock does not simply vanish — you recover something, the way March-leftover winter coats go to a clearance channel or a liquidator. The salvage value is that per-unit recovery, and the decisive feature is that it is **below cost `c`**: every unsold unit loses you money, which is precisely what creates the pressure to move inventory over the season rather than sit on it. It also plays a structural role in the solver — see the salvage-value section below.

### The closed-form optimum, and why elasticity must exceed one

Without the inventory constraint, the periods decouple and there is a closed-form best price:

```
p* = c * e / (e - 1)
```

This is the margin-maximising price when the periods are independent. You obtain it by differentiating the expected margin `(p - c) * lambda(p)` with respect to `p` and setting it to zero. Three things are worth reading off it.

The factor `e / (e - 1)` is a **markup on cost** — you do not price at `c`, but at a multiple of it. Larger elasticity means a *smaller* markup: `e = 2` gives `p* = 2c` (a 100% markup), `e = 3` gives `1.5c` (50%), `e = 5` gives `1.25c` (25%). That is intuitive — when customers react sharply to price, you cannot afford a fat markup or sales collapse; when they barely react, you can charge up.

This is also why `e > 1` is required. At `e = 1` the markup `e/(e-1)` blows up to infinity; at `e < 1` it turns negative — both nonsensical. Economically, inelastic demand (`e < 1`) means every price rise pays off, because quantity falls slower than price rises, so there is no finite optimum. Only elastic demand gives a genuine trade-off between high margin per unit and many units.

Finally, `p*` is **time- and demand-independent**: neither `t`, nor `D0`, nor `s(t)` appears in it. The seasonal factor and the demand level scale the *quantity* sold, but not the optimal *price*.

## Why this is a sequential problem at all

The inventory constraint is what makes this sequential. As `p*` shows, without it the periods decouple: constant-elasticity demand with a margin objective has that closed-form optimum, independent of time and of demand level, so the optimal policy is a constant price and there is nothing to learn.

With finite stock, a unit sold cheaply today is a unit unavailable during the mid-season demand peak, and the price has to ration inventory over time. A unit sold now costs not just `c` but the forgone chance to sell it later at the peak — that forgone chance is a *shadow price* on stock, and it is exactly what a myopic view misses.

This also gives two regimes worth having. `configs/env/unconstrained.yaml` removes the stock limit, where the closed form above is the right answer and the test suite checks the baselines against it. `configs/env/seasonal.yaml` is the constrained problem, where the optimum has no closed form and is computed numerically.

## The salvage value, and why it decides whether the problem is interesting

Because it is easy to underrate, the salvage value deserves its own note. It enters the reward only at the very end: `(p - c) * sales` covers sold units, and whatever remains when the season closes is booked at its (low) salvage value. In the dynamic-programming solver it is in fact the *starting point* — the backward recursion (explained under Methodology) begins at the season's end, where the value of any state is simply `remaining_stock * salvage`. That is the boundary condition everything else is built backwards from.

Its magnitude decides whether dynamic pricing has anything to do:

- A **generous** salvage value (near cost) means leftover stock barely hurts. The best play is to price high, sell part of the stock at a fat margin, and write off the rest calmly. The inventory constraint never binds, there is no shadow price on stock, and timing is worthless. This is exactly the "accidentally degenerate" first version described under *Choosing the environment parameters* — dynamic programming gained nothing over a constant price.
- A **low** salvage value (well below `c`) makes leftovers expensive. Now every unit matters and you want to sell nearly all of it, but at the best possible moment — and *that* is what makes timing, the real dynamic control, valuable.

The parameter sweep shows this directly: at salvage `2.5` the adaptation gap is 1.30%, and at salvage `0.0` (leftovers are a total loss) it rises to 2.21%. Lower salvage → more pressure on stock → more value in adapting the price over time.

## Results

Expected margin per season, computed exactly. Learners are trained over 6 seeds; intervals are 95% Student-t across those runs. The oracles are deterministic, so they have no interval.

| Method | Knows demand | Expected margin | % of optimal | Regret |
|---|---|---|---|---|
| Optimal (DP) | yes | 4481.8 | 100.0% | 0.0 |
| Static price (oracle) | yes | 4386.4 | 97.9% | 95.4 |
| PPO | no | 4359.4 [4324.4, 4394.4] | 97.3% | 122.4 |
| Contextual bandit | no | 2425.1 [2142.8, 2707.4] | 54.1% | 2056.7 |
| Myopic (oracle) | yes | 2370.7 | 52.9% | 2111.1 |

*Reading the numbers.* The bracketed pairs are 95% confidence intervals and the last column is regret — both are defined in full under Methodology, but in short: the interval is the range the true mean plausibly occupies given only six runs, and regret is how much margin the method leaves on the table versus the exact optimum.

### PPO matches a model-based oracle without being given the model

PPO reaches 97.3% of optimal from interaction alone, closing 94.2% of the gap between the myopic policy and the optimum. It lands statistically level with the static oracle, which was handed the true demand parameters: the difference is −27.1 margin with `p = 0.10` against the static value, and PPO's confidence interval spans it. Learning the demand response from scratch costs approximately nothing here relative to knowing it.

What PPO does not do is capture the remaining 2.1% that separates the best constant price from the optimum. That is the part of the problem that requires timing stock releases against the season, and it is where the interesting headroom lies.

### The bandit plateaus at the myopic ceiling, by construction

The contextual bandit reaches 54.1%, statistically indistinguishable from the myopic oracle at 52.9% (+54.4, `p = 0.64`). This is not a tuning failure. A bandit estimates the immediate reward of each arm per context, so its optimum is the greedy policy, however much data it collects. It sells out in 100% of seasons — the same failure mode as myopic, reached from the opposite direction, with no demand model but the same blindness to the future.

The comparison is worth having precisely for this: the bandit-to-PPO difference (1934 margin, Cohen's d = 10.1, `p < 0.0001`) measures what temporal credit assignment is worth on this problem, holding the "must learn demand from data" constraint fixed.

The bandit is also far less reliable across seeds — 11.1% relative standard deviation against PPO's 0.76% — because its estimates for rarely-visited contexts stay noisy. That unreliability is exactly what the wide confidence interval in the results table reflects.

### The policy heatmap shows why PPO stops where it does

The optimal policy varies smoothly across the whole state space, from 10 when stock is plentiful late to 40 when it is scarce early, and it is monotone in both arguments: price falls as stock accumulates, and falls as the season runs out.

PPO learned something much flatter — essentially two price levels around 22 and 24, with a mild increase around the mid-season peak. It behaves close to a constant price, which is exactly consistent with scoring level with the static oracle.

The reason is visible once you ask which states are actually reachable. Starting from full stock, a good policy only ever visits a narrow diagonal band of this surface; "10% stock at period 0" never occurs, so no gradient ever arrives there. PPO only needs to be right on the band it visits, and on that band a near-flat policy is nearly optimal. The large uncoloured differences in the left panel are mostly in states that do not matter for the value from a full-stock start — so the figure overstates how wrong PPO is, while correctly showing that it did not learn the stock-dependent structure.

## Behaviour

| Method | Units sold | Leftover | Seasons ending in stockout |
|---|---|---|---|
| Optimal (DP) | 295.1 | 4.9 | 24% |
| Static (oracle) | 273.4 | 26.6 | 21% |
| PPO | 291.2 | 8.8 | 64% |
| Contextual bandit | 300.0 | 0.0 | 100% |
| Myopic (oracle) | 300.0 | 0.0 | 100% |

The greedy methods price at 15 while stock lasts, sell out around period 16, and then charge nothing at all because there is nothing left to sell — the price spike at the end of the myopic line is the average over the few seasons still holding stock. The optimal policy starts near 23 and drifts up into the peak, ending with almost everything sold and very little written off. PPO sits close to it but stocks out more often, which is the price of not raising prices as stock thins.

## The Gymnasium interface

The environment "implements the Gymnasium interface," and it is worth spelling out what that means, because it is why the off-the-shelf learners can plug in unchanged.

**Gymnasium** is a Python library that defines a *standard contract* for how a reinforcement-learning agent talks to an environment. If your environment honours the contract, any standard agent — PPO, a bandit, anything — can drive it without modification. It is a power-socket standard: any conforming plug fits. At its core the contract is two methods:

- **`reset()`** starts a new episode — here, a new season — and returns the initial state: period 0, full stock.
- **`step(action)`** takes the agent's action (a price), advances one period, and returns four things: the **observation** (the new state, e.g. period 1 with 287 units left), the **reward** (that period's margin, `(p - c) * units_sold`), **terminated** (is the episode intrinsically over — season finished?), and **truncated** (was it cut off externally — deliberately never used here).

A run is just a loop over `step`:

```python
state = env.reset()                              # (period 0, stock 300)
state, reward, term, trunc = env.step(price=23)  # (period 1, stock 287), reward 184, False, False
state, reward, term, trunc = env.step(price=24)  # (period 2, stock 275), reward 228, False, False
# ... until term is True at the season's end
```

The agent does nothing but call `step`, collect rewards, and learn. Because the interface is standardised, the PPO algorithm neither knows nor cares that this is about prices and inventory — it sees only states, actions and rewards. That is the whole point of conforming to the contract: the finished, general-purpose agents dock straight in.

Two design choices in the write-up are choices about this contract. The season ends via `terminated`, never `truncated`, because the season ending is intrinsic to the problem rather than an external time limit — marking it truncated would tell PPO to bootstrap a continuation value past the end of the season. And the discount is `gamma = 1.0`, because the objective is undiscounted margin over a fixed horizon.

## Methodology

### Exact evaluation instead of simulation

Policies are scored exactly, not by simulation. The Markov state is the pair `(period, remaining stock)`, and both coordinates are finite, so any policy — tabular, bandit or neural — can be compiled into a lookup table and evaluated by **backward induction**. Because that mechanism is the backbone of the whole project, here it is in full:

- **At the season's end** (final period): for every possible remaining stock, the value is known outright — it is just the salvage value of the leftover units. Nothing to decide.
- **One period earlier**: for each state `(T-1, stock)`, try *every* price on the grid and compute the expected immediate margin this period *plus* the already-known value of the state you land in afterwards, averaged over all possible sales quantities. Keep the price that maximises this sum, and store both the value and the price.
- **Work backwards** like this to period 0.

At the end you have, for every state, the optimal price and the exact expected value. Because you work backwards, the "future value" is always already computed when you need it — that is the Bellman principle. This DP policy is by construction the best possible; its regret is zero, and every other number is measured as a distance from it.

The result is the policy's exact expected margin, with **no Monte Carlo error at all**. This matters for the comparison: the differences between the good methods here are on the order of 2% of margin, and simulation noise would otherwise be the same size as the effect being measured. It also means the spread reported across runs is attributable entirely to training randomness, which is the quantity a reader should care about.

Simulation is still used, but for description rather than inference: stockout rates, units sold, and realised price paths, where the point is the distribution of outcomes rather than a mean.

### Regret

**Regret** is defined as

```
V*(0, stock_0) - V_pi(0, stock_0)
```

the optimal expected season margin minus the policy's, both exact. In words, it is how much margin a policy leaves on the table versus behaving optimally. The reference `V*` comes from backward induction over the true model, so it is a genuine optimum and not a strong heuristic. Worked against the results table (optimum 4481.8): DP scores `4481.8 - 4481.8 = 0` (a policy cannot regret against itself), PPO `4481.8 - 4359.4 = 122.4` (about 122 margin forgone per season), the bandit `4481.8 - 2425.1 = 2056.7` (nearly half the achievable margin gone). Regret is therefore zero only for the optimal policy, and is directly readable as lost margin per season.

The distinction from most RL comparisons matters here: they measure distance to *another method*, where you never learn whether both are bad. Because `V*` is an exactly computed optimum, every regret number is a true distance from the best behaviour that exists — "PPO leaves 122" means literally that no policy is even one unit better than 122 above PPO.

### Seeds

A **seed** is the starting number of a pseudo-random generator. Computers produce not true randomness but a deterministic sequence that *looks* random; the seed fixes where that sequence begins, so the same seed reproduces the same "random" stream exactly.

This is load-bearing here because demand is noisy. Train PPO once and you get one particular stream of demands and land at, say, margin 4359. Train again with a different seed and the stream differs, training goes slightly differently, and you land at 4348 — neither is "the" answer. So the project trains **6 independent runs with 6 different seeds**: the point is not a single number but the *spread* over different random unfoldings. A result that only works for one lucky seed is worthless, and multiple seeds expose it.

One refinement: everything descends from one `base_seed`, but per-run seeds are derived by **`SeedSequence` spawning** rather than by `base_seed + i`. Consecutive integer seeds can produce *correlated* streams — the runs would then be secretly similar instead of independent — and the statistics below assume independence. `SeedSequence` scatters the starting points cleanly so the six runs are genuinely independent samples.

### Confidence intervals

Six runs give six margins, for example `4358, 4362, 4355, 4364, 4351, 4366`, averaging 4359.4. But that is only the average of *these* six; another six would average slightly differently. A single mean hides how sure you are.

A **confidence interval** makes that uncertainty explicit. The results table reports PPO as **4359.4 [4324.4, 4394.4]** — the bracket is the 95% interval. Read it, loosely but usefully, as: the true mean plausibly lies somewhere in this range, and the procedure that produced the interval captures the true value 95% of the time. Two things set its width: how tightly the runs cluster (tight → narrow), and how many runs there are (more → narrower).

This is what the PPO-versus-bandit contrast is really about. PPO's relative spread is 0.76%, giving a narrow interval and high reliability. The bandit's is **2425.1 [2142.8, 2707.4]** — a huge interval, 11.1% relative spread — so it is not merely worse on average but *unreliable*: depending on the seed you get very different outcomes, because its estimates for rarely-visited contexts stay noisy. The **Student-t** label is just the formula for computing an honest interval from so few points; the t-distribution widens the interval slightly to account for the small sample.

### t-tests

A **t-test** answers: is an observed difference real, or could it be chance? PPO scores 4359.4 and the static oracle 4386.4, a gap of 27.1 favouring static — but both methods vary across their runs, so perhaps that 27.1 is just an artefact of these particular seeds. The t-test computes how likely a gap of at least 27.1 would be *if the two methods were truly equal*; that likelihood is the **p-value**.

- PPO vs static: **`p = 0.10`**. Even if they were equally good, you would see a gap this large about 10% of the time by chance alone — not convincing (the usual bar is `p < 0.05`). Hence the honest phrasing "no detected difference," which is *not* a claim that they are equal, only that a difference cannot be shown.
- Bandit vs PPO: **`p < 0.0001`**. The 1934-margin gap is so large and so consistent across seeds that it is essentially impossible by chance — a real difference beyond doubt.

Two refinements the project uses. **Welch's t-test** (unequal variance) does not assume the two methods scatter equally — essential when PPO (0.76%) and the bandit (11.1%) differ so much in spread — and it is unpaired, because two algorithms sharing only a seed index are not comparable observations. **Cohen's d** is reported alongside the p-value: the p-value says only "real or not," while d says *how large* the effect is in units of spread. Bandit vs PPO gives **d = 10.1**, an enormous effect (anything above 0.8 is already "large") — the two clouds of results barely overlap. The reason tests are needed at all, rather than eyeballing means, is that the interesting differences are ~2% of margin, where you cannot judge by eye whether a gap is real.

### Oracles versus learners

The myopic, static and DP policies are given the true demand parameters. They are not competing methods — they are references that separate two different sources of loss:

| Method | Knows demand model | Reasons about the future |
|---|---|---|
| Myopic | yes | no |
| Static | yes | no (one price all season) |
| DP | yes | yes — optimal |
| Contextual bandit | no | no |
| PPO | no | yes |

Reading the table down the rows isolates the cost of each missing capability. The myopic-to-DP gap is the price of ignoring the future given a perfect demand model; the bandit-to-PPO gap is the same thing for a method that has to learn demand too.

## The algorithms, one by one

Gathering the above into a single pass, here is what each method actually does. It helps to split them into the **oracles**, which are handed the true model, and the **learners**, which must discover it.

**Myopic (oracle).** Knows the demand model but reasons only one period ahead: each period it picks the price maximising *this period's* expected margin, ignoring that a unit sold now is gone later. It prices cheap, sells out around period 16, and can capture nothing in the mid-season peak — 52.9% of optimal. It demonstrates that even with a perfect model, short-sightedness alone costs nearly half the margin.

**Static (oracle).** Allowed a *single* price for the whole season, but knowing the model it computes the best such constant price. It never adapts, yet reaches 97.9% — the project's central surprise, and the real bar the learners must clear. The reason is the Gallego–van Ryzin result that fixed-price policies are asymptotically optimal for this problem class.

**DP (oracle) — the optimal policy.** The exact optimum, via the backward induction described under Methodology. It prices the shadow value of stock into every decision, which is exactly what myopic misses; its regret is zero by construction.

**Contextual bandit (UCB) — a learner.** From the multi-armed-bandit setting: several levers (the prices), each returning a random reward, and you want to find the best by clever trial. "Contextual" means the best lever may depend on context — here the discretised `(period, stock bucket)`. It estimates the average *immediate* reward for each context-price pair and favours the highest estimate; **UCB** (Upper Confidence Bound) is the exploration rule, adding a bonus to prices tried rarely in a given context so uncertain options get probed rather than prematurely abandoned. Its built-in limit is decisive: a bandit only ever optimises immediate reward, with no notion that today's action shapes tomorrow's state, so however much data it gathers its optimum is the greedy policy — the same short-sightedness as myopic, but with demand estimated rather than given. Hence 54.1% and a 100% sell-out rate. This is not a bug; it is in the comparison precisely to make that ceiling legible.

**PPO (Proximal Policy Optimization) — a learner.** A modern reinforcement-learning method (via Stable-Baselines3). Unlike the bandit, it optimises the *total future margin* from the current state, so it can learn that a higher price today — fewer immediate sales — pays off by saving stock for the peak. That is **temporal credit assignment**: attributing a later gain to the right earlier decision. Mechanically, a neural network represents a policy (probabilities over prices per state); PPO plays many episodes, estimates for each action whether it did better or worse than expected (the "advantage"), and nudges the policy toward the better-than-expected actions. "Proximal" means each update is capped so the policy cannot lurch, which keeps training stable. It reaches 97.3%, level with the static oracle, having learned demand from scratch — but misses the last ~2% of fine, stock-dependent control, for the reachability reason the heatmap section explains: the states where that control matters are never visited from a full-stock start, so no learning signal ever arrives there.

The systematic contrast is the point. Two axes — *knows the model?* (oracles yes, learners no) and *reasons about the future?* (myopic/static/bandit no, DP/PPO yes). The myopic→DP gap is the value of foresight *given* the model; the bandit→PPO gap (≈1934 margin) is the same value for methods that must also learn demand, and it is the quantity the study is built to isolate.

## Choosing the environment parameters

The first version of this environment was accidentally degenerate, and it is worth recording how, because the failure is easy to miss. With a generous salvage value the optimal strategy was to price high, sell about two thirds of the stock at a fat margin and write off the rest. The inventory constraint never bound, so there was no shadow price on stock, and the best constant price achieved the DP optimum to the decimal — dynamic programming gained exactly nothing, and the entire comparison would have been measuring nothing.

Exact policy evaluation is what exposed it: two methods agreeing to four significant figures is not something simulation noise would have made visible.

Sweeping stock level, salvage value, demand noise and demand scale gives the gradient one would expect analytically — the value of adapting price rises as stock tightens, as noise grows, as salvage value falls, and as the scale of the problem shrinks:

| Stock | Salvage | Noise | Adaptation gap |
|---|---|---|---|
| 500 | 2.5 | 0.25 | 1.30% |
| 500 | 0.0 | 0.25 | 2.21% |
| 500 | 0.0 | 0.40 | 2.55% |
| 800 | 2.5 | 0.25 | 0.43% |

The shipped configuration sits at a 2.13% adaptation gap. That small number is the correct answer, not a weak result. Gallego and van Ryzin showed that fixed-price policies are asymptotically optimal for this class of problem, with the gap shrinking as the scale grows — which the sweep reproduces. A reader who expected dynamic pricing to beat static pricing by 30% would be expecting something the theory says should not happen.

It does have a consequence for the experimental design: an effect of 2% cannot be established by comparing means by eye, which is why the exact evaluation and the interval reporting are doing real work here rather than decorating the result.

## Architecture

### Why training and serving are separated

The two halves have genuinely different resource and deployment profiles. Training is a batch job: it wants PyTorch, several CPU cores, minutes of runtime, and it runs on a schedule. Serving a price is a dictionary lookup that has to answer in milliseconds, scale with request volume, and stay up.

Putting them in one service would force the online path to carry the training stack's dependencies and memory footprint for no benefit, and would couple the release cadence of a slow batch job to that of a latency-sensitive endpoint.

The split is made concrete by the exported policy table rather than merely asserted. Because the state space is finite, a trained policy compiles into a JSON table of price decisions (~79 KB for this configuration). The serving layer loads that table and imports numpy, FastAPI and the standard library — no PyTorch, no Stable-Baselines3, no simulator. This is visible in `pyproject.toml`, where the serve extra genuinely does not include torch, and it applies uniformly to every agent: DP, bandit and PPO all export the same artifact.

What this deliberately is not: a microservice landscape. One product, one endpoint, one batch job, no message broker, no feature store. The table is a file, not a database. For a single-product demo, anything more would be cost without benefit — and the export step is only sound because the state space is small, which is a property of this problem, not a general pattern.

### Project structure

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

`make experiment` takes roughly ten minutes on a laptop CPU, most of it PPO across six seeds. `make quick` runs the same pipeline with a reduced protocol in well under a minute — useful for checking the plumbing, too few runs for conclusions.

Exact versions are pinned in `requirements.lock.txt`. Every result in this README comes from `configs/experiment/default.yaml` with `base_seed: 20240501`.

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
| Episode end | terminated, never truncated | The season ending is intrinsic to the MDP, not an external time limit. Marking it truncated would tell PPO to bootstrap a continuation value past the end of the season. |
| PPO discount | gamma = 1.0 | The objective is undiscounted margin over a fixed horizon. Any discount would optimise a different problem than the baselines solve and make the regret comparison invalid. |
| Reward scaling | Divide by 100 in training only | A per-period margin in the hundreds lets PPO's value loss dominate its policy loss. Scaling is a numerical convenience and leaves the optimal policy unchanged. |
| Serving artifact | Exported price table, not a model checkpoint | Loses the ability to serve a policy over states the table does not cover. Buys an online path with no deep-learning dependencies. |
| Bandit context | Discretised (period, stock bucket) | Coarser than a learned representation, but keeps the method a genuine bandit and makes its structural limitation legible rather than hidden in a function approximator. |

## Limitations

- Demand parameters are stationary and known to the oracles. The interesting real-world case is a non-stationary elasticity, which would break the DP reference and require the belief state to be part of the problem.
- No competitor prices, no cross-product effects, no reference-price effects. Customers here have no memory of past prices; in reality a markdown changes what buyers consider expensive later.
- The calibration path is implemented but not applied to a public dataset. The fit is a log-log OLS, and observational pricing data is endogenous — prices respond to expected demand, so the estimate is biased towards zero. Doing this properly needs an instrument or deliberate price experimentation; the module says so in its docstring rather than presenting the fit as causal.
- PPO is not tuned. Hyperparameters are reasonable defaults, chosen once and left alone. Given the heatmap, the more promising change is not a hyperparameter sweep but randomising the initial inventory at reset, so that training visits the low-stock states where the optimal policy is most distinctive. That is the next thing I would try.
- One environment configuration. The conclusions are specific to this parameterisation. The parameter sweep above shows the direction of the sensitivities but is not a full study.
- Six runs per learner. Enough to separate the bandit from PPO by a mile, not enough to resolve the 27-margin difference between PPO and the static oracle; that comparison lands at `p = 0.10` and should be read as "no detected difference" rather than as equivalence.

## The one thing that makes this repo distinctive

Almost every RL comparison measures distance to another heuristic. This one measures distance to an exactly computed optimum — every number is true regret, not a relative comparison. And it is honest enough to document the case where the optimum was *trivial* and the whole study nearly measured nothing.
