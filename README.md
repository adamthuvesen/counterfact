# counterfact

![License](https://img.shields.io/github/license/adamthuvesen/counterfact) ![Python](https://img.shields.io/badge/python-3.14%2B-blue)

Would a more capable model raise an agent’s pass rate? Would retrying only after failed tests help?

`counterfact` estimates how a decision or policy changes the probability of success across LLM agent runs. It first checks whether the logs support a causal estimate. Selecting a decision in a failed run defines the comparison, but the logs can’t tell you whether that particular run would have passed.

## How routing can hide a model’s effect

In an [experiment with 800 coding-agent runs](bench/real/routed_trial/RESULTS.md), a router sent harder tasks to the more capable model more often. Across the 398 routed runs, its pass rate was just **5.3 percentage points** higher.

Using the logged assignment probabilities and augmented inverse probability weighting, `counterfact` estimated a **32.4-point** increase (95% CI 19.7 to 45.1). An independent randomized comparison on the same four tasks estimated **25.2 points** (95% CI 18.3 to 32.0).

Without the logged probabilities, the result changes from `identified` to `bounded`. The bounds span zero, so the routed traces alone no longer establish which model is better.

## What the logs support

For a single decision, the analysis assumes the logged probabilities reflect how the agent actually chose.

- **`identified`** requires logged randomization with positive probability for both options on every analyzed run. You get a doubly robust estimate and a 95% confidence interval.
- **`bounded`** gives no point estimate. When possible, it reports the range of effects consistent with the data. These bounds are distinct from a confidence interval.
- **`unidentified`** gives neither an estimate nor bounds. It suggests a next step, such as collecting runs with the missing option.

For a policy, the logs must show a positive probability for the prescribed action at each reachable decision it controls. Only earlier steps can supply adjustment variables.

## Try it locally

From a checkout with Python 3.14+ and `uv`, reproduce the comparison without API keys or new agent runs.

```bash
uv sync --locked --extra dev --extra bench
uv run --locked python -m bench.real.analyze_routed_trial bench/real/routed_trial
```

For a [synthetic example with a known effect](docs/demo-excerpt.md), run the CLI demo.

```bash
uv run --locked counterfact demo --confound --synthetic-n 1000 --seed 42
```

## Documentation

- [Technical report](docs/report.md): method, benchmark, results, and limits.
- [Usage](docs/usage.md): CLI reference, adapters, and core objects.
- [Architecture](docs/architecture.md): how the code is organized.
- [Invariants](docs/invariants.md): the guarantees every change must keep.
- [Migration](docs/migration.md): analysis snapshots, corpus recovery, and versioned exports.
- [Real-agent harness](bench/real/README.md): a budgeted coding-agent benchmark with its own randomized trial.
