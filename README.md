# counterfact

![License](https://img.shields.io/github/license/adamthuvesen/counterfact) ![Python](https://img.shields.io/badge/python-3.14%2B-blue)

**How many more tasks would your coding agent solve if it used a more capable model?**

`counterfact` is a Python library and command-line tool that uses agent traces to estimate how switching models, changing tools, or retrying after a failed test would affect your pass rate.

Each trace records what the agent did and whether it succeeded. When the logs support an estimate, it applies across runs. It can’t tell you whether a change would have fixed one particular failure.

## Why comparing pass rates can be misleading

In an [800-run experiment](bench/real/routed_trial/RESULTS.md), we tested Sonnet and Haiku on four coding tasks using the same harness. The harness runs the model and gives it access to tools.

In 398 runs, the harness assigned Sonnet more often on harder tasks. That made Sonnet’s advantage look smaller.

- **Raw pass rates.** Sonnet passed about **5 more times per 100 runs** than Haiku, but the models faced different mixes of tasks.
- **After adjustment.** Using the assignment probabilities logged by the harness, `counterfact` estimated **32 more passes per 100 runs** for Sonnet on the same mix of tasks.
- **Independent check.** In the other 402 runs, the harness assigned Sonnet or Haiku by a fair coin flip on every task. Sonnet averaged **25 more passes per 100 runs**.

Both estimates are uncertain and apply to these four tasks. The [full results](bench/real/routed_trial/RESULTS.md#results) include confidence intervals and pass counts by task.

## What do you need to record?

Log the model, the outcome, and **the probability that the harness would assign that model to the task**.

On the hardest task in the first group, the harness used an 85/15 split.

- For Sonnet runs, record `propensity = 0.85`.
- For Haiku runs, record `propensity = 0.15`.

These values must match the routing rule the harness used.

## How to read the result

- **`identified`** means you get an estimate and a 95% confidence interval. Here, the logs show that the harness randomized assignments and both models had a chance on every run.
- **`bounded`** means the logs don’t justify a single estimate. Sometimes you get a range of possible effects. For example, without the assignment probabilities, the 398 runs are consistent with both a gain and a loss.
- **`unidentified`** means you get neither an estimate nor a range. If every run used Haiku, for example, the tool can suggest collecting runs with Sonnet.

For rules like “retry whenever tests fail,” the logs must show that a retry was possible each time the rule called for one. `counterfact` uses only information from earlier steps to account for differences between runs.

## Try it locally

With Python 3.14+ and `uv`, run these commands from the repository root to analyze the 800 saved runs. No API keys or new model calls are needed.

```bash
uv sync --locked --extra dev --extra bench
uv run --locked python -m bench.real.analyze_routed_trial bench/real/routed_trial
```

Compare the raw pass-rate gap (`Naive`) with the adjusted estimate (`Engine (identified)`). An estimate of `+0.324` means an increase of 32.4 percentage points.

To compare an estimate with a known answer, run the [demo with simulated traces](docs/demo-excerpt.md).

```bash
uv run --locked counterfact demo --confound --synthetic-n 1000 --seed 42
```

The [usage guide](docs/usage.md#getting-traces-in) shows how to import or record traces with the Claude Agent SDK and OpenAI Agents SDK.

## Documentation

- [Technical report](docs/report.md): method, benchmark, results, and limits.
- [Usage](docs/usage.md): CLI reference, adapters, and core objects.
- [Architecture](docs/architecture.md): how the code is organized.
- [Invariants](docs/invariants.md): the guarantees every change must keep.
- [Migration](docs/migration.md): analysis snapshots, corpus recovery, and versioned exports.
- [Real-agent harness](bench/real/README.md): a budgeted coding-agent benchmark with its own randomized trial.
