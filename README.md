# counterfact

![License](https://img.shields.io/github/license/adamthuvesen/counterfact) ![Python](https://img.shields.io/badge/python-3.14%2B-blue)

**How many more tasks would your coding agent solve if it used a more capable model?**

`counterfact` is a Python library and command-line tool for estimating how a change to an agent would affect its chances of success. It works with traces you’ve already collected. Each trace records what the agent did during one run and whether it succeeded.

You can ask about a model switch, a different tool, or a rule like “retry after a failed test.” If the traces contain enough information, you get an estimate of how the pass rate would change across many runs. It can’t tell you whether switching models would have fixed one particular failure.

## Why comparing pass rates can be misleading

In an [800-run experiment](bench/real/routed_trial/RESULTS.md), we tested two versions of a coding agent on four tasks. Both used the same harness, the software that runs the model and gives it access to tools. The harness assigned either Sonnet or Haiku to each run.

In one group of 398 runs, the harness assigned Sonnet more often on harder tasks. That made Sonnet’s advantage look smaller.

How much more often did Sonnet pass?

- **Raw pass rates.** Sonnet passed about **5 more times per 100 runs** than Haiku, but the models faced different mixes of tasks.
- **After adjustment.** `counterfact` used the probabilities recorded by the harness to estimate how they’d do on the same mix of tasks. It estimated **32 more passes per 100 runs** for Sonnet.
- **Independent check.** In the other 402 runs, the harness assigned each model with equal probability on every task. Sonnet averaged **25 more passes per 100 runs**.

Both estimates are uncertain and apply to these four tasks. The [full results](bench/real/routed_trial/RESULTS.md#results) include confidence intervals and pass counts by task.

## What do you need to record?

For each run, log which model the harness used, whether the task passed, and **the probability of assigning that model to that task**.

For example, on the hardest task in the first group, the harness randomly assigned Sonnet with an 85% chance and Haiku with a 15% chance.

- If the run used Sonnet, record `propensity = 0.85`.
- If the run used Haiku, record `propensity = 0.15`.

The analysis assumes that `propensity` matches the routing rule the harness actually used. It describes the chance of getting the task. Whether the model passed is a separate observation.

Without those probabilities, the pass counts stay the same, but `counterfact` can no longer tell from those 398 runs which model would do better on the same mix of tasks.

## How to read the result

For each comparison, `counterfact` checks what the traces can tell you. Look for one of three labels.

- **`identified`** means the logs support an estimate. In this example, the logs show that the harness randomized the assignment and that either model could have been assigned on every run. The 95% confidence interval tells you how precise the estimate is given the number of runs.
- **`bounded`** means the logs don’t justify a single estimate. You may get a range of possible effects, as you do when you remove the probabilities in this example. That range reflects missing information about how the harness assigned models. Collecting more runs without recording those probabilities won’t fill that gap.
- **`unidentified`** means the tool can give neither an estimate nor a range. For example, if every run used Haiku, it can suggest collecting runs with Sonnet.

You can also compare rules that apply more than once, like “retry whenever tests fail.” At each step the rule could reach, the logs must show that the action required by the rule had a positive probability. To account for differences between runs, `counterfact` uses only information from steps before the decision.

## Try it locally

You’ll need Python 3.14 or later and `uv`. From the root of this repository, install the dependencies and analyze the 800 saved runs. These commands need no API keys and make no new model calls.

```bash
uv sync --locked --extra dev --extra bench
uv run --locked python -m bench.real.analyze_routed_trial bench/real/routed_trial
```

Look for the `Naive` and `Engine (identified)` rows. The first shows the raw pass-rate gap. The second shows the estimate after accounting for how the harness assigned models to tasks. The output uses decimals, so `+0.324` means an increase of 32.4 percentage points.

To see how close the estimate comes to a known answer, run the [demo with simulated traces](docs/demo-excerpt.md).

```bash
uv run --locked counterfact demo --confound --synthetic-n 1000 --seed 42
```

If you already have traces from the Claude Agent SDK or OpenAI Agents SDK, the [usage guide](docs/usage.md#getting-traces-in) shows how to import them and how to record new runs.

## Documentation

- [Technical report](docs/report.md): method, benchmark, results, and limits.
- [Usage](docs/usage.md): CLI reference, adapters, and core objects.
- [Architecture](docs/architecture.md): how the code is organized.
- [Invariants](docs/invariants.md): the guarantees every change must keep.
- [Migration](docs/migration.md): analysis snapshots, corpus recovery, and versioned exports.
- [Real-agent harness](bench/real/README.md): a budgeted coding-agent benchmark with its own randomized trial.
