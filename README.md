# counterfact

![License](https://img.shields.io/github/license/adamthuvesen/counterfact) ![Python](https://img.shields.io/badge/python-3.14%2B-blue)

**How many more tasks would your coding agent solve if it used a more capable model?**

`counterfact` is a Python library and command-line tool for estimating how a change to an agent would affect its chances of success. It works with traces you’ve already collected. Each trace records what the agent did during one run and whether it succeeded.

You can ask about a model switch, a different tool, or a rule like “retry after a failed test.” If the traces contain enough information, you get an estimate of how the pass rate would change across many runs. It can’t tell you whether switching models would have fixed one particular failure.

## Why comparing pass rates can be misleading

Suppose your agent uses Haiku for most easy tasks and Sonnet for most hard ones. You check the logs and see that Sonnet passes only slightly more often. Does that mean the choice of model barely matters?

The trouble is that Sonnet had a harder job. To measure how much the model matters, you’d want to compare the two models on the same mix of tasks.

That’s the question behind an [experiment with 800 runs of a coding agent](bench/real/routed_trial/RESULTS.md). The agent attempted four coding tasks many times. The experiment used two different rules to choose the first model for each run.

- **In 398 runs, the choice depended on the task.** On the hardest task, the agent chose Sonnet with an 85% probability. On one of the easiest tasks, it chose Sonnet with a 15% probability. The agent recorded the probability of its choice on each run.
- **In the other 402 runs, the choice was a coin flip.** Each model had an equal chance on every task. This gave us an independent way to check the estimate.

In the first group, Sonnet’s pass rate was **5.3 percentage points higher** than Haiku’s. Giving Sonnet more of the hard tasks made its advantage look smaller.

`counterfact` uses the recorded probabilities to account for how the tasks were divided between the models. For example, the agent rarely chose Haiku for the hardest task. The analysis gives those rare runs more weight when estimating how Haiku would perform.

After that adjustment, `counterfact` estimated that using Sonnet instead of Haiku would lead to **about 32 more passes per 100 runs**. The coin-flip experiment put the increase at **about 25 per 100**.

Both estimates are uncertain. The difference between them is small enough to be explained by chance. These results apply to the four tasks in this experiment. The [full results](bench/real/routed_trial/RESULTS.md#results) include confidence intervals and pass counts for each task.

## What do you need to record?

For this comparison, you need to know which model ran, whether the task passed, and **how likely the agent was to choose that model**.

Take the hardest task in the first group. Before each run, Sonnet had an 85% chance and Haiku had a 15% chance. Record `0.85` if the agent chose Sonnet and `0.15` if it chose Haiku. The analysis assumes those numbers accurately describe how the agent made the choice.

If you remove those probabilities, the pass counts stay exactly the same. But the remaining records in that group are consistent with both an increase and a decrease in the pass rate. You can no longer tell which model would do better on the same mix of tasks.

## How to read the result

For each comparison, `counterfact` checks what the traces can tell you. Look for one of three labels.

- **`identified`** means the logs support an estimate. In this example, the logs show that the agent chose at random and that both models had a chance on every run. The 95% confidence interval tells you how precise the estimate is given the number of runs.
- **`bounded`** means the logs don’t justify a single estimate. You may get a range of possible effects, as you do when you remove the probabilities in this example. That range reflects missing information about the choice. Collecting more runs without recording those probabilities won’t fill that gap.
- **`unidentified`** means the tool can give neither an estimate nor a range. For example, if every run used Haiku, it can suggest collecting runs with Sonnet.

You can also compare rules that apply more than once, like “retry whenever tests fail.” At each step the rule could reach, the logs must show that the agent had a chance of doing what the rule requires. To account for differences between runs, `counterfact` uses only information from steps before the decision.

## Try it locally

You’ll need Python 3.14 or later and `uv`. From the root of this repository, install the dependencies and analyze the 800 saved runs. These commands need no API keys and make no new model calls.

```bash
uv sync --locked --extra dev --extra bench
uv run --locked python -m bench.real.analyze_routed_trial bench/real/routed_trial
```

Look for the `Naive` and `Engine (identified)` rows. The first shows the raw pass-rate gap. The second shows the estimate after accounting for how the agent chose a model. The output uses decimals, so `+0.324` means an increase of 32.4 percentage points.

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
