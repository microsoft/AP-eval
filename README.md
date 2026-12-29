# AP-eval: a language model benchmark for basic algorithmic capabilities

This benchmark measures the ability of LLMs to solve 34 basic algorithmic tasks (algorithmic primitives) as the task sizes increase. These algorithmic primitives capture the fundamental computational capabilities of a language model that underlie more complex reasoning tasks. Examples include simple tasks like Min (find the smallest integer in a list) and Majority (check if a list has more 1s than 0s) as well as more complex tasks like DAG Reachability (check whether a DAG contains an s-t path) and Boolean Formula Value (evaluate a Boolean formula). We scale these tasks to quantify the computational capacity of a model. AP-eval is primarily designed to test single-token capabilities (i.e., no reasoning), as reasoning introduces a variable amount of compute, which may differ across models and instances.

## Benchmark overview

A complete list of the 34 benchmark tasks can be found below. We define input size n in terms of each problem, e.g., list length for Min and edge count for DAG Reachability. The full benchmark uses eight sizes n from 5 to 1,000 and generates 50 examples for each supported combination of problem, data type, and size, for a total of 27,600 task instances. For problems that support multiple data types, we test integers, strings, and tuples of those values.

We generate inputs and their expected answers programmatically. We design instances to be challenging, avoiding easy shortcuts and forcing models to truly solve the task.

To make tasks with true/false answers and hundreds of possible answers comparable, we normalize by the random guessing accuracy 1/K (where K is the size of the answer space), yielding a normalized accuracy where 0 is no better than random guessing and 1 is perfect.

## Results
Models by average normalized accuracy across the full benchmark (n=5 to 1000), all with reasoning disabled:
| Rank | Model | Normalized accuracy |
|---:|---|---:|
| 1 | gpt-6.1-terra | 80.6% |
| 2 | gpt-6-sol | 72.6% |
| 3 | gemma-4-31b | 59.8% |
| 4 | gpt-6-luna | 58.6% |
| 5 | deepseek-v4.1-flash | 54.9% |
| 6 | kimi-k2.6 | 54.5% |
| 7 | qwen3.8-27b | 53.1% |
| 8 | deepseek-v4-pro | 52.9% |
| 9 | grok-4.3 | 50.2% |

Average normalized accuracy across tasks drops from 70-95% at n=5 to 30-60% at n=1000 for models up to GPT 6.1 Terra:

![Normalized accuracy by n for each model](results/normalized_accuracy_by_n.png)

For the most challenging tasks, even the largest models do no better than guessing at n=1000:

![Normalized accuracy at n=1000 for each model and task](results/normalized_accuracy_heatmap_at_max_n.png)

## Citation

```
@misc{chandrasekaran2026apeval,
  author       = {Chandrasekaran, Nirupama and Tomlinson, Kiran and Schnabel, Tobias and Neville, Jennifer},
  title        = {{AP-eval}: Evaluating Algorithmic Primitives at Scale},
  year         = {2026},
  howpublished = {\url{https://github.com/microsoft/AP-eval}},
  note         = {GitHub repository, Microsoft Research}
}
```

## Setup

Python 3.10+ (tested on 3.12).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Set the API key for your provider, e.g. `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or
`GEMINI_API_KEY` (see LiteLLM's provider docs).

## Workflow

```bash
python data_generation.py                 # writes data/<problem>.jsonl and data/manifest.json
python run_experiments.py --dry-run       # how many requests would be sent
python run_experiments.py                 # call the model(s); safe to rerun after crashes / errors
python results_analysis.py                # scores, summary, and plots per run
python results_analysis.py --report       # cross-model plots and summary
```

`data_generation.py` and `run_experiments.py` take `--config` (default
`config.json`); `results_analysis.py` analyzes every run under `results/`, or the
run directories you pass it. The default config is a tiny smoke test (8 requests).
`configs/full_benchmark.json` is the full benchmark: 27,600 requests per run.

**Start small.** Token use grows quickly with n and reasoning effort, large
inputs can exceed a model's context window, and `rpm` limits the request rate,
not spend. Check a small run's token usage before scaling up.

## Problems

| Problem | Task | n is | Data types |
|---|---|---|---|
| AllDuplicates | Does every element occur more than once? | list length | all |
| AllUnique | Does every element occur exactly once? | list length | all |
| ArgMin | Index of the minimum (leftmost if tied) | list length | integer |
| BinaryAddition | Is x + y = z, for three binary numbers? | bits per number | integer |
| BinaryAnd | Is the AND of all bits 1? | list length | integer |
| BooleanFormulaValue | Does a formula of 0/1 constants with AND, OR, NOT evaluate to 1? | number of constants | integer |
| DAGReachability | Is the target reachable from the source? | number of edges | integer |
| DictLookup | Value stored under a key | dictionary entries | all |
| Dyck1 | Are the parentheses balanced? | bracket pairs (2n symbols) | string |
| Dyck2 | Are two bracket types balanced and nested? | bracket pairs (2n symbols) | string |
| Equality | Are two lists identical? | length of each list | all |
| FindUnique | The element that occurs exactly once | list length | all |
| ForestDegreeAbove1 | Does some node of a forest have degree > 1? | number of edges | integer |
| ForestIsolatedNode | Does some node of a forest have degree 0? | number of nodes | integer |
| HammingDistance | Positions where two bit lists differ | length of each list | integer |
| Index | Element at a given index | list length | all |
| LargestDiff | Largest list[j] − list[i] with j > i | list length | integer |
| LongestIncreasingSubsequence | Length of the longest strictly increasing subsequence | list length | integer |
| Majority1 | Are more than half the bits 1? | list length | integer |
| Match2 | Does some element y satisfy X + y = 0? | list length | integer, integer_tuple |
| Match3 | Do two elements Y, Z satisfy X + Y + Z = 0? | list length | integer, integer_tuple |
| Min | Minimum of a list | list length | integer |
| OneHopInduction | Item after the last earlier occurrence of the final item | list length | integer |
| Parity | Is the number of 1s even? | list length | integer |
| S5Word | Does a sequence of permutations of 1..5 compose to the identity? | number of permutations | integer |
| SetDisjoint | Do two lists share no element? | length of each list | all |
| SortNext | Next item after a given sorted prefix of a list | list length | all |
| SortedList | Is the list sorted? | list length | all |
| SortedListDominance | Is one sorted list larger at every position? | length of each list | integer, integer_tuple |
| SubSequence | Does list A occur in list B in order? | length of B | integer, string |
| TargetInList | Is the target in the list? | list length | all |
| TwoHopInduction | The one-hop induction lookup, applied twice | list length | integer |
| UniqueMode | Is there a single most frequent value? | list length | integer |
| UnsortedListDominance | After sorting, is one list larger at every position? | length of each list | integer, integer_tuple |

"All" data types means `integer`, `string`, `integer_tuple`, and
`string_tuple`. [example_prompts.md](example_prompts.md) shows a complete prompt
and its expected answer for every problem and data type.

## Configuration

```json
{
  "data": {
    "seed": 0,
    "problems": ["Min", "Majority1"],
    "data_types": ["integer"],
    "ns": [5, 10],
    "examples": 2
  },
  "runs": [
    {
      "name": "gpt-5-mini_none",
      "model": "openai/gpt-5-mini",
      "params": {"reasoning_effort": "none"},
      "max_concurrency": 4,
      "num_retries": 3,
      "rpm": 60
    }
  ]
}
```

`data` defines the generated examples:

| Field | Meaning |
|---|---|
| `problems` | Problem names, or `"all"` |
| `data_types` | Any of `integer`, `string`, `integer_tuple`, `string_tuple`; unsupported ones are skipped per problem |
| `ns` | Input sizes (each >= 5) |
| `examples` | Examples per (problem, data type, n). True/False problems use `examples // 2` trials of one True and one False example, so use an even number |
| `seed` | Base seed (default 0). Each (problem, data type, n) group gets its own derived seed, so data is reproducible and independent of what else is generated |

`data/manifest.json` records each problem file's generation settings and
SHA-256. `run_experiments.py` refuses data files that don't match the manifest or
the config's `seed`; rerun `data_generation.py` to fix this.

Each entry in `runs` is one experimental condition:

| Field | Meaning |
|---|---|
| `name` | Results go to `results/<name>/` |
| `model` | LiteLLM model string, e.g. `openai/gpt-5-mini`, `anthropic/claude-...`, `gemini/gemini-...` |
| `params` | Passed to every request, e.g. `reasoning_effort`, `temperature`, `max_tokens` |
| `problems`, `data_types`, `ns`, `examples` | Optional subset of the `data` section (default: all of it) |
| `max_concurrency` | Concurrent requests (default 8) |
| `num_retries` | LiteLLM retries per request (default 3) |
| `timeout` | Seconds per request (default 600) |
| `rpm` | Optional requests-per-minute pacing |
| `save_responses` | Save raw response text (default `true`); with `false`, only the extracted answer is stored |
| `hook`, `hook_options` | Optional module that supplies extra LiteLLM deployment settings (see [Hooks](#hooks)) |

## Results and resuming

Each run directory contains:

- `run.json`: the model, params, and hook that define the run. Reusing a run
  name with different values is an error, so different conditions never mix.
  Each invocation that sends requests also records the config it used and the
  manifest entries of the data files it read.
- `<problem>.jsonl`: one record per API attempt, appended as it completes:
  example ID, expected answer, prompt hash, token usage, latency, any error, and
  the raw response text (or only the extracted answer, with
  `"save_responses": false`).

Rerunning skips examples that already have a successful record for the same
prompt; failed or unfinished examples are retried. If 10 requests in a row fail
(e.g. a missing API key), the run stops early; fix the cause and rerun.

`results_analysis.py` scores answers when it runs, so a scoring change applies to
existing results without new API calls (for records with raw responses). It
writes `scores.csv`, `summary.csv`, and `plots/` into each run directory.
Requests that failed after all retries are reported as `api_errors` and excluded
from accuracy; unparseable responses count as incorrect.

## Included data and results

The repository ships with the full benchmark dataset and completed runs of nine
models, so you can inspect or reanalyze results without generating data or
calling a model.

### `data/`

The output of `python data_generation.py --config configs/full_benchmark.json`:
all 34 problems, seed 0, n in {5, 10, 25, 50, 100, 200, 500, 1000}, and 50
examples per (problem, data type, n). That is 27,600 examples in total: 1,600 for
problems supporting all four data types, 800 for those supporting two, and 400
for integer-only problems. Each line of `data/<problem>.jsonl` is one example:

```json
{"id": "Min/integer/n=5/trial=0", "data": "List: [28, 25, 28, 15, 25]", "data_type": "integer", "expected_output": "15", "n": 5, "trial": 0}
```

True/False problems have IDs ending in `/true` or `/false`, marking the two
halves of each trial pair. `data/manifest.json` records the settings and SHA-256
of every file; regenerating with the same config reproduces them exactly. The
hashes are of files with LF line endings, so if a checkout converts them to CRLF
(e.g. git `core.autocrlf`), `run_experiments.py` will reject them; restore LF
endings or regenerate the data.

### `results/*`

Full-benchmark runs of nine models, all with no reasoning:
- `gpt-6.1-terra`
- `gpt-6-sol`
- `gpt-6-luna`
- `gemma-4-31b`
- `kimi-k2.6`
- `deepseek-v4-pro`
- `deepseek-v4.1-flash`
- `grok-4.3`
- `qwen3.8-27b`

The `configs/full_benchmark.json` file defines the runs for these models using public provider APIs.

Each run directory includes the following files:

| File | Contents |
|---|---|
| `run.json` | Model and params, plus config and data manifest entries |
| `<problem>.jsonl` | One record per API attempt, including retries |
| `scores.csv` | One row per example (27,600): ID, problem, data type, n, trial, expected and extracted answer, `api_error`, `is_correct`, reasoning tokens |
| `summary.csv` | One row per (problem, data type, n) (552): example count, `api_errors`, number scored, `accuracy`, its standard error `accuracy_sem`, and mean reasoning tokens |

The top level of `results/` also has the cross-model report written by `python results_analysis.py --report`:

| File | Contents |
|---|---|
| `summary_all.csv` | Every run's `summary.csv` combined, with a `model` column |
| `normalized_accuracy_by_n.png` | Average normalized accuracy against n, one line per model |
| `normalized_accuracy_heatmap_at_max_n.png` | Normalized accuracy by problem and model at the largest n |
| `normalized_accuracy_heatmaps.png` | Normalized accuracy by problem and n, one panel per model |

Normalized accuracy corrects for guessing: with K possible answers for a
problem at a given n and data type (2 for True/False problems), it is
`max(0, (accuracy - 1/K) / (1 - 1/K))`, so 0 means no better than a uniform
guess. Each figure averages it over data types (and the line plot over problems).

## Hooks

A hook is a Python module with `litellm_params(run) -> dict`. The returned values
are merged into the LiteLLM deployment for that run, e.g. a custom `api_base`,
credentials, or a `model` override. Set `"hook": "<module name>"` in a run;
`hook_options` is passed through for the hook to read.

## Adding a problem

Subclass `BaseProblem` in a new `experiments/experiment_<name>.py`, following an
existing problem: set `name`, `response_format`, and `data_types`;
write `_task` and `_field_description` for the prompt; and implement
`generate_example` (or `generate_pair` for True/False problems). Register it in
`_PROBLEM_MODULES` in `utils.py`, then run `python example_prompts.py` to update
`example_prompts.md`.

Problems with non-Boolean answers must also implement
`_possible_answer_count(n, data_type)`, returning the number of distinct answers
the generator can produce, or `"unbounded"`; True/False problems inherit 2.

`BaseProblem` supplies shared defaults that any problem can override in its own
file: the prompt layout (`prompt_template`) and shared wording, random values
(`int_range`, `random_int`, and `random_string`, which `random_element`,
`random_list`, and `distinct_elements` build on), and the loop that builds each
group of examples (`generate`). For example, `MinProblem` overrides `random_int`
to draw from a Gaussian.

## Tests

```bash
pip install pytest
pytest
```

The tests run offline: they generate every problem at small sizes, check that
correct answers score as correct, and exercise resuming, failures, analysis, and
a real LiteLLM router with mock responses.


## Transparency

### Intended Uses
Our data and source code is shared with the research community to facilitate evaluation of basic algorithmic capabilities of LLMs and help us inform the state of art in the progress of newer models. 


### Out-of-Scope Uses
Not intended to assess real-world deployment safety or support decisions about people.
The generated problems do not represent human populations, demographic groups, or naturalistic conversations.
Real-world or commercial applications require separate testing and risk assessment.
Do not rely on this benchmark for healthcare, legal, financial, or other high-impact decisions.

### Dataset Details

#### Dataset Contents
Examples are generated on demand; dataset size depends on the selected tasks, input sizes, datatypes, and trial budget.
The repository includes the full benchmark dataset (27,600 examples in `data/`) and full-benchmark results for nine models (`results/`); see [Included data and results](#included-data-and-results).
Each example contains synthetic input, an automatically computed answer, and basic generation metadata.
Answers are Boolean, numeric, or text-valued, depending on the task.


#### Data Creation & Processing
Examples are generated from scratch.

The Python code samples inputs, constructs task instances, and calculates answers using reference functions.
Generation and labeling are automated; no human annotation or language-model labeling is used.

#### People & Identifiers
None of the data or code contain any information about or related to any person.

#### Sensitive or Harmful Content
This repository does not contain any sensitive content or any content that may be harmful. All data are randomly generated integer and string sequences with no meaning or connection to people.

### How to Get Started
Follow README.md to generate examples locally. Start with small inputs and few trials. Generation does not require model API calls; optional model evaluation may send inputs to a provider and incur costs.


### Limitations
This is a research benchmark, not a safety certification or a substitute for deployment testing.
Instructions are English; generated strings are synthetic symbols, not representative natural-language data.
Sampling can produce repeated inputs, unintended words, or task-specific shortcuts. Implementation errors remain possible.
Human, demographic, multilingual, and multimodal coverage is not provided. Do not generalize results to those settings.
Do not use benchmark performance alone to justify high-impact or regulated decisions.

### Best Practices
If training or tuning, use disjoint splits and keep duplicate inputs and paired examples together. 
 For optional hosted evaluation, review provider data-handling terms and avoid adding personal or confidential inputs.
When running the benchmark, take care to estimate API costs and set up billing limits to avoid overspending.

### License
The code in this repository is released under the MIT License (see `LICENSE`).
Nothing disclosed here, including the Out of Scope Uses section, should be interpreted as or deemed a restriction or modification to the license the code is released under.

The `data/` and `results/` directories are released under the CDLA-2.0 License (https://cdla.dev/permissive-2-0/; see `data/LICENSE` and `results/LICENSE`).

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft trademarks or logos is subject to and must follow Microsoft's Trademark & Brand Guidelines. Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship. Any use of third-party trademarks or logos are subject to those third-party's policies.

### Contact

This research was conducted by members of Microsoft Research. We welcome feedback and collaboration from our audience. If you have suggestions, questions, or observe unexpected/offensive behavior in our technology, please contact Nirupama Chandrasekaran and Kiran Tomlinson (niruc@microsoft.com and kitomlinson@microsoft.com).
If the team receives reports of undesired behavior or identifies issues independently, we will update this repository with appropriate mitigations.

### Privacy Statement
This repository is published by Microsoft. For information about how Microsoft processes personal data, please see the Microsoft Privacy Statement: https://go.microsoft.com/fwlink/?LinkId=521839
