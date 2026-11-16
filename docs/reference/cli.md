# CLI reference

`cargo build --release` writes the `retrograd` binary to `target/release/`.
`retrograd --help` lists every command and flag. The servers are separate
binaries; see [Build variants](./builds#servers).

## Common flags

| Flag | Meaning |
| --- | --- |
| `--model PATH` | Use this GGUF instead of `[model].path`. |
| `--device auto` | Use a GPU if one is available, else the CPU. |
| `--device cpu` | Force the CPU. |
| `--device gpu` | Require a GPU; fail otherwise. |

Paths on the command line resolve against the current directory; paths in the
TOML file resolve against the file's directory.

## `train`

```text
retrograd train CONFIG.toml [--resume [CHECKPOINT.state]] [--model M] [--device D]
```

Runs the algorithm in `[run].algorithm`. `--resume` continues from the given
checkpoint, or from the latest one in `[checkpoint].directory`. See
[Checkpoints](../operations/checkpoints#resume).

## `bench`

```text
retrograd bench CONFIG.toml [--data FILE] [--adapter ADAPTER.gguf] [--limit N]
                [--format auto|text|jsonl] [--ctx N] [--model M] [--device D]
```

Evaluates without training. Without `--adapter` it measures the base model;
with it, the base model and the adapter on the same examples. `--data`
defaults to `[evaluation].data`.

| Algorithm | Reports |
| --- | --- |
| `sft` | Loss and perplexity on assistant tokens. |
| `ppo`, `grpo` | Reward distribution of generated answers. |
| `distill` | KL to the teacher, top-1 agreement, perplexity. Loads the teacher. |
| `agent_grpo` | Not supported. |
| `preference` | Not supported. A run with [`[evaluation]`](../training/preference#evaluation) reports its preference accuracy at each evaluation. |
| `decision` | Accuracy, NLL, Brier and calibration error per question type, and the questions kept at each confidence threshold. The adapter is served with its own temperatures. |

### Serving throughput: `bench --serving`

```text
retrograd bench --serving CONFIG.toml [--model M] [--ctx N]
                [--device auto|cpu|gpu | --devices auto|cpu,gpu]
                [--prompt-tokens N] [--decode-tokens N] [--ubatches 1,8,32,512]
                [--seqs 1,4] [--repeats N] [--cache cold|hot|both] [--out report.md]
                [--route-sample-every N] [--host-experts CACHE_MIB] [--expert-advise]
```

Measures prefill and decode for a decoder-only model over a grid of micro-batch
widths (`--ubatches`) and active sequence counts (`--seqs`). `--ctx` sets the
context budget per sequence. Each row reports median throughput and wall
time, maximum process disk reads across repeats, total host and device buffers
reported by the engine, and allocated KV bytes.

`--cache both` measures each cell after requesting page-cache eviction for
every model shard (`cold`) and after an unmeasured warm-up pass (`hot`).
`cold*` means at least one repeat lacked evidence of disk reads. The GPU
engine copies weights at load time, so its timed passes usually have no
weight reads. `--devices auto` measures CPU-mmap and GPU when available.
`--out` creates a new Markdown report with the command, machine, commit,
SHA-256 for each model file, and per-repeat results.
On a supported MoE, `--route-sample-every N` measures the cost of counting
routing selections in one out of every N micro-batches. The default, 0, leaves
telemetry off. The benchmark does not write routing history.
`--host-experts CACHE_MIB` keeps every MoE layer's expert banks in host memory,
mapped from the file, with a device cache of that many MiB on GPU rows (0: no
cache; CPU rows never get one). `--expert-advise` adds paging advice on those
mapped banks: no readahead around an expert, the dense weights mapped beside
them locked best effort, and a prefetch hint for the experts a layer is about to
copy. It changes no output; compare a run with and without it. GPU rows need
`--host-experts` for it, since a GPU load with the default placement does not
map the banks. It is not available on Windows.

The defaults are 512 prompt tokens, 64 decode steps, widths `1,8,32,512`,
sequence counts `1,4`, and 3 repeats. Dataset flags (`--data`, `--adapter`,
`--format`, `--limit`) are reserved for dataset evaluation.

## `chat`

```text
retrograd chat CONFIG.toml [--adapter ADAPTER.gguf] [--compare] [--base-only]
               [--system PROMPT] [--temp T] [--top-p P]
               [--max-new-tokens N] [--seed N] [--ctx N] [--model M] [--device D]
```

Interactive chat using the model's chat template. `--compare` shows the base
model's and the adapter's answer to each turn; `--base-only` disables the
adapter. Defaults: temperature `0.7`, top-p `0.95`, `512` new tokens. Type
`/reset` to clear the history and `/exit` to quit.

## `serve`

```text
retrograd serve CONFIG.toml [--adapter ADAPTER.gguf | --checkpoint DIR/best.state | --base-only]
                [--model M] [--device D] [--ctx N] [--slots N] [--host 127.0.0.1]
                [--port 8000] [--api-key KEY] [--model-name NAME]
```

Serves what a training configuration produced through the
[OpenAI-compatible API](../running/api). The model is loaded before the server
answers.

| Flag | Meaning |
| --- | --- |
| `--adapter` | Serve this adapter on the configuration's model. |
| `--checkpoint` | Serve the adapter exported beside this `.state` directory. |
| `--base-only` | Serve the model without an adapter. |
| `--ctx` | Context per sequence. Default: `training.ctx`. |
| `--slots` | Sequence slots: answers decoded at once. Default: `8`. |
| `--host`, `--port` | Listen address. A non-loopback host requires `--api-key`. |
| `--api-key` | Bearer token clients send as `Authorization: Bearer KEY`. |
| `--model-name` | The served id. Default: the file name of the adapter or model. |

Without `--adapter`, `--checkpoint` or `--base-only`, it serves `[output].path`.
The base model is served beside an adapter as `base`. See
[Running models](../running/#serve-from-a-training-configuration).

## `retrograd-infer`

```text
retrograd-infer CONFIG.toml [--host H] [--port P] [--api-key K]
```

A separate binary, from the `retrograd-serve` package, that serves a model and
its adapters. Its configuration is described in
[Running models](../running/#configuration-of-retrograd-infer).

## `retrograd-server`

```text
retrograd-server [CONFIG.toml] [--bind ADDR] [--state-dir DIR]
                 [--vram-budget VALUE] [--ram-budget VALUE]
retrograd-server openapi
retrograd-server config-schema
retrograd-server view OBSERVE_DIR [--bind ADDR] [--open]
```

A separate binary that trains and serves over HTTP. See
[Retrograd server](../running/server).

## `inspect`

```text
retrograd inspect --model MODEL.gguf [--device D]
```

Prints the model's architecture, tensor types, suggested LoRA targets and the
device that will be used.

## `decide`

```text
retrograd decide --model MODEL.gguf --request REQUEST.json|- [--adapter A.gguf]
                 [--device D] [--template SYSTEMONE.jinja]
                 [--max-head-tokens N] [--pack N]
```

Answers one `/v1/systemone` body with a decision model, without a server, and
prints the answer document (`-` reads the body from stdin). The options are
those of the [`[decision]` section](../running/#configuration-of-retrograd-infer).
An adapter trained by retrograd is served with the temperatures it carries.
`retrograd chat` on a decision model points here.

A plain causal GGUF uses the generic letter prompt with thinking disabled.

The [decision smoke test](../training/decision#smoke-test) includes a request
and a tiny model for trying this command.

```text
retrograd decide label --teacher MODEL.gguf|URL --data QUESTIONS.jsonl --out LABELLED.jsonl
                       [--adapter A.gguf] [--device D] [--template-variables JSON]
                       [--teacher-model NAME] [--api-key-env ENV]
```

Writes native decision JSONL with soft `probabilities`, usable across model
families. Inputs are service requests or native single questions without
answers. A local teacher uses its served distribution; an HTTP teacher
requires `--teacher-model` and must return a valid probability object.
Existing outputs are refused. See [Teacher labels](../training/decision#teacher-labels).

## `preflight`

```text
retrograd preflight --model MODEL.gguf [--targets q,k,v] [--strict] [--device D]
```

Builds the training graph without running it and lists the operations the
device cannot run (they fall back to the CPU and slow every step).
`--strict` exits with an error if there are any. The same check runs
automatically at the start of every training run.

## `distill-teacher`

```text
retrograd distill-teacher CONFIG.toml [--data FILE] [--out FILE.topk] [--k N]
                          [--ctx N] [--model M] [--device D]
```

Writes the teacher's top-k predictions for
[offline distillation](../training/distill#offline-top-k).

## Agentic commands

```text
retrograd tools list CONFIG.toml [--json] [--no-connect]
retrograd scenarios generate CONFIG.toml [--dry-run] [--force]
retrograd judge eval CONFIG.toml --fixtures FILE.jsonl
```

See [Agentic GRPO](../training/agent#tooling).

## `collect`

```text
retrograd collect CONFIG.toml --out FILE.jsonl [--k N] [--keep N] [--min-reward R]
                  [--require-verified|--allow-unverified] [--raw] [--limit N]
                  [--seed N] [--report FILE.json] [--force] [--model M | --api]
                  [--device D] [--pairs [--min-gap G]]
```

Rolls out the scenarios of an `agent_grpo` configuration and writes the
successful traces as [tool records](../getting-started/datasets#tool-conversations)
for SFT. It reads the model and `init_adapter`, `[agent]` and its judge; it
trains nothing.

| Flag | Default | Meaning |
| --- | ---: | --- |
| `--k` | `group_size` | Attempts per scenario. With `1`, the environment must grade every scenario. |
| `--keep` | `1` | Traces kept per scenario: the highest reward, the shortest at equal reward, no exact duplicate. |
| `--min-reward` | none | Drop traces below this total reward. |
| `--require-verified` | on when every scenario has a `verify` | Keep only traces the environment verified. `--allow-unverified` turns it off. |
| `--raw` | off | Write assistant turns verbatim instead of structured. Only a student of the generator's family can train on them. |
| `--limit` | all | Collect from the first N scenarios. |
| `--seed` | `[agent].seed` | Scenario `i` is rolled out from `seed + i × k`. |
| `--report` | none | Per-scenario attempts, passes, kept traces and pass rate, as JSON. |
| `--force` | off | Overwrite `--out`. |
| `--api` | off | Generate with the [`[agent.collect_api]`](./configuration#agent-collect-api) endpoint instead of a local model. No model is loaded; only the environment grades, and turns are structured. |
| `--pairs` | off | Write one [preference pair](../training/preference) per scenario instead: the best trace that passes the filters as `chosen`, the worst complete one that can be written as `rejected`. Takes no `--keep`. |
| `--min-gap` | `0.5` | With `--pairs`: skip a scenario whose two rewards differ by less. |

Traces that were truncated, contain a malformed call, or fail a filter are
counted by cause and printed at the end, and with `--pairs` so are the
scenarios that gave no pair. The file is written as `FILE.jsonl.tmp`
and renamed once complete; an interrupted collection leaves the `.tmp` file
with what it had kept.

## `profile`

A separate binary that runs a short GRPO or agentic GRPO workload and reports
time and memory per phase. See [Performance and memory](../operations/performance#profiling).

## Environment variables

| Variable | Effect |
| --- | --- |
| `RETRO_THREADS` | Overrides `training.threads`. |
| `RETRO_REQUIRE_GPU_RESIDENT=1` | Same as `training.require_gpu_resident = true`. |
| `RETRO_DEVICE_SAMPLING=0` | Sample on the host instead of the GPU. |
| `RETRO_DEVICE_LOGPROBS=0` | Compute sampling log-probabilities on the host. |
| `RETRO_FAST_TOP_P=1` | Faster top-p selection; ties may resolve differently. |
| `RUST_LOG` | Log level (default `warn`). |

Build-time variables are listed in [Build variants](./builds).
