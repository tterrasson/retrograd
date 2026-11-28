# Test lanes in detail

What each lane runs, what it costs, and the pitfalls that change what you would
naively run. To pick the lane for a change, start with
[Tests and validation](./notice).

## TL;DR

```sh
scripts/test-fast-rust.sh       # ~5 min cold, ~27 s warm - every commit
scripts/test-fast-python.sh     # ~1 min cold (build) - every commit
scripts/test-server.sh          # ~30 s - the HTTP control plane on its own
scripts/test-web.sh             # needs Bun - the web interface, then the
                                #   server's `ui` tests on the fresh web/dist
scripts/test-abi.sh             # ~1 min - before a PR touching the runtime
scripts/test-cpu-integration.sh # ~2 min warm - before a PR touching training
scripts/test-cpu-integration.sh grpo_runtime # one model test binary while iterating
scripts/test-container.sh       # ~2 min - needs a container daemon; before a PR
                                #   touching retrograd-container
scripts/test-rir-parity.sh      # ~30 s warm - needs a GPU; before a PR
                                #   touching a kernel, an emitter or a schedule
cargo run -p rir-sweep -- --list  # not a lane: the offline schedule search,
                                #   which proposes a table row and commits nothing
scripts/test-rir.sh             # needs a GPU - before promoting a RIR kernel
scripts/test-rir-graph.sh       # needs a GPU + the CPU fixture - before
                                #   retiring a native kernel
```

`test-server.sh` is a *subset* of `test-fast-rust.sh`, not an extra lane to
remember: the fast lane calls it. Run it directly while iterating on a
handler, so a one-line change does not recompile the workspace.

### Each lane keeps the build tree it needs warm

Backend features create separate native variants in the shared Cargo tree.
The CPU fast lane and the default macOS Metal build reuse their warmed variants
without reconfiguring the same native output at every switch. Common Rust
dependencies are shared; feature unification can still produce several Rust
variants. Keep other native environment inputs constant when measuring.

| lane | target dir | why |
| --- | --- | --- |
| `fast-rust`, `server`, `abi`, `cpu-integration` | `target` | Cargo backend features distinguish CPU and GPU variants |
| `rir-parity` | `target` | release artifacts; no dependency on `retrograd-ffi` |
| `fast-python` | `python/target` | the extension requires static native linking |
| docs CI | `target/lanes/docs` | separate cache, outside the local alternation |

`CARGO_TARGET_DIR` still overrides Cargo's tree; `RIR_PARITY_TARGET_DIR` selects
the parity tree. GPU trees configured externally should only be merged after
auditing native variables and `RUSTFLAGS`. The old `target/lanes/fast` cache can
be removed after comparing measurements; it is no longer used by the lane.
On macOS debug the native libraries remain shared, each binary referencing its
own feature variant's paths (see [build variants](../../reference/builds)).

Within a lane's log, `step=<name> duration=<n>s` lines (via
`scripts/lib-step-timing.sh`) split compile time from run time per test binary.

## Lanes

### `fast-rust` - Rust unit tests

Three CPU-only package selections compile and run library and binary tests:

```sh
cargo test --workspace --exclude retrograd --exclude retrograd-python --lib --bins
cargo test -p retrograd --no-default-features --features agent,cli,serve --lib --bins --test profile_cli
cargo test -p retrograd-python --no-default-features --lib --bins
```

First, `scripts/check-llama-cpp-integration.sh --series-only` checks the
llama.cpp fork series against `crates/retrograd-ffi/runtime/llama.cpp.lock`:
one `retro(<family>)` commit per declared family, `fixup!` commits only of an
existing family. It reads git history only (deepening a shallow CI checkout to
the upstream base) and ignores the pin and the working tree, so a fork change
in progress does not fail the lane, but a commit named after an undeclared
family does.

Before compilation, each selection's resolved graph (including dev-dependencies)
is checked with `cargo tree`: FFI must be present and none of `platform-gpu`,
`metal`, `vulkan`, `cuda` may be enabled. Workspace defaults remain on for the
judge's HTTP coverage. No GPU and no model are required.

Some integration binaries are included anyway, for the same reason: they need
neither a GGUF nor a device, and what they cover is the kind of thing that
regresses silently.

- `retrograd-server`'s `tests/api` binary, run through
  `scripts/test-server.sh` (see below).
- `retrograd-plan`'s `tests/resolve_snapshots.rs`,
  `tests/resolve_properties.rs` and `tests/derivation_table.rs` run the resolver
  over synthetic model geometries. The snapshots live in
  `crates/retrograd-plan/tests/snapshots/`; regenerate them with
  `RETRO_UPDATE_SNAPSHOTS=1 cargo test -p retrograd-plan` and **read the diff** -
  that file is what turns a silent change in the memory cost model into a visible
  one. `derivation_table.rs` is the one that fails when `GET /v1/defaults` stops
  describing what a resolution actually does.

- `retrograd-tools`' `tests/mcp_stdio.rs` drives the stdio MCP transport end to
  end - namespacing, a real call, the per-call timeout - by re-executing the test
  binary itself as the server (`RETROGRAD_MCP_ECHO_HELPER`). No daemon, no
  network, ~2 s.

- `rir-gen`'s `tests/{tables,artefacts,fork}.rs` are the generation lane:
  regeneration produces no diff, generation is deterministic, the declared
  tables validate, the README's family table matches the registry, and the fork
  copies match the generated artefacts (`cargo test -p rir-gen --tests`, ~3 s).

  Three of `artefacts.rs`'s cases spawn one compiler *process* per generated
  source - `glslc` over the `.comp`, `xcrun metal` over the MSL, `nvcc` over the
  `.cu` where a toolkit exists. They stay in the fast lane because they need no
  device, and they run across the machine's cores (~11.5 s sequential, ~2.4 s
  parallel). Every failure is reported, not just the first, so a scheduling
  order nobody chose cannot decide which broken shader the message names.

- `rir-kernels`' `tests/f16_oracles.rs` compares the **three** F16 conversions
  RIR carries on purpose - the canonical decoder, the interpreter's, and the one
  printed into `generated/rir/*/cpu.rs` - over all 65 536 halves. It costs
  milliseconds, and it is the test that found two of the three decoding
  subnormals one binade too small while agreeing with each other, which no
  parity test could see.

- Public-contract tests with neither a model nor a device:
  `retrograd-agent`'s `train_sequences`, `retrograd-decision`'s `golden` (the
  layout and the answers against `tests/fixtures/decision`, recorded from
  llama-server; no model is read), `retrograd-engine`'s
  `chat_parser_roundtrip` (on chat-template fixtures), `retrograd-judge`'s
  `reward_batch` and `retrograd-training`'s `value_head`.

- The serving stack, on a fake backend: `retrograd-infer`'s scheduler, prefix
  cache and adapter tests, `retrograd-openai`'s `wire`, `responses`,
  `responses_stateful` and `systemone` contract tests (the last one on a fake
  decision model), and `retrograd-serve`'s `dep_boundary`,
  which checks that the standalone binary carries no training crate.

- The root package's `tests/profile_cli.rs`: the `profile` binary's argument
  handling, whose cases all exit before a model is loaded.

`rir-runtime`'s `tests/device_parity.rs` and `tests/family_parity.rs` are
**compiled but not run** here: they run in `rir-parity` below. The fast lane
still builds them, so a parity test that stops compiling fails on the commit
that broke it rather than on the day someone runs the GPU lane.

No other `tests/*.rs` binary runs in this lane.

The lane also carries **graph** checks rather than tests, because each
optionality property is one distracted `[dependencies]` line away from being
lost:

- `bollard` must not be reachable from `retrograd-agent` in the default
  configuration nor in the MCP-only one (`--no-default-features --features
  mcp`), nor from the `retrograd` binary unless `--features container` asks
  for it;
- `rustls` must not be reachable from `retrograd-judge` without its `http`
  feature, and `cargo check -p retrograd-judge --no-default-features` proves the
  crate still compiles that way;
- `retrograd-scenario-gen` must not reach `retrograd-engine`, `retrograd-ffi`
  or `rmcp`.

### `server` - the HTTP control plane, no model and no socket

`scripts/test-server.sh`: `retrograd-server`'s unit tests plus the one
`tests/api` binary, whose modules drive `build_router` in memory
(`tower::ServiceExt::oneshot`) against a fake `ModelProbe` and a fake
`RunEngine`. Nothing here loads a GGUF, touches a device or opens a port, and
the HTTP wire contract is the last thing that should only be checked before a
PR. All the modules share `tests/api/support/mod.rs`; one binary rather than one
per file, because each would link the whole server stack again. Filter on the
module path to run one: `cargo test -p retrograd-server --test api runs::`.

| Module | What it pins |
|---|---|
| `discovery` | health, capabilities, presets, the operator catalogue, preflight |
| `plan` | the three body forms, the guard, redaction, the measured pass (a fake probe reporting a fixed multiple of the cost model) |
| `runs` | the whole runtime: state machine, device queue, journal on disk, idempotency, listing and paging |
| `control` | pause/resume/cancel, the on-demand checkpoint, the `PATCH` whitelist - against a fake engine that really *polls* the control channel twice per iteration |
| `events` | SSE replay, the reconnection property (`Last-Event-ID`, no gap and no repeat), the metrics pull, the aggregate stream |
| `inference` | `evaluate` and `generate`: the round trip through the control channel, the reply's `global_step`, a paused run answering, the 504 |
| `artifacts` | the checkpoint listing, the closed artefact inventory, download by name, `DELETE` |
| `fork` | `fork_from` in both shapes, the trajectory refusal, an incomplete checkpoint |
| `hardening` | the bearer token, the loopback refusals, the body limit, every middleware failure as a problem document, path redaction, path roots, OpenAPI |
| `datasets` | content-addressed upload and idempotence, collected line-error validation, preview, listing, delete, the per-dataset body limit |
| `openai` | `/v1/models` and `/v1/chat/completions` over the runs: which weights a model id names, who holds the device, the OpenAI error envelope |
| `error_catalog` | `ERRORS.md` against every `ProblemKind` and `ErrorCode` the code can emit |

The one server test **not** in this lane is `tests/e2e_cpu.rs`, which needs the
CPU fixture - see `cpu-integration`.

### `fast-python` - Python API tests

Runs `ruff check` and `ruff format --check` over `python/`, `examples/` and
`scripts/` (configuration in the root `ruff.toml`), builds the native PyO3
extension with defaults disabled via a common
`uv run --config-settings-package 'retrograd:build-args=--no-default-features'`
command for lint, format, reinstall and tests. After forced reinstall, a fresh
process calls `retrograd.list_backends()` and requires CPU present / GPU absent.
Then it runs the full `pytest` suite. **The CPU selection is required**: the
suite includes a real smoke test against the compiled extension, and building it
with the macOS default (`cpu,metal`) instead can segfault the whole `pytest`
process on a Metal buffer allocation when no usable Metal queue exists.

The CPU-only extension stays installed after the lane: a plain `uv run` does
not rebuild it, because uv does not treat a change of build settings as a
reason to reinstall. To get the platform default (Metal on macOS) back, run
`uv run --reinstall-package retrograd python -c "import retrograd"` from
`python/`.

`tests/test_pyo3_smoke.py` is the only Python lane that trains: it runs a
partial base-weight run over the generated `qwen2` fixture, checkpoints it,
and resumes it in a second trainer, asserting **equality** of the scores
either side of the restore (a tolerance would pass for a checkpoint that
restored the weights and dropped the optimizer's moments). It also drives the
`[optimizer.gefen]` equivalent, `GefenOptions`, far enough for the layout
version to refuse a `quantized_m` state offered to a `shared_v` run. Every
case skips itself without the fixture.

`tests/test_native_config_parity.py` keeps the two sides in step: it compares
the binding's keyword-only signatures with what the dataclasses send, and
compares the section parser's known keys with `MuonOptions`/`GefenOptions`'
fields.

Extra `pytest` args can be appended, e.g.
`scripts/test-fast-python.sh tests/test_trainer.py -k grpo`.

### `abi` - runtime and kernel contracts, no model

`retrograd-ffi`'s unit tests, `backend_devices`, `optimizer_descriptor`,
`metal_ops_*`, `weighted_ce`, the top-K parity cases in `fused_ce`,
`gated_delta_net_chunked`, `flash_attn_back`, `out_prod_quant`, `rir_probe`,
`rir_quant_oracle`, and the missing-model error case in `engine_contracts`.
The lane runs without a model fixture.

`contract_tests::c_struct_layouts_match_the_published_header` asserts the size,
alignment and field offsets of every `#[repr(C)]` struct in `retrograd-ffi`, and
the error paths of the introspection entry points (`retro_read_model_info`) are
checked here because they need no model either. `RETRO_ABI_FEATURES` defaults to
`platform-gpu` (Metal on macOS, CPU elsewhere). Set `RETRO_ABI_FEATURES=` for
CPU alone, or a comma-separated list of `platform-gpu`, `metal`, `vulkan`,
`cuda`. The lane validates names before Cargo and applies the same backend
selection to both FFI and root tests, including every RIR mode pass. A named
list is passed as `--features <list>` with the root's defaults kept, as a user
build would spell it, so the lane reuses that build's native variant.

`metal_ops_matmul::acc_preserves_wide_rows_metal_matches_cpu` covers the out-of-place
copy inside `ACC`, including untouched slice tails and rows wider than a Metal
threadgroup. This is the model-free regression for the decision-training bug:
incomplete copies of fused QKV gradients poisoned the gradient norm and made
clipping freeze otherwise nonzero LoRA updates.

`gated_delta_net_chunked` compares two *CPU* implementations of
`GGML_OP_GATED_DELTA_NET_BACK` - the per-token reverse scan and a chunkwise
form - against each other, on shapes and gate regimes no GPU test covers
(single tokens, chunk-straddling token counts, gates that force the chunk
guard to halve or bail out). It belongs to a no-GPU lane on purpose: when a
GPU parity test fails, this one says whether the derivation or the kernel is
at fault.

`flash_attn_back` exercises the native CPU implementation against the
independent analytic streaming oracle. It covers F16/F32 KV, a KV gradient
window, attention sinks, causal masking and softcap, then pins bit-identical
repeated execution for the fixed-order dK/dV reduction.

`out_prod_quant` is the model-free CPU contract: every type in the complete
24-entry CPU/CUDA/Vulkan `OUT_PROD` table executes, outputs remain
finite and non-vacuous, and the CUDA scratch budget has no effect on the native
CPU result.

`rir_quant_oracle` checks the other half of that table - the RIR side. It
asserts that the block geometry the canonical format table declares is the
one ggml actually uses, that the portable RIR decoders reproduce ggml's
`to_float` **bit for bit on identical bytes**, and that a `NativeIntrinsic`
format refuses to decode rather than guessing. Same bytes on both sides is
the point: comparing two quantizations of the same F32 would measure the
quantizer, not the decoder.

### `cpu-integration` - model-dependent smoke tests

Fetches and checksum-verifies the CPU GGUF fixture, then runs CLI,
capabilities, PPO/GRPO, checkpoint/resume, `engine_contracts`,
`kv_projection_gradients`, `muon_gefen` (Muon and fixed-block Gefen against
independent F64 oracles, on the generated fixture), `fixed_reference` (which
includes the quantized-anchor measurement: a Q8_0 anchor against its own F32
twin, on identical tokens, which is what the Q8_0 generated fixture exists
for), the `base_training_*` and `f16_base_training_*` binaries, the CPU-only
LoRA/generation/parity tests, and
`retrograd-server`'s `tests/e2e_cpu.rs`. The root test binaries are built with
`--no-default-features --features agent,cli` - `cli` because `tests/cli.rs` and
one `distill_runtime` case spawn the `retrograd` executable, whose target
carries `required-features = ["cli"]`, and cargo defines
`CARGO_BIN_EXE_retrograd` whether or not it built it. (The `-p retrograd-server`
ones need nothing: that package is CPU-only by default.) Every run sets
`RETRO_REQUIRE_CPU_FIXTURE=1` (missing fixture is a hard failure, not a silent
skip). Model-loading tests share process-global llama.cpp runtime state, so
this lane runs with `--test-threads=1` and a cross-process file lock
(`RETRO_RUNTIME_LOCK_PATH`) - expect about two minutes warm; this is a pre-PR
lane, not a per-commit one.

The fixture is `tests/fixtures/LFM2.5-230M-Q4_K_M.gguf` (Unsloth LFM2.5 230M
Q4_K_M); its URL, size and SHA-256 live in `tests/fixtures/CPU_FIXTURE.toml`.
`RETRO_CPU_FIXTURE=/path/to/model.gguf` reuses a verified local copy. The fetch
script writes a sidecar `.verified` stamp containing the checksum, size and
mtime, so repeated lane runs avoid hashing the full file unless it changed.

The other fixtures are written by `scripts/gen-tiny-fixture.py`, one manifest
each, and come in two **families**. Within a family every variant holds the
same numbers at a different storage precision, which is what makes a
difference between two runs of them a difference in precision and not in the
draw. Across families nothing is comparable: the F16 grid keeps 11 significand
bits and the BF16 grid 8, so neither is a subset of the other.

| Manifest | File | Family |
| --- | --- | --- |
| `TINY_FIXTURE.toml` | `retrograd-tiny-qwen2-f32.gguf` | F16-grid, F32 storage - the control |
| `TINY_F16_FIXTURE.toml` | `retrograd-tiny-qwen2-f16.gguf` | F16-grid, matrices F16 |
| `TINY_Q8_FIXTURE.toml` | `retrograd-tiny-qwen2-q8_0.gguf` | F16-grid, matrices Q8_0 - the quantized anchor |
| `TINY_BF16_FIXTURE.toml` | `retrograd-tiny-qwen2-bf16.gguf` | BF16-grid, matrices BF16 |
| `TINY_BF16_CONTROL_FIXTURE.toml` | `retrograd-tiny-qwen2-bf16ctl-f32.gguf` | BF16-grid, F32 storage - its control |

Vectors stay F32 everywhere, as a real half-precision GGUF keeps them, so each
non-F32 fixture is also the mixed case where one run marks both precisions.
Editing the generator means regenerating the family and updating `sha256` and
`size_bytes` in each manifest, in the same commit.

The base-dtype lane splits its checks across six binaries.

| Binary | Coverage |
| --- | --- |
| `f16_base_training_admission` | Fixture pairs, backend admission, and whether the stored weights move |
| `f16_base_training_master` | Master-copy allocation and storage rounded from the master |
| `f16_base_training_rounding` | Model-free probes of rounding and storage casts |
| `f16_base_training_parity` | One training step against the F32 twin |
| `f16_base_training_stability` | Stability over 2000 steps |
| `f16_base_training_resume` | Checkpoint restore and bit-for-bit continuation |

The matrix-driven cases vary storage, optimizer, device and master copy
according to `BASE_DTYPE_TABLE`. A CPU build runs the CPU column. A
`--features cuda` build adds the GPU column where a row exists.
Three cases sit outside the product: Muon, named per parameter so its fallback
to AdamW does not answer, has to refuse with the F32-only reason; the store of
a master-copy run has to be that run's own master rounded once, which is an
equality and not a tolerance; and a master copy of *every* parameter has to fit
the static context the allocator sized for it, which the eight-parameter cases
above cannot see because the shared-slot headroom hides the shortfall.
`RETRO_F16_STABILITY_STEPS` shortens the long run while iterating; it cannot
lengthen it.

The lane defaults to four llama.cpp CPU workers. Override with
`RETRO_TEST_CPU_THREADS=<n>`. Set `RETRO_PROFILE_TESTS=1` only when diagnosing compilation: it restores the
extra `cargo test --no-run` passes, omitted in normal runs because Cargo already
builds before executing. `RETRO_TEST_TIMING=1` prints model-load, lock-wait and
training-operation timings.

For iteration on one expensive binary, pass it as an argument:
`scripts/test-cpu-integration.sh <test-binary> [filter]`. It keeps the fixture,
backend, runtime lock, thread count and hard-failure guarantees of the full
lane.

`decision_engine.rs` replays `tests/fixtures/decision` on the engine with the
small `laya` model (`decision/TINYLAYA_FIXTURE.toml`, fetched by the lane on
its own since it sits outside the `*_FIXTURE.toml` glob): the rendered
`systemone` prompt and its tokens must be the recorded ones exactly, the token
count of each response too, and the probabilities those of the recording of
the same backend: exactly with one question per forward pass (the default),
within 1e-3 with several packed in one. The CPU recordings are built with this
build's ggml options (no BLAS, no Accelerate), which is what makes them
reachable exactly, and a CPU recording is named after the architecture it was
recorded on (`golden-<model>.cpu-x86_64.json`, `cpu-aarch64`): the CPU kernels
differ between them, and a host without its recording skips the replay. Built
with Metal, the same binary also replays the Metal recording.
`RETRO_DECISION_JULIA`, `RETRO_DECISION_LAYA` and `RETRO_DECISION_KEV` add the
real models, opt-in: exact on both backends at one question per pass, packed
passes printed rather than asserted. The same recordings are replayed through
the serving session that answers `/v1/systemone`, with the production loader:
the served answers, token counts and refusals must be the recorded ones,
exactly.

Every other readout family is replayed the same way on a tiny model the test
generates into its target directory (`scripts/gen-tiny-decision-fixture.py
--type NAME`, checked against the digest of its recording): label letters
(`openjev`), codes (`lev`, `nimble`, `vllm-d3`), label groups (`lfm2-d1`,
`lfm3-d1`), `h2o-lightning`, the joint heads (`clef`, `vllm-decision2`), the
d1-omni layout (`lfm2-d1-omni`), the pointer (`kev`), and the generated laya
model. There the tokens of every pass and where they are read (labels and
their groups, markers, the decision order of a joint prompt) are compared
with the recording too, and the refused requests must give the recorded
message. `retrograd-decision`'s `golden` test (fast Rust lane) replays the
same recordings without a model: the parse or refusal of each request, the
layout from the recorded tokens (piece by piece where the reference tokenizes
pieces), and the answers from the recorded scores. `scripts/decision-golden.sh`
records them all; see `tests/fixtures/decision/README.md`.

`decision_training.rs` fine-tunes the generated tiny decision model
(`TINY_DECISION_FIXTURE.toml`) on questions whose answer the untrained model
cannot know: the grouped steps must lower the held-out NLL; an adapter run
must write its fitted temperatures into the adapter and into the calibrated
copy of the base, whose size changes by its header only; and a `full` run's
model GGUF must be served by the engine with the probabilities the trainer
computes for it, which is what `exports_model` grants `modern-bert`.

`decision_gradient.rs` checks the grouped loss against finite differences of
the decoded embeddings in F64: the column loss of the tiny laya model, with
and without flash attention, and the pointer loss of `kev` (`q.k/sqrt(d)`
between two halves of the output rows) on the generated tiny `kev` model, a
hybrid qwen35 trunk, at the head, the final norm and the last block.

`e2e_cpu.rs` is the server's one model-dependent test, and it is here because a
fake engine cannot answer whether the pieces *join*: it plans with
`?calibrate=true` (so the resolver's measured pass is checked against
`Trainer::memory_report` rather than against a fake), creates a run, pauses it,
evaluates and generates against the paused model, asks for a checkpoint, cancels
at a boundary, lists what landed, replays the event stream, and forks. It skips
itself without `RETRO_CPU_FIXTURE` and **fails** without it when
`RETRO_REQUIRE_CPU_FIXTURE` is set, which is what this lane sets.

`tests/recurrent_families.rs` covers one family of recurrent state per row:
`shortconv` runs on the default fixture, `conv_ssm` and `gated_delta_net` skip
unless `RETRO_FALCON_H1_TEST_MODEL` and `RETRO_QWEN3NEXT_TEST_MODEL` point at a
GGUF.

`RETRO_QWEN3NEXT_TEST_MODEL` also carries the `qwen35` row's model export:
`base_training_export::a_model_export_of_a_real_hybrid_is_the_run_it_came_from`
trains the last blocks' fused QKV beside the norms, writes the standalone
GGUF, reloads it and asserts the scores are the run's - on the CPU and, where
the build reaches one, on the device. It is the only export case whose trained
set is half-precision, and `exports_model: true` on that row is that
measurement and nothing else.

### `container` - sandboxes against a real daemon

`scripts/test-container.sh`: `retrograd-container`'s `tests/daemon.rs`, which
creates, execs into, writes to and destroys real containers.

This lane depends on a service rather than on the machine, which changes one
rule: when no daemon answers it prints `SKIPPED` and exits **non-zero** (unless
`RETRO_CONTAINER_OPTIONAL=1`). A lane that silently passes because its
prerequisite was missing is worse than no lane - the properties here are
precisely the ones whose absence is invisible:

- **isolation between two leases.** An episode writes a marker and leaves a
  background process; the next episode on the *same* recycled container must see
  neither. If this regresses, a group's members stop being independent samples
  and the GRPO relative baseline measures the leftovers instead of the policy.
  No unit test can prove it - only the runtime can.
- **limits actually applied by the runtime**, not merely requested: the timeout
  kills, `max_output_bytes` cuts on a UTF-8 boundary, a greedy allocation fails
  as a readable *observation* rather than as a broken sandbox.
- **no network by default** - a name lookup fails deterministically.
- **byte-identical observations** across two different containers for the same
  command, which is the reason a container beats `LocalSandbox` for training.
- **the reaper**, and a final count asserting nothing labelled `retrograd.pool`
  survived the suite - including after a test that failed.

The daemon may be Docker Desktop, colima or Podman in Docker-compatible mode
(`DOCKER_HOST`, or the `/var/run/docker.sock` symlink Podman installs); all
three are exercised the same way. The image needs GNU `find` and coreutils
`timeout`, which any Debian-based one has - override with
`RETRO_CONTAINER_TEST_IMAGE`. The lane runs `--test-threads=1`, because the tests
share one daemon and assert on how many containers are labelled as theirs.

Everything decidable *without* a daemon stays in `fast-rust` as unit tests, and
must stay there: the pool's whole policy (backpressure, retirement, "a doubtful
cleanup destroys rather than recycles", prewarming) runs against a fake
`SandboxSource`, the spec's refusals and the reaper's rule are pure functions.
`retrograd-container`'s unit tests create no container and have no side effects.

### `rir-parity` - the generated shaders against the oracle, no model

```sh
scripts/test-rir-parity.sh              # every parity binary
scripts/test-rir-parity.sh out_prod     # a filter, while iterating
```

`rir-runtime`'s device-parity binaries, in **release**, in `target`. Nothing here loads a model or reads the fixture: what
it proves is that the committed artifacts under `generated/rir/` compute on a
real device what the Loop IR interpreter computes on the host.

- `device_parity.rs` - one hand-written case per kernel, on geometries a derived
  harness cannot produce: a view with a gap between rows, a specific tiled or
  blocked schedule, extents that are no multiple of a workgroup. It also carries
  the negative cases (a binding that is not the one prepared, an unmeetable CUDA
  feature) and, where `glslc` is installed, compiles every shader to SPIR-V.
- `family_parity.rs` - the same property **derived** from
  `rir_kernels::registry()`, so a kernel is covered the day it is registered,
  on packed strides, with the accounting that every registered lowering is
  covered, skipped with a reason, or refused in writing by its family. The two
  are complementary, not redundant - one checks the shapes nobody would derive,
  the other checks the kernels nobody wrote a test for.
- `dispatch_plan.rs` - the same property for a **capability** rather than a
  kernel: one kernel executed as several dispatches with a scratch buffer
  between them. Three dispatches return the scan one dispatch returns, which is
  what makes the plan's strides, barriers, grid expressions and scratch
  lifetimes checkable at all. Its timing half - the plan against the three
  single-dispatch scans, row length by row length - stays behind `RIR_TIME=1`,
  like every other timing in this crate.

All three skip themselves, printing why, without `libvulkan`, a GPU or a GLSL
compiler, so the lane is a no-op on a bare CI runner.

**Why this is a lane and not part of `fast-rust`.** The skip rules make these
binaries cost ~0.2 s on a bare runner. They do not skip on a developer machine
with MoltenVK and glslc installed: there they run the whole registry through an
interpreted oracle, which in the fast lane's debug build took **over fifteen
minutes**. Two things keep it bearable, and both are needed:

- the profile - the expensive half is the oracle, not the device (`out_prod` and
  the tiled scan are interpreted loop nests, statement by statement), so the
  lane builds `--release`;
- the parallelism - `every_registered_kernel_agrees_with_the_oracle_on_the_device`
  is *one* `#[test]` walking the whole registry, so libtest has nothing to
  spread. It plans the work without touching a device, then runs it across the
  machine's cores with one `AnyGpu` per worker (149 s sequential, 26 s
  parallel). `RIR_PARITY_THREADS` overrides the worker count.

### GPU lanes (`metal`, `vulkan`, `cuda`)

**Set `RETRO_REQUIRE_GPU_RESIDENT=1` for every GPU-lane invocation below.** It
turns each run's `require_gpu_resident` on, so a training-graph node that falls
back to the CPU fails the preflight instead of running quietly and slowly. This
is a lane property, not a per-run one, which is why it is an environment
variable: `chunked_cross_entropy` is on by default, and its two fused nodes are
exactly the kind of thing that silently lands on the CPU tail for one head
geometry on one backend. A run that sets the field itself keeps the guard
regardless of the environment.

These lanes are not wrapped in a script: they need a runner with the matching
driver and, for `vulkan`/`cuda`, a GGUF model outside the versioned CPU fixture
(see `RETRO_VULKAN_TEST_MODEL`, `RETRO_CUDA_TEST_MODEL`,
`RETRO_FALCON_H1_TEST_MODEL` in `tests/common/mod.rs`). Run the `cargo test`
invocations below directly on such a machine.

| Binary | What it pins |
| --- | --- |
| `backend_devices` | the build links the GPU backend and registers a device (no model) |
| `metal_ops_*` | every hand-written Metal training kernel against the CPU reference, split by op family (no model) |
| `weighted_ce` | the fork's weighted cross-entropy against an analytic reference, CPU and Metal (no model) |
| `lora_metal` | trainable LoRA tensors allocated on the Metal buffer, and a short step updating them |
| `model_offload` | `--device` actually offloads model tensors to the GPU |
| `train_parity` | a full CPU against Metal epoch (train, save, reload) with matching losses |
| `device_memory` | the optimizer path's measured device budget, for an adapter run and for a base one, and what an attached anchor adds to it |
| `base_training_export` | its two `device_resident` cases: a base run's model export and trainable bundle, read off the device, plus the `real_hybrid` model export when `RETRO_QWEN3NEXT_TEST_MODEL` names a file |
| `muon_gefen` | its two GPU cases: the device's Gefen kernels against the F64 oracle, and the agreement between `cap_opt_step_device` and the preflight |
| `gefen_ops` | the two Gefen ops driven directly: the op-level edge cases, and CPU against device on identical inputs (no model) |
| `vulkan_backend_*` | Vulkan registration, isolated ops by family, model offload, LoRA placement, a minimal training step |
| `cuda_backend_*` | CUDA registration, CPU against CUDA op parity by family, model offload, LoRA placement, the training preflight |
| `f16_base_training_*` | base-dtype admission, master copies, rounding, parity, stability and resume on both CPU and the registered GPU |

Each backend lane also carries `{f16,bf16}_adamw_<backend>_kernel_matches_cpu`,
`half_precision_sgd_<backend>_kernel_matches_cpu` and their chained-step
twins: each half-precision update step driven through the op probe with no
model, asserted **equal** to the CPU's rather than close to it, since an
off-by-one-ulp rounding is invisible in a loss and fatal in convergence. The
chained case moves the seed the way a run does.

On Apple hardware the Metal lane is `metal_ops_*`, `lora_metal`, **`fused_ce`
and `scoring_logprobs`** - the last two are not Metal-specific by name, but
they run on whatever GPU is registered: `fused_ce` is the parity coverage for
the Metal `FUSED_SPARSE_CE` kernels, and `scoring_logprobs` is the parity
coverage for the on-device gather of behavior log-probabilities against the
host oracle ([sampling path](../optims/SAMPLING#device-side-target-logprob-extraction)).
These GPU parity cases skip themselves without a GPU device.

```sh
RETRO_REQUIRE_GPU_RESIDENT=1 cargo test --features metal --release \
  --test metal_ops_attention --test metal_ops_elementwise --test metal_ops_loss \
  --test metal_ops_matmul --test metal_ops_optimizers --test metal_ops_ssm \
  --test lora_metal --test fused_ce --test scoring_logprobs \
  -- --test-threads=1
```

`device_memory` and the `device_resident` export cases use the CPU lane's
fixtures. Their GPU cases skip themselves without a device. Run the export
binary separately so its `device_resident` filter applies only to that binary.

```sh
export RETRO_REQUIRE_GPU_RESIDENT=1
export RETRO_CPU_FIXTURE=tests/fixtures/LFM2.5-230M-Q4_K_M.gguf
export RETRO_TINY_FIXTURE=tests/fixtures/retrograd-tiny-qwen2-f32.gguf
cargo test --features metal --test device_memory -- --test-threads=1
cargo test --features metal --test base_training_export -- --test-threads=1 device_resident
cargo test --features metal --test muon_gefen -- --test-threads=1
```

When `RETRO_QWEN3NEXT_TEST_MODEL` is set, run the hybrid model export with
`cargo test --features metal --test base_training_export real_hybrid -- --test-threads=1`.

`muon_gefen` runs whole on both lanes: its seven CPU cases are the algorithm
oracles, and the two GPU ones skip themselves without a device. The GPU oracle
is fed the inputs the GPU run observed, not the CPU run's output. The device
case has no opinion about which backends carry the kernels: it reads
`cap_opt_step_device` and requires the preflight to give the same answer, in
both directions, so landing the step on a new backend cannot leave it asserting
a refusal that no longer happens.

`gefen_ops` is the same algorithm from the other side: the two Gefen ops
driven directly, with no model and no training graph. It is where the edge
cases live, because none of them is reachable through a training step. Every
case runs on the CPU and, when a device is registered, on it; one case runs
identical inputs on both and compares the two kernels. It needs no fixture and
belongs to whichever backend lane is being run:

```sh
cargo test --release --features cuda --test gefen_ops -- --test-threads=1
```

Vulkan and CUDA, whole binaries. Model-dependent Vulkan cases want
`RETRO_VULKAN_TEST_MODEL`; CUDA cases default to the in-repo CPU fixture, and
`RETRO_CUDA_TEST_MODEL` / `RETRO_CUDA_FALCON_H1_TEST_MODEL` select another
architecture and the recurrent regression model. The CUDA reference sequence,
fused cross-entropy and export/resume included, is in
[CUDA status](../cuda/STATUS).

```sh
RETRO_REQUIRE_GPU_RESIDENT=1 cargo test --features vulkan \
  --test vulkan_backend_ops --test vulkan_backend_attention \
  --test vulkan_backend_matmul --test vulkan_backend_loss \
  --test vulkan_backend_ssm --test vulkan_backend_training -- --test-threads=1
RETRO_REQUIRE_GPU_RESIDENT=1 cargo test --features cuda \
  --test cuda_backend_ops --test cuda_backend_matmul --test cuda_backend_loss \
  --test cuda_backend_attention --test cuda_backend_optimizers \
  --test cuda_backend_ssm --test cuda_backend_training -- --test-threads=1
```

The `f16_base_training_*` binaries run on whichever GPU the build registered, beside their CPU
column, and are what a `BASE_DTYPE_TABLE` row for that backend is written from.
They take the generated fixtures rather than a device-specific model, one pair
per storage precision, and ask their questions of each optimizer that writes
one:

```sh
export RETRO_TINY_FIXTURE=tests/fixtures/retrograd-tiny-qwen2-f32.gguf
export RETRO_TINY_F16_FIXTURE=tests/fixtures/retrograd-tiny-qwen2-f16.gguf
export RETRO_TINY_BF16_FIXTURE=tests/fixtures/retrograd-tiny-qwen2-bf16.gguf
export RETRO_TINY_BF16_CONTROL_FIXTURE=tests/fixtures/retrograd-tiny-qwen2-bf16ctl-f32.gguf
cargo test --features cuda \
  --test f16_base_training_admission \
  --test f16_base_training_master \
  --test f16_base_training_parity \
  --test f16_base_training_resume \
  --test f16_base_training_rounding \
  --test f16_base_training_stability \
  -- --test-threads=1 --nocapture
```

`--nocapture` on purpose: the parity and stability cases print what they
measured, per storage, per optimizer and per backend, and those numbers are
what the row publishes.

The model-free Vulkan GDN chunking coverage can be run on its own; it compares
the chunked default, its local adverse-gate fallback and the retained sequential
pipeline against the CPU oracle:

```sh
RETRO_REQUIRE_GPU_RESIDENT=1 cargo test --features vulkan --test vulkan_backend_ssm \
  gated_delta_net_back_vulkan -- --test-threads=1
```

The backward Flash Attention F2 is covered without a model on CUDA and Vulkan.
The cases compare the matrix path against the CPU oracle, the forced scalar
fallback and a repetition, by tolerance (Q/dO are rounded to F16 before MMA):

```sh
RETRO_REQUIRE_GPU_RESIDENT=1 cargo test --features cuda --test cuda_backend_attention \
  flash_attn_back_cuda_ -- --test-threads=1
RETRO_REQUIRE_GPU_RESIDENT=1 cargo test --features vulkan --test vulkan_backend_attention \
  flash_attn_back_vulkan_ -- --test-threads=1
```

The fallbacks can also be forced outside the test with
`GGML_CUDA_FA_BACK_MMA=0` and `GGML_VK_FA_BACK_MMA=0`.

### `test-rir-graph` - RIR coverage on a real training graph

```sh
scripts/test-rir-graph.sh                  # every GPU backend present
scripts/test-rir-graph.sh --backend metal  # one of them
```

`test-rir.sh` judges a kernel in isolation, on the shapes a conformance bench
enumerates. This lane asks the other question: on the graph a model actually
trains, did every node that went native do so for a reason the registry
*declares* - and does every pair whose native has been retired still serve
all of its nodes, since nothing else can.

It loads a model, which is what separates it from `test-rir.sh` and what makes
it slow. The model is the versioned CPU fixture by default, fetched and
checksum-verified like the `cpu-integration` lane's, so the numbers are
reproducible; `RETRO_RIR_TEST_MODEL` overrides it. One process per backend,
because the RIR mode and the backend list are both read once, before the first
context exists.

Each backend is built with `--features <backend>`.
The first build of a variant is expensive; later runs reuse it. CUDA's native
architecture setting and caller `RUSTFLAGS` remain inputs outside the feature
hash; their values must be held constant when comparing timings. The script
adds no CUDA cfg: the root gets it from FFI metadata. CUDA validation requires
a real CUDA machine and the fixture, with counters and no skipped test.

**A lane that skips is a lane that lies**, so `RETRO_REQUIRE_RIR_GRAPH=1` (which
the script sets) turns every reason the test has to step aside - no GPU, no
model, a graph with no registered op - into a failure. Run by hand, the same
test still skips loudly:

```sh
  RETRO_RIR_TEST_MODEL=tests/fixtures/LFM2.5-230M-Q4_K_M.gguf \
  cargo test --features metal --release --test rir_graph_coverage -- --nocapture
```

It publishes the per-site coverage - the number to read before touching a
kernel - and, for a pair whose native is already gone, says so:

```text
rir graph coverage: GGML_OP_ADD           metal  1062/1062 nodes (100 %) rejects=[]           domain=[dtype|shape]
rir graph coverage: GGML_OP_MUL           metal  640/920   nodes (69 %)  rejects=[shape=280]  domain=[dtype|shape]
rir graph coverage: GGML_OP_OUT_PROD      metal  680/736   nodes (92 %)  rejects=[dtype=56]   domain=[dtype|shape]
rir graph coverage: GGML_OP_RMS_NORM_BACK metal  280/280   nodes (100 %) rejects=[]           domain=[none]
rir graph coverage: GGML_OP_RMS_NORM_BACK metal  native retired - the generated variant is the only implementation
```

The `site-retired` row behind that last line comes from
`rir_op_policy.native_retired`, not from `native=0`: a lucky graph produces
`native=0` on a pair whose native kernel is very much still there. On a retired
pair the test then asserts the exit criterion - no declared domain, no native
dispatch, every node served.

### `test-rir` - the RIR promotion lane

```sh
scripts/test-rir.sh                  # every (op, backend) pair, every GPU present
scripts/test-rir.sh --op CUMSUM      # one op, while iterating on its schedule
scripts/test-rir.sh --no-perf        # correctness only, ~10x faster
scripts/test-rir.sh --repeat 5       # more timing passes; the verdict is the median
scripts/test-rir.sh --escalate 0     # do not re-measure an undecided refusal
```

This is the lane that decides whether a generated kernel may replace a
hand-written one ([RIR kernel promotion](../rir/PROMOTION)). It loads no model
and trains nothing. For every pair the generated registry declares dispatchable
on Metal or Vulkan, it builds the fork if needed, runs the op matrix **twice on
the same shapes** - once native, once RIR - asserts the per-site counters, then
times both and prints `native | RIR | ratio`.

**Which GPU it builds for.** The fork is configured with Metal on macOS and
Vulkan everywhere; Metal is *off* elsewhere on purpose, because
`find_library(Foundation)` is a configure **error** on Linux and not a skipped
backend - `-DGGML_METAL=ON` there stops the lane before it compiles anything.
On the Linux GPU box the lane therefore covers Vulkan, and a Metal verdict needs
an Apple machine.

Running both modes is not redundancy. `RETRO_RIR_MODE=off` exercises the native
kernel and nothing else - it is what caught a native Vulkan kernel failing on a
packed-QKV shape while the RIR variant passed every case. A green RIR run says
nothing about the kernel it is supposed to be equivalent to - and, symmetrically,
the counter assertion is what stops a matrix that RIR never encoded from
reading as a green RIR run.

**Where there still is a native kernel.** A pair whose native has been retired
has no second column, and the lane says so rather than keeping the shape of
its output:

```text
== L2_NORM_BACK / metal (policy: prefer_generated, native retired)
    native matrix: - (native retired, no witness left)
    RIR matrix: OK
    -- no differential timing: native is retired
```

The run is skipped rather than attempted, and the reason is worth knowing:
under `off`, `ggml_rir_supports_op` answers false for such a pair, the backend
declines every case, and `test-backend-ops` prints `0/0 tests passed` followed
by a green `OK`. The lane would publish "native matrix: OK" for a matrix that
ran nothing, so it refuses that reading for *any* pair - a matrix green on zero
cases is a failure. What is lost with the differential is the ratio, not the
correctness: the RIR matrix still compares the generated kernel against the
CPU reference, case by case.

The ratio is a **verdict** for a pair the registry has already promoted
(`prefer_generated`): a regression there fails the lane. For a pair still in
`observe_generated` it is printed as `work item` - an open performance item,
which is exactly what that policy means.

The timing pass runs **three times** by default (`--repeat N`) and the verdict
is the **median** of the ratios; the column beside it publishes min-max. One run
is a draw, not a measurement: between 5 and 40 µs per dispatch, two runs of the
same binary differ by up to 12 %, more than twice the 5 % tolerance, so a pair
at parity would be promoted or refused at random
([why the verdict is a median](../rir/PROMOTION#why-the-verdict-is-a-median)).
Each pass re-times both paths back to back, so a machine-wide slowdown moves the
two columns together and cancels.

**A refusal the passes disagree about is not a verdict**: when a promoted
pair's median exceeds the tolerance while at least one pass came in under it,
the lane runs `--escalate N` more passes (six by default) before calling it a
regression. A median whose *best* pass is still over the tolerance is a
regression on every draw and is not escalated. **And an `ok` the passes do not
support is not a win**: a shape prints `parity` when its worst pass crossed the
tolerance, or when its min-max interval contains 1.00 - the shape's own spread
then covers the whole distance to the native kernel, which means the lane
measured its launch floor and not a difference. Neither is a win to claim nor
a regression to fail on, and naming them is the point. The `passes` column
says how many draws produced the row.

**A ratio never leaves its session, and the lane says which one.** The run
opens with a stamp - machine, devices, repo and fork revisions (with `+dirty`
when the tree is dirty), `--repeat`/`--escalate`/`--tolerance` - and the
performance table repeats its identifier. Machine drift of tens of percent has
been measured between two days on the same native kernel and the same shape, so
a ratio quoted without its stamp is not evidence - and neither is a before/after
built from two runs on two days. **To compare two RIR versions, run the lane
twice in the same session and check the native column is stable across the two
passes**; that stability is what makes the two RIR columns comparable.

The matrix itself lives in the fork's own `test-backend-ops`, not in a Rust
lane, because it is the only harness that can build a *view* into a packed
tensor - the shape the probe cannot express and the real graph always sends.
The script drives it; the equivalent by hand is:

```sh
RETRO_RIR_MODE=prefer RETRO_RIR_STATS=1 ./build-rir/bin/test-backend-ops -o L2_NORM_BACK -b MTL0
```

On macOS the Vulkan backend runs through MoltenVK, which the script configures
by detection; by hand it is:

```sh
DYLD_LIBRARY_PATH=/opt/homebrew/lib \
VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json \
  ./build-rir/bin/test-backend-ops -o L2_NORM_BACK -b Vulkan0
```

A pair in `observe_generated` never encodes on its own, so nothing could measure
it; `RETRO_RIR_TEST_PREFER=<OP>` promotes it for one process. It only raises
observe to prefer - a `NATIVE_ONLY` pair has no pipeline and stays unreachable.

A pair may publish **several variants**, arbitrated per shape by the registry's
shape rules, so `rir=N` does not say *what* ran. The lane prints the breakdown,
and it is what to read first when a ratio surprises you:

```text
counters: seen=15 rir=15 native=0 [f32_4d_subgroup_tree_blocked]=14 [f32_4d_serial]=1
```

`native` is not required to be zero. A RIR variant may claim less than its ggml
op - `OUT_PROD` declines a quantized `src0` and a broadcast `src0`, both
legitimate ggml - and the lane checks *why* each fallback happened rather than
that none did. A device reason (`missing_feature`, `pipeline`, `device_grid`,
`device_alignment`) or `wrong_op` / `policy_native` fails the lane, and so does
any fallback the reject reasons do not account for.

A portable-contract reason (`dtype`, `rank`, `shape`, `stride`, `quant_block`,
`integer_range`) is a published domain **only if the registry declared it**.
Each integration lists in `rir_kernels::integrations` the parts of its ggml op
it does not claim, with the reason for each; that list becomes
`rir_op_policy.assumed_domain` and prints on the site line. A fallback outside
it is a node the kernel claimed and did not serve - a regression, and the lane
says so:

```text
counters: seen=193 rir=20 native=173 [f32_4d_serial]=20
coverage: 20/193 nodes claimed (10 %), 173 out of contract (dtype=122 shape=51)
!! fallback outside declared domain (dtype): shape=19
```

That declaration names a *category*, never a set of nodes, so it cannot see a
narrowing **inside** a category it already lists - `dtype` declared for F16 also
excuses a kernel that stops serving an F32. The claimed-node count does see it:
the matrix is a fixed case list, so `rir` is a constant per pair, recorded in
`scripts/rir-domain-baseline.tsv` and compared on every run.

```text
!! domain narrowing: 34 → 32 nodes claimed out of 86
```

The two checks are complementary - the mask says *why* a fallback is legitimate,
the baseline notices *how many* stopped being served. Re-record after a
deliberate domain change:

```bash
scripts/test-rir.sh --no-perf --update-domain-baseline
```

A pair with no recorded row is a note, not a failure (a newly integrated op has
to be able to enter the lane), and a changed `seen` is reported without being
judged - that is the matrix moving under a llama.cpp update, not the kernel.

The rates are collected into a table at the end of the run, next to the
performance one. They answer different questions and neither substitutes for the
other: a pair can be green on every shape and still be unfit for the removal of
its native kernel, because the native remains the only path for what the kernel
never claimed.

```text
== claimed domain (matrix nodes; "declared" = restrictions published by the registry)
pair                  claimed    rate   out of contract     declared
RMS_NORM_BACK/metal   30/30       100 %  -                   none
OUT_PROD/metal        20/193      10 %   dtype=122 shape=51  dtype|shape
```

The matrix enumerates dtypes and broadcasts because it is a conformance bench;
a model samples them. So this table says what the kernel *would* refuse, and
`rir_graph_coverage` above says what it actually refuses on a real graph - the
two numbers can differ widely and both be true; only the second is the
condition on removing a native kernel.

The same counters line carries `ggml-rir: selftest selection=0x0` - the
selection rule replayed on synthetic tables inside the process under test
(priority, policy veto, tie order, shape rules). The lane fails on anything but
`0x0`.

#### The short loop underneath it

```sh
RIR_TIME=1 cargo test --release -p rir-runtime --test device_timing -- --nocapture
```

`rir-runtime`'s `tests/device_timing.rs` times the **generated shader alone**,
on a device, without ggml and without rebuilding the fork - seconds instead of
minutes ([level 1](../rir/PROMOTION#level-1-the-shader-alone)). It lowers and
emits the kernel in-process from a `Schedule` written in the test, so trying
another schedule is a one-line edit; it is the loop to work in while a kernel is
still being shaped. It is opt-in (`RIR_TIME`) because a timing number has no
business failing a correctness lane.

It measures RIR against RIR and nothing else. **No promotion is decided here** -
that needs the native kernel on the same shapes, which only `test-rir.sh` runs.

#### The op census - which kernel to write next

```sh
RETRO_RIR_CENSUS=1 RETRO_RIR_MODE=prefer \
RETRO_RIR_TEST_MODEL=/path/to/model.gguf \
  cargo test --features metal --release --test rir_graph_coverage -- --nocapture the_backward_graph_census
```

The two lanes above are about the ops RIR **already covers**. The census is
about the ones it does not: it walks every node of every graph a real training
step computes and reports, per `(ggml_op, backend)`, the node count, the bytes
read and written, and up to six destination shapes
([choosing the next kernel](../rir/PROMOTION#choosing-the-next-kernel)). That
is what ranks the candidates for the next kernel; the site counters structurally
cannot, because an unregistered op never reaches a site.

`RETRO_RIR_CENSUS` is latched at the first graph, so it has to be in the
environment before the process starts - a test cannot turn it on for itself. The
same rows also print at process exit, next to the `RETRO_RIR_STATS` lines.

It reports **work, not time**. Timing a node would need a synchronization per
node, whose fixed submission cost on macOS exceeds most nodes and would flatten
the ranking it exists to produce. The census hands the shapes to `test-rir.sh`,
which times them in isolation.

## Continuous integration

`.github/workflows/ci.yml` runs on demand (`workflow_dispatch`), CPU-only, on
`ubuntu-latest`: no GPU, no model fixture. It runs `fast-rust` and
`fast-python`, plus `cargo clippy --all-targets -- -D warnings` and
`cargo doc --no-deps` (with `RUSTDOCFLAGS=-D warnings`) over the same three
CPU package selections as `fast-rust`, so they reuse its `retrograd-ffi`
variant instead of configuring llama.cpp again for the root's `platform-gpu`
default, and
`ruff check` / `ruff format --check`. It builds the llama.cpp submodule from a
clean checkout, which is what makes `RETRO_STRICT_LLAMA`'s "in CI" half of its
own description true (`crates/retrograd-ffi/build.rs` reads the `CI` env var
GitHub Actions sets, no extra flag needed). The GPU lanes (Metal, Vulkan, CUDA)
are **not** wrapped - they need real hardware - and are run by hand before a PR,
per the table in [Tests and validation](./notice).

## Everything at once - audit only, not a lane

```sh
cargo test --workspace --all-targets -- --list
```

Forces compilation of every binary and backend combination (~2 min cold).
Use to audit what exists, not as a routine check.

## Coverage

```sh
cargo llvm-cov --workspace --lib --summary-only
```

Rust library code only (~60% lines) - no `tests/*.rs` integration binaries, no
C++, no PyO3 binding. Treat it as one lane's report, not overall project
coverage.

## Known gaps

- GPU-lane scripts (`metal`, `vulkan`, `cuda`) are not wrapped yet.
- `retrograd-engine`, `retrograd-agent::policy`, and the PyO3 binding have
  little to no dedicated unit coverage.
- Two checkpoint continuity tests remain `#[ignore]`d pending an agreed
  numerical tolerance.

`causal_decision_template` (fast Rust lane) compares standalone Jinja rendering
with the original chat templates under both thinking modes. The causal case
of `decision_training` (CPU integration lane) covers hard and soft letter
targets, boolean order, calibration, a standalone base export and the local
teacher CLI. `fused_ce` covers sparse K=52 and K=64 against the dense oracle.
