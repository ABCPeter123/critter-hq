# Local Qwen Runtime Evaluation: Ollama, oMLX, and Splash

**Prepared:** 2026-12-30  
**Scope:** whether oMLX or Splash can replace Ollama as the local Qwen runtime for CritterHQ, with a focus on speed and integration.  
**Evidence status:** source and published benchmark review completed; no apples-to-apples runtime benchmark could be executed on this host.

## Executive finding

There is no defensible measured winner for this CritterHQ machine from this investigation. This workspace runs on Windows; oMLX requires Apple Silicon and macOS 15+, while Splash is an Apple Silicon Metal runtime. Neither can run on this host. The current local Qwen endpoint at `127.0.0.1:8081` and an Ollama endpoint at `127.0.0.1:11434` also did not answer the probes, and Windows denied hardware inventory through WMI. Thus there are no local speed, memory, or quality measurements to report.

For a supported Apple Silicon Mac, the published Splash results reviewed here show higher single-request decode and prompt-processing performance than the other engines in its stated test set, and substantial throughput under concurrency. They are vendor/repository-reported results on an M5 Pro 48 GB, not results for this machine or necessarily the same Qwen weights CritterHQ uses. oMLX has a more directly relevant operational advantage for agent workloads that revisit long prompt prefixes: it persists KV cache blocks to SSD and offers continuous batching. Its headline numbers on its website use a much larger M3 Ultra 512 GB and different models, so they cannot be compared numerically to Splash's M5 Pro results.

**Recommendation:** do not select either as an Ollama replacement for the Windows CritterHQ host. Keep the current llama.cpp backend there. If the target runtime host is an Apple Silicon Mac, evaluate Splash first for raw Qwen speed and oMLX first when repeated long-context agent turns, multi-model serving, or its cache behavior matter. Measure both with the exact same model family, quantization, context, sampling, prompt set, and client before choosing. The existing CritterHQ backend is llama.cpp, not Ollama, so the real replacement comparison for this app is against its current llama-server configuration as well as any Ollama baseline.

## What CritterHQ currently runs

- `critter_hq/runners/qwen_native.py` sends OpenAI-style `POST /chat/completions` calls to the configured local base URL and implements its own bounded tool-calling loop. The model and URL are configurable through `QWEN_LOCAL_MODEL` and `QWEN_LOCAL_BASE_URL`, with policy defaults.
- `critter_hq/runners/cli_runner.py` defines the shared Qwen launcher as `E:\workspace\orca-qwen-sandbox\start_shared_qwen.py`; this checkout does not own that launcher. `qwen_server.py` manages that launcher and identifies the Windows llama-server process by its port-8081 command line.
- README describes local Qwen as llama.cpp-backed. Ollama is not the currently wired runtime. Repointing the base URL alone could be enough for basic text inference if an engine serves the needed OpenAI-compatible schema, but it would not supply CritterHQ's Windows start/stop lifecycle, process detection, model naming, tool-call compatibility, image handling, or cache semantics.
- oMLX advertises OpenAI-compatible `/v1/chat/completions`, Qwen-family tool call support, and MLX-format models. Splash documents an HTTP server and model-specific packaged weights/kernels. API compatibility is promising but is not proof that CritterHQ's complete tool-call and vision payloads behave identically.

## Runtime comparison

| Area | Ollama | oMLX | Splash |
| --- | --- | --- | --- |
| Supported platform | Cross-platform, including Windows | Apple Silicon, macOS 15+ | Apple Silicon / Metal (verify exact supported chip and model package) |
| Model/runtime packaging | Broad model catalog; GGUF and supported model packages | MLX model format | Model-specific Splash package, kernels, and draft model; not a generic drop-in for arbitrary GGUF |
| API fit | Common local API and OpenAI-compatible interfaces | OpenAI and Anthropic endpoints advertised | HTTP server; OpenAI-compatible agent integration should be validated for this client |
| Main performance mechanism | General-purpose serving and model support | MLX, continuous batching, reusable/persisted SSD KV cache | Model-shaped fused Metal kernels plus DFlash 2 speculative decoding |
| Best-fit workload hypothesis | Portability and existing Ollama ecosystem | Multi-turn agent tasks with recurring long prefixes or concurrent requests | Highest raw decode/prefill for specifically supported models |
| CritterHQ host fit | Potential Windows candidate, though not the current runtime | Not runnable on this Windows host | Not runnable on this Windows host |
| Operational issue for CritterHQ | Would require switching from llama-server and reconciling lifecycle/model config | Requires a Mac service host and lifecycle adapter; MLX model conversion/download | Requires a Mac service host, supported Splash model package, and lifecycle adapter |

## Published performance evidence

### Splash

The reviewed Splash repository reports measurements on an M5 Pro with a 16-core GPU and 48 GB unified memory, using selected SPEED-Bench coding prompts over HTTP and a 1,024-token output limit. It reports:

| Reported metric | Qwen3.6-35B-A3B | Qwen3.8-27B |
| --- | ---: | ---: |
| Short-prompt decode | 210 tok/s (1.7× next-fastest measured) | 74 tok/s (2.0×) |
| 32K prompt prefill | 2,011 tok/s (1.3×) | 363 tok/s (1.2×) |
| Cached 32K replay TTFT | 123 ms (6.6×) | 282 ms (7.3×) |
| Aggregate decode, 4 concurrent short requests | 357 tok/s (2.0×) | 170 tok/s (3.9×) |

The repository says Splash led at every tested prompt length and notes a larger advantage under load. It attributes the design to a model-specific DFlash 2 draft, fused shape-specific Metal kernels, and a per-machine memory plan. The underlying project exposes caveats: the results are for selected prompts and specific model builds, and Splash packages are model-specific. They should not be treated as a universal speed multiplier for a different Qwen release, quantization, Mac, context length, or CritterHQ tool-calling loop.

### oMLX

The oMLX homepage reports results on an M3 Ultra with 512 GB unified memory. For Qwen3.5-122B-A10B-4bit it reports 56.6 generated tok/s at 1K context, 42.4 tok/s at 32K, and 190.2 aggregate tok/s at eight concurrent requests (3.36× its single-request result). For Qwen3-Coder-Next-8bit it reports 58.7 tok/s at 1K, 45.1 tok/s at 32K, and 243.3 aggregate tok/s at eight requests (4.14×).

These are not comparable to Splash's table: the hardware and models differ, and batching level differs. oMLX says it persists KV blocks to SSD and can reuse prefixes across requests and server restarts. That could reduce repeated-prefill time for CritterHQ's multi-turn work, but the benefit depends on matching prefixes, cache settings, memory/storage, and actual prompt construction. It is not equivalent to a general decode-speed advantage.

### Independent published comparison (Ollama vs oMLX)

A community report describes one MacBook Air M5 with 32 GB, Ollama 0.30.10 vs oMLX 0.4.4, and nominally corresponding Qwen3.6-35B-A3B 4-bit model builds. It reports 43.5 vs 55.5 tok/s generation (oMLX +28%) and daily-task totals around 12.5 vs 10.1 seconds. Its Ollama TTFT was not captured because that Qwen stream used a response field the benchmark client did not parse. This is useful directional evidence, but not a controlled conclusion for CritterHQ: versions, quant formats/builds, client behavior, and the report's own quality-task results introduce uncertainty. Treat it as one independently reported setup, not a general Ollama-to-oMLX factor.

## Speed interpretation for CritterHQ

Raw generated tokens per second is only one part of a coding-agent turn. CritterHQ repeatedly sends requests as it reads files, makes tool calls, and receives tool results. Total wall time includes:

1. Server/model cold start and model residency.
2. Prompt prefill and time to first token (especially after large tool outputs).
3. Decode throughput and generated reasoning/output length.
4. Tool-call formatting reliability and any retry/fallback turns.
5. Cache reuse for shared prefixes and cache invalidation after tool results.
6. Concurrent request scheduling, memory pressure, and queue delay.
7. End-to-end task success and number of agent iterations.

A runtime can win short-prompt decode and still lose a realistic task due to cold loading, unsupported tool calls, a mismatched model package, lower context capacity, or extra retries. Compare complete CritterHQ task duration and success alongside server microbenchmarks.

## Compatibility and migration risks

- **Platform boundary:** this Windows host cannot run the Apple-only engines. A Mac-hosted inference server could be used remotely if network access, authentication, and latency are acceptable, but that is a different architecture and was not tested.
- **Model identity:** use the same Qwen architecture/revision and as-close-as-possible quantization for a fair test. A Splash-specific package or MLX conversion may differ from the existing llama.cpp GGUF. Comparing different model sizes or quantization confounds the engine comparison.
- **Tool calling:** CritterHQ depends on structured tool calls. Verify `tool_calls`, arguments, stop reasons, token accounting, malformed JSON behavior, and long tool-result turns against the exact installed server/API version.
- **Thinking and templates:** current runner sends `chat_template_kwargs` to disable thinking in selected turns and uses `cache_prompt`. Engines may ignore or interpret these differently. Verify effective reasoning mode, cache flags, and generated output lengths.
- **Vision:** current Qwen native runner can send attached images as OpenAI `image_url` parts. Check each backend/model's multimodal support and payload format; text API compatibility alone is insufficient.
- **Lifecycle:** current `qwen_server.py` finds and controls a specific Windows llama-server/launcher process. A Mac backend requires remote health/status/start/stop handling or a separate service supervisor. Do not let a backend swap silently kill or start unrelated processes.
- **Server concurrency:** Splash's published result emphasizes four-way concurrency; oMLX advertises continuous batching. CritterHQ's current local Qwen path is described as serialized by a GPU lock. A single-request benchmark does not show the value of batching unless application-level serialization is also measured or deliberately changed.
- **Dependencies and project invariant:** AGENTS.md requires zero external runtime dependencies. A Mac inference service can remain outside the Python runtime, but bringing MLX into CritterHQ itself would violate the lightweight boundary unless the architecture is explicitly changed.

## Recommended benchmark protocol on a supported Mac

### A. Record the environment

Record exact Mac model/chip/GPU, unified memory, macOS build, power mode, free disk space, runtime versions/commits, model repository and revision, quantization, model file hashes, context limit, KV format, and server flags. Keep only one server/model loaded at a time. Do not compare results from different machines as if they were a head-to-head test.

### B. Make the server comparison fair

Test three configurations where technically possible: current llama.cpp server (CritterHQ baseline), Ollama, and each supported candidate (oMLX and Splash). Use identical weights if all accept them; otherwise label the result as a runtime-plus-model-package comparison and report the exact formats. Pin one context limit, temperature 0, the same prompt/tokenizer and exact output cap, and disable or consistently configure reasoning. Confirm token counts from the server or a shared tokenizer rather than assuming output text length equals token count.

### C. Run microbenchmarks

For each engine and each prompt size (about 1K, 8K, 32K, and the largest context used in real CritterHQ work):

- Cold server/model start: first response latency, first token latency, load time, peak memory.
- Decode: warm-up then at least 5 measured runs with a fixed 512-token output, reporting median and p90 tok/s and end-to-end time.
- Prefill: fixed 20–50 output tokens with exact input sizes; report cold prefill and repeated-prefix replay separately.
- Cache: exact prompt replay and realistic small prompt suffix changes; report TTFT and total time for both.
- Concurrency: 1 and 4 parallel clients with a fixed workload; measure aggregate tokens/s, per-request latency, failures, and memory.
- Stability: run a 30-minute representative request loop, track errors, process restarts, memory growth, and thermal/power mode if available.

Use ABBA order (A, B, B, A) per block or randomized order with cooldowns to reduce thermal and order bias. Preserve raw JSON/CSV and command lines. Repeat the whole block at least three times. Publish medians plus spread, not only the best result.

### D. Run CritterHQ end-to-end tasks

Run the same fixed prompt suite through CritterHQ's actual `execute_native_qwen` client: short code question; 8K/32K context read-only question; tool-call task with 3–5 tool turns; edit plus focused tests; and repeated multi-turn task with shared prefixes. Use the same timeout, `max_turns`, tools, workspace snapshot, and task prompt. Capture total duration, TTFT per model turn, input/output tokens, tool calls, malformed-call retries, errors, files changed, test result, and blind task-quality score. Run each task at least 5 times per engine, reset workspace for edits, alternate order, and avoid concurrent unrelated inference.

### E. Choose with a weighted result

Report separate winners for decode, prefill/TTFT, cache replay, concurrency, memory, reliability, and end-to-end task completion. If the target is one user at a time, weight p50/p90 task time and correctness more heavily than aggregate throughput. If many offices share one server, weight concurrency and queue latency. Require no regression in structured tool-call success or task quality before calling a runtime faster in practice.

## What was and was not tested here

- Read the local AGENTS.md instructions, README, and the listed Qwen lifecycle/native runner and policy slices.
- Probed `http://127.0.0.1:8081/v1/models` and `http://127.0.0.1:11434/api/tags`; both timed out within the probe window.
- Confirmed `llama-server.exe` and Python are discoverable on PATH. The `ollama` command was not discoverable.
- Attempted Windows WMI hardware inventory; access was denied. No CPU/GPU/RAM claims are made.
- Reviewed current public Splash project performance and design notes, oMLX platform/API/performance claims, and one third-party Ollama/oMLX benchmark report.
- Did not install a runtime, download model weights, launch a server, or run any inference/throughput/quality benchmarks. No candidate benchmark numbers in this report are measured results from this workspace.

## Bottom line

Splash currently has the strongest published raw-speed signal for supported Apple Silicon Qwen packages. oMLX has a compelling cache and batching design for repeated agent work, plus a published same-machine example showing a moderate decode lead over Ollama. Neither evidence set answers whether it is faster than CritterHQ's actual llama.cpp setup on this Windows machine. The next useful step is to identify the intended inference host. If it is a Mac, run the pinned benchmark protocol above against the exact current model and CritterHQ task loop; if it is Windows, evaluate Windows-capable runtimes instead of oMLX/Splash.

## Sources

- Splash repository, support/design and published M5 Pro benchmark table: https://github.com/tsang/splash-inference
- oMLX project, platform requirements, API, cache/batching design and published benchmark tables: https://omlx.ai/
- Third-party Ollama vs oMLX benchmark report (MacBook Air M5 32 GB; author-reported method and caveats): https://github.com/henrywang/mac-llm-bench/blob/main/REPORT.md
- CritterHQ local integration inspected: `critter_hq/runners/qwen_native.py`, `critter_hq/runners/qwen_server.py`, `critter_hq/runners/cli_runner.py`, `critter_hq/core/policy.py`, and `README.md`.
