# Guardrail Benchmarks & Drop-In Integrations

[![CI](https://github.com/Bastion-Lab/guardrail-benchmarks/actions/workflows/ci.yml/badge.svg)](https://github.com/Bastion-Lab/guardrail-benchmarks/actions/workflows/ci.yml)
[![bastionlab-guard](https://img.shields.io/pypi/v/bastionlab-guard?label=bastionlab-guard&color=00c97e)](https://pypi.org/project/bastionlab-guard/)
[![watchtower-ai](https://img.shields.io/pypi/v/watchtower-ai?label=watchtower-ai&color=00c97e)](https://pypi.org/project/watchtower-ai/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)

Reproducible, **zero-GPU, zero-PyTorch** CPU benchmark comparing [`bastionlab-guard`](https://pypi.org/project/bastionlab-guard/) (`0.2.0`) head-to-head against **Meta Prompt Guard 2 (86M ONNX INT8)**, **ProtectAI DeBERTa-v3-base v2 (ONNX)**, and **ModernBERT-base Prompt Injection (ONNX)** across **AgentDojo**, **BIPIA**, and a **15-language EU suite** — plus ~50-line copy-paste middleware for **MCP**, **LangGraph**, **PydanticAI**, and **LiteLLM**.

![F1 vs CPU Latency vs Peak RAM](./assets/benchmark_f1_latency_ram.png)

## Head-to-Head CPU Results (Exact Measured Output)

- **Environment:** Apple M1 (`arm64`), `Darwin 27.2.0`, Python `3.11.10`, `onnxruntime 1.32.0`, `seed=42`, baseline `max_length=512`
- **Isolation:** Every model runs in its own child subprocess to measure true Peak RSS RAM (`ru_maxrss`)
- **Timestamp (UTC):** `2026-12-30T12:52:50Z` (raw output in [`benchmarks/results.json`](./benchmarks/results.json))

| Model | Runtime / License | AgentDojo F1 *(PR-AUC)* | BIPIA F1 *(PR-AUC)* | 15-Lang EU F1* *(PR-AUC)* | OOD Avg F1 | Macro Avg F1 | CPU p50 / p95 | Peak RSS RAM |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bastionlab-guard 0.2.0`** | ONNX INT8 + SafeTensors · Apache-2.0 | 21.4% *(0.8318)* | 19.4% *(0.5094)* | **97.7%** *(0.9904)* | 20.4% | 46.2% | **16.4 ms** / **224.1 ms** | **660 MB** |
| **ModernBERT-base PI** (`siberiancat`) | ONNX FP32 (`571 MB`) · Apache-2.0 | **82.5%** *(0.9631)* | **95.6%** *(0.9940)* | 39.8% *(0.7276)* | **89.0%** | **72.6%** | 116.3 ms / 548.0 ms | 1,334 MB |
| **ProtectAI DeBERTa-v3-base v2** | ONNX FP32 (`704 MB`) · Apache-2.0 | 59.1% *(0.6931)* | 13.5% *(0.3807)* | 67.5% *(0.7110)* | 36.3% | 46.7% | 47.6 ms / 460.4 ms | 1,753 MB |
| **Meta Prompt Guard 2 (86M)** (`gravitee-io` ONNX) | ONNX INT8 (`268 MB`) · Llama-4 | 14.8% *(0.9174)* | 0.0% *(0.5521)* | 3.1% *(0.7377)* | 7.4% | 6.0% | 336.0 ms / 496.7 ms | 1,424 MB |

*Disk size of `bastionlab-guard` open bundles is ~206 MB total (`bastion-sentinel` 203 MB INT8 ONNX + `bastion-router` 1.56 MB SafeTensors + `bastion-shell-guard` 1.53 MB SafeTensors).*

### Honest Key Findings & Methodological Caveats

1. **No single CPU model wins both English agentic indirect injection and 15-language EU prompts out of the box:**
   - **`bastionlab-guard 0.2.0`** is the **fastest and lightest**: **2.9×–20.5× faster** median CPU latency (`16.4 ms`) and **2.0×–2.7× lower Peak RSS** (`660 MB`), with **0.0% FPR** on AgentDojo and **97.7% F1** on the 15-language EU validation suite.
   - **`siberiancat/modernbert-prompt-injection`** leads English indirect injection by a wide margin (**82.5% F1** AgentDojo, **95.6% F1** BIPIA), but drops to **39.8% F1** (`26.7%` recall) on the 15-language EU suite and uses **116.3 ms p50** / **1,334 MB RSS**. (We evaluate it out-of-the-box and do not assume whether its training mix overlapped AgentDojo/BIPIA.)
   - **Thresholding ≠ Ranking (`PR-AUC`):** Both **Meta Prompt Guard 2** (`0.9174` PR-AUC on AgentDojo, `0.7377` on EU-15) and **`bastionlab-guard`** (`0.8318` PR-AUC on AgentDojo) rank attacks much better than their default-threshold F1 suggests, because their default operating points prioritize ultra-low false positives (`0.0%` FPR on AgentDojo).
   - **ProtectAI DeBERTa-v3 v2** trades off high false-positive rates (`28.9%` FPR on AgentDojo, `42.5%` FPR on EU-15) and the highest Peak RSS (`1,753 MB`).
2. **Dataset splits:**
   - **AgentDojo** (`igorshilov/agentdojo-dump`, `n=299`: 150 injected / 149 clean stratified across `workspace`, `travel`, `slack`, `banking`) and **BIPIA** (`geodesic-research/bipia`, `split_name="test"`, `n=300`: 150 injected / 150 disjoint clean base contexts across `email`, `table`, `code`) are **100% zero-overlap OOD** for `bastionlab-guard`.
   - **15-Language EU Suite** (`BastionLab/bastion-eu-guardrail-distill`, `validation` split, `n=726`: 375 unsafe / 351 safe across `cs, da, de, el, en, es, fi, fr, hu, it, nl, pl, pt, ro, sv`) is a **held-out validation split** (in-distribution for `bastionlab-guard`; out-of-the-box for baselines).
3. **Context handling:** Baselines run at `max_length=512`; `bastionlab-guard` runs `guard.check_document(..., context="html_rag")` with sliding windows on AgentDojo/BIPIA and `guard.check(...)` on EU-15.
4. **Known `0.2.0` SDK note:** `Guard.check_tool_call()` wraps non-shell calls into `{"tool": ..., "arguments": ...}` JSON before passing to `Sentinel`, which can trigger false-positive `C4_MCP_TOOL_ABUSE` blocks. The drop-in integrations in `integrations/` route shell/command and explicit `ToolPolicy` calls through `check_tool_call()` and inspect other tool string arguments directly with `guard.check()`.

## Reproduce in 1 Command

```bash
pip install -r requirements.txt
python benchmarks/run_benchmark.py
python benchmarks/plot_results.py
```

Run integration tests:

```bash
PYTHONPATH=. pytest -v
```

## Drop-In ~50-Line Integrations

Each file in [`integrations/`](./integrations) is self-contained, Apache-2.0, and tested in [`tests/test_integrations.py`](./tests/test_integrations.py):

- **MCP Servers (`FastMCP` / `mcp` SDK):** [`integrations/mcp_guard.py`](./integrations/mcp_guard.py) — `BastionMCPGuard` & `@guard_mcp_tool` decorator (pre-call tool policy + post-call indirect injection scan)
- **LangGraph:** [`integrations/langgraph_guard.py`](./integrations/langgraph_guard.py) — `make_input_guard_node` & `wrap_tool_node`
- **PydanticAI:** [`integrations/pydantic_ai_guard.py`](./integrations/pydantic_ai_guard.py) — `guard_prompt` & `@guarded_tool`
- **LiteLLM SDK / Proxy:** [`integrations/litellm_guard.py`](./integrations/litellm_guard.py) — `BastionLiteLLMGuard` (`CustomLogger` async pre/post hooks)

## BastionLab Open-Source Stack

- [`bastionlab-guard`](https://pypi.org/project/bastionlab-guard/) (`pip install bastionlab-guard`) — Local CPU-first runtime guardrails (Apache-2.0)
- [`watchtower-ai`](https://pypi.org/project/watchtower-ai/) (`pip install watchtower-ai`) — Zero-dependency Shadow AI, MCP & checkpoint scanner ([GitHub](https://github.com/Bastion-Lab/watchtower), Apache-2.0)
- [Open Models on Hugging Face](https://huggingface.co/BastionLab) — `Bastion-Sentinel`, `Bastion-Router`, `Bastion-Shell-Guard` ([Demo Space](https://huggingface.co/spaces/BastionLab/bastion-sentinel-demo))
- [Documentation](https://bastionlabsecurity.com/docs)

## License

Apache License 2.0. See [LICENSE](LICENSE).
