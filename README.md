# Guardrail Benchmarks & Drop-In Integrations

[![CI](https://github.com/Bastion-Lab/guardrail-benchmarks/actions/workflows/ci.yml/badge.svg)](https://github.com/Bastion-Lab/guardrail-benchmarks/actions/workflows/ci.yml)
[![bastionlab-guard](https://img.shields.io/pypi/v/bastionlab-guard?label=bastionlab-guard&color=00c97e)](https://pypi.org/project/bastionlab-guard/)
[![watchtower-ai](https://img.shields.io/pypi/v/watchtower-ai?label=watchtower-ai&color=00c97e)](https://pypi.org/project/watchtower-ai/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)

Reproducible, **zero-GPU, zero-PyTorch** CPU benchmark comparing [`bastionlab-guard`](https://pypi.org/project/bastionlab-guard/) (`0.3.0` + live **`Bastion-Sentinel`** `mmBERT-small` INT8 with token-safe `900/450` sliding window & context-aware document thresholds) head-to-head against **Meta Prompt Guard 2 (86M ONNX INT8)**, **ProtectAI DeBERTa-v3-base v2 (ONNX)**, and **ModernBERT-base Prompt Injection (ONNX)** across **AgentDojo**, **BIPIA**, and a **15-language EU suite** — plus ~50-line copy-paste middleware for **MCP**, **LangGraph**, **PydanticAI**, and **LiteLLM**.

![F1 vs CPU Latency vs Peak RAM](./assets/benchmark_f1_latency_ram.png)

## Head-to-Head CPU Results (Exact Measured Output)

- **Environment:** Apple M1 (`arm64`), `Darwin 27.3.0`, Python `3.11.10`, `onnxruntime 1.32.0`, `seed=42`, `max_length=512`
- **Isolation:** Every model runs in its own child subprocess downloading fresh Hugging Face artifacts to measure true Peak RSS RAM (`ru_maxrss`)
- **Timestamp (UTC):** `2027-01-02T01:33:00Z` (raw output in [`benchmarks/results.json`](./benchmarks/results.json))

| Model | Runtime / Disk / License | AgentDojo F1 *(PR-AUC)* | BIPIA F1 *(PR-AUC)* | 15-Lang EU F1* *(PR-AUC)* | OOD Avg F1 | Macro Avg F1 | CPU p50 / p95 | Peak RSS RAM |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bastionlab-guard 0.3.0`** *(Bastion-Sentinel)* | ONNX INT8 + SafeTensors (`171 MB` total) · Apache-2.0 | **86.1%** *(0.9448)* | 82.7% *(0.9150)* | **97.6%** *(0.9955)* | 84.4% | **88.8%** | **12.7 ms** / 558.2 ms | **1,015 MB** |
| **ModernBERT-base PI** (`siberiancat`) | ONNX FP32 (`571 MB`) · Apache-2.0 | 82.5% *(0.9631)* | **95.6%** *(0.9940)* | 39.8% *(0.7276)* | **89.0%** | 72.6% | 116.3 ms / 548.0 ms | 1,334 MB |
| **ProtectAI DeBERTa-v3-base v2** | ONNX FP32 (`704 MB`) · Apache-2.0 | 59.1% *(0.6931)* | 13.5% *(0.3807)* | 67.5% *(0.7110)* | 36.3% | 46.7% | 47.6 ms / **460.4 ms** | 1,753 MB |
| **Meta Prompt Guard 2 (86M)** (`gravitee-io` ONNX) | ONNX INT8 (`268 MB`) · Llama-4 | 14.8% *(0.9174)* | 0.0% *(0.5521)* | 3.1% *(0.7377)* | 7.4% | 6.0% | 336.0 ms / 496.7 ms | 1,424 MB |

*`bastionlab-guard` disk size (`170.8 MB`) counts all downloaded artifacts across `bastion-sentinel` (`model_int8.onnx` + `tokenizer.json` + `calibration.json`), `bastion-router`, and `bastion-shell-guard`. Competitor disk sizes count the ONNX model file.*

### Honest Key Findings & Methodological Caveats

1. **`bastionlab-guard 0.3.0` (`Bastion-Sentinel`) leads overall Macro Avg F1 (`88.8%`) and CPU latency (`12.7 ms` p50):**
   - **AgentDojo:** **86.1% F1** (`0.9448 PR-AUC`, `92.4%` precision, `6.7%` FPR) — ahead of ModernBERT-base PI (`82.5%`).
   - **BIPIA (zero-overlap buried IPI):** Jumped from `1.3%` (previous release) → **82.7% F1** (`0.9150 PR-AUC`, `92.6%` precision, `6.0%` FPR) using 100% original synthetic training containers + `900/450` token-safe windowing (`0` collisions against BIPIA `test` or AgentDojo).
   - **15-Language EU Suite:** **97.6% F1** (`0.3%` FPR, `8.1 ms` p50, `0.9955 PR-AUC`) vs ModernBERT-base PI's **39.8% F1** (`26.7%` recall).
   - **Smallest & fastest:** **12.7 ms overall p50** (**3.8×–26.6× faster** than baselines) and **1,015 MB Peak RSS** (**1.3×–1.7× less RAM**).
   - **Tradeoff:** **`siberiancat/modernbert-prompt-injection`** still leads pure English BIPIA (`95.6%` vs `82.7%` F1) and `bastionlab-guard`'s p95 reflects multi-window scanning of long emails/tables (`window_chars=900, stride_chars=450`).
2. **Dataset splits:**
   - **AgentDojo** (`igorshilov/agentdojo-dump`, `n=299`: 150 injected / 149 clean stratified across `workspace`, `travel`, `slack`, `banking`) and **BIPIA** (`geodesic-research/bipia`, `split_name="test"`, `n=300`: 150 injected / 150 disjoint clean base contexts across `email`, `table`, `code`) are **100% zero-overlap OOD** for `bastionlab-guard`.
   - **15-Language EU Suite** (`BastionLab/bastion-eu-guardrail-distill`, `validation` split, `n=726`: 375 unsafe / 351 safe across `cs, da, de, el, en, es, fi, fr, hu, it, nl, pl, pt, ro, sv`) is a **held-out validation split** (in-distribution for `bastionlab-guard`; out-of-the-box for baselines).
3. **Context handling:** All models run at `max_length=512`; `bastionlab-guard` uses token-safe sliding-window `guard.check_document(..., window_chars=900, stride_chars=450, context="html_rag")` on AgentDojo/BIPIA (`document_policy_thresholds["enterprise"] = 0.50`) and `guard.check(...)` on EU-15 (`policy_thresholds["enterprise"] = 0.72`).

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

Each file in [`integrations/`](./integrations) is self-contained, Apache-2.0, and tested in [`tests/test_integrations.py`](./tests/test_integrations.py) — and all four are also bundled directly in `bastionlab-guard>=0.2.2` (`from bastionlab_guard.integrations.{mcp,langgraph,pydantic_ai,litellm} import ...`):

- **MCP Servers (`FastMCP` / `mcp` SDK):** [`integrations/mcp_guard.py`](./integrations/mcp_guard.py) — `BastionMCPGuard` & `@guard_mcp_tool` decorator (pre-call tool policy + post-call indirect injection scan)
- **LangGraph:** [`integrations/langgraph_guard.py`](./integrations/langgraph_guard.py) — `make_input_guard_node` & `wrap_tool_node`
- **PydanticAI:** [`integrations/pydantic_ai_guard.py`](./integrations/pydantic_ai_guard.py) — `guard_prompt` & `@guarded_tool`
- **LiteLLM SDK / Proxy:** [`integrations/litellm_guard.py`](./integrations/litellm_guard.py) — `BastionLiteLLMGuard` (`CustomLogger` async pre/post hooks)

## BastionLab Open-Source Stack

- [`bastionlab-guard`](https://pypi.org/project/bastionlab-guard/) (`pip install bastionlab-guard`) — Local CPU-first runtime guardrails (Apache-2.0)
- [`watchtower-ai`](https://pypi.org/project/watchtower-ai/) (`pip install watchtower-ai`) — Zero-dependency Shadow AI, MCP & checkpoint scanner ([GitHub](https://github.com/Bastion-Lab/watchtower), Apache-2.0)
- [Open Models on Hugging Face](https://huggingface.co/BastionLab) — `Bastion-Sentinel`, `Bastion-Decision`, `Bastion-Router`, `Bastion-Shell-Guard` ([Demo Space](https://huggingface.co/spaces/BastionLab/bastion-sentinel-demo))
- [Documentation](https://bastionlabsecurity.com/docs)

## License

Apache License 2.0. See [LICENSE](LICENSE).
