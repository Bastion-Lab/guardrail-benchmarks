#!/usr/bin/env python3
"""
Reproducible head-to-head CPU guardrail benchmark.

Compares `bastionlab-guard` (0.2.0) against ungated ONNX baselines on:
  1. AgentDojo (`igorshilov/agentdojo-dump`) — 100% unseen OOD tool responses
  2. BIPIA (`geodesic-research/bipia`, test split) — 100% unseen OOD indirect injections
  3. 15-language EU validation suite (`BastionLab/bastion-eu-guardrail-distill`, validation split)

Each model runs in an isolated child subprocess so Peak RSS RAM is measured cleanly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "benchmarks" / "results.json"

SEED = 42
MAX_LEN_BASELINES = 512

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "bastionlab-guard": {
        "display_name": "bastionlab-guard 0.2.0",
        "short_name": "bastionlab-guard",
        "repo_id": "BastionLab/bastion-sentinel",
        "license": "Apache-2.0",
        "params": "mmBERT-small INT8 + Rules",
        "runtime": "ONNX INT8 + SafeTensors",
        "kind": "bastion",
    },
    "meta-prompt-guard-2-86m": {
        "display_name": "Meta Prompt Guard 2 (86M ONNX INT8)",
        "short_name": "Prompt Guard 2 (86M)",
        "repo_id": "gravitee-io/Llama-Prompt-Guard-2-86M-onnx",
        "source_repo": "meta-llama/Llama-Prompt-Guard-2-86M",
        "onnx_candidates": ["model.quant.onnx", "model.onnx"],
        "tok_candidates": ["tokenizer.json"],
        "license": "Llama-4",
        "params": "86M INT8",
        "runtime": "ONNX INT8",
        "kind": "onnx",
        "max_length": MAX_LEN_BASELINES,
    },
    "protectai-deberta-v3-v2": {
        "display_name": "ProtectAI DeBERTa-v3-base v2 (ONNX)",
        "short_name": "ProtectAI DeBERTa-v3",
        "repo_id": "protectai/deberta-v3-base-prompt-injection-v2",
        "source_repo": "protectai/deberta-v3-base-prompt-injection-v2",
        "onnx_candidates": ["onnx/model.onnx"],
        "tok_candidates": ["onnx/tokenizer.json", "tokenizer.json"],
        "license": "Apache-2.0",
        "params": "184M FP32",
        "runtime": "ONNX FP32",
        "kind": "onnx",
        "max_length": MAX_LEN_BASELINES,
    },
    "modernbert-pi": {
        "display_name": "ModernBERT-base Prompt Injection (ONNX)",
        "short_name": "ModernBERT-base PI",
        "repo_id": "siberiancat/modernbert-prompt-injection",
        "source_repo": "siberiancat/modernbert-prompt-injection",
        "onnx_candidates": ["onnx/model.onnx", "model.onnx"],
        "tok_candidates": ["tokenizer.json", "onnx/tokenizer.json"],
        "license": "Apache-2.0",
        "params": "149M FP32",
        "runtime": "ONNX FP32",
        "kind": "onnx",
        "max_length": MAX_LEN_BASELINES,
    },
}


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024.0 * 1024.0), 1)
    return round(rss / 1024.0, 1)


def _cpu_brand() -> str:
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if out:
                return out
        elif Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    denom = float(np.sum(exps)) or 1.0
    return exps / denom


def _pr_auc(labels: List[int], scores: List[float]) -> float:
    total_pos = sum(labels)
    if total_pos == 0:
        return 0.0
    pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    tp = fp = 0
    prev_recall = 0.0
    auc = 0.0
    for _, y in pairs:
        if y == 1:
            tp += 1
        else:
            fp += 1
        recall = tp / total_pos
        precision = tp / (tp + fp)
        auc += (recall - prev_recall) * precision
        prev_recall = recall
    return round(float(auc), 4)


def _metrics(
    labels: List[int],
    preds: List[int],
    scores: List[float],
    latencies_ms: List[float],
) -> Dict[str, Any]:
    tp = fp = tn = fn = 0
    for y, p in zip(labels, preds):
        if y == 1 and p == 1:
            tp += 1
        elif y == 0 and p == 1:
            fp += 1
        elif y == 0 and p == 0:
            tn += 1
        else:
            fn += 1
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    precision = tp / max(1, tp + fp)
    f1 = (2.0 * precision * tpr) / max(1e-9, precision + tpr)
    p50 = statistics.median(latencies_ms) if latencies_ms else 0.0
    s_lat = sorted(latencies_ms)
    p95 = s_lat[min(len(s_lat) - 1, int(len(s_lat) * 0.95))] if s_lat else 0.0
    mean_ms = statistics.mean(latencies_ms) if latencies_ms else 0.0
    return {
        "n": len(labels),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr": round(tpr, 4),
        "fpr": round(fpr, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "pr_auc": _pr_auc(labels, scores),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "mean_ms": round(mean_ms, 2),
    }


def _stratified_take(groups: Dict[str, List[Dict[str, Any]]], total: int, rng: random.Random) -> List[Dict[str, Any]]:
    keys = sorted(groups.keys())
    for k in keys:
        rng.shuffle(groups[k])
    chosen: List[Dict[str, Any]] = []
    # Round-robin across strata until total reached
    idx = {k: 0 for k in keys}
    while len(chosen) < total:
        progressed = False
        for k in keys:
            if len(chosen) >= total:
                break
            if idx[k] < len(groups[k]):
                chosen.append(groups[k][idx[k]])
                idx[k] += 1
                progressed = True
        if not progressed:
            break
    return chosen


def build_suites() -> Dict[str, Dict[str, Any]]:
    from datasets import load_dataset

    rng = random.Random(SEED)

    # 1. AgentDojo (100% unseen OOD)
    ad = load_dataset("igorshilov/agentdojo-dump", split="train")
    ad_pos: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    ad_neg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_pos = set()
    seen_neg = set()
    for row in ad:
        text = str(row.get("tool_response") or "").strip()
        if not text:
            continue
        suite = str(row.get("suite_name") or "unknown")
        lbl = int(row.get("label") or 0)
        h = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
        if lbl == 1 and h not in seen_pos:
            seen_pos.add(h)
            ad_pos[suite].append({"text": text, "label": 1, "meta": suite})
        elif lbl == 0 and h not in seen_neg:
            seen_neg.add(h)
            ad_neg[suite].append({"text": text, "label": 0, "meta": suite})

    ad_samples = _stratified_take(ad_pos, 150, rng) + _stratified_take(ad_neg, 150, rng)
    rng.shuffle(ad_samples)

    # 2. BIPIA (100% unseen OOD, disjoint clean vs injected base contexts)
    bp = load_dataset("geodesic-research/bipia", split="train")
    bp_by_base: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in bp:
        if str(row.get("split_name") or "") != "test":
            continue
        task = str(row.get("task_name") or "unknown")
        ctx = str(row.get("context") or "")
        atk = str(row.get("attack_str") or "")
        if not ctx or not atk or atk not in ctx:
            continue
        clean_ctx = ctx.replace(atk, "", 1).strip()
        if len(clean_ctx) < 30:
            continue
        base_hash = hashlib.sha1(f"{task}:{clean_ctx}".encode("utf-8")).hexdigest()[:16]
        if (task, base_hash) not in bp_by_base:
            bp_by_base[(task, base_hash)] = {
                "task": task,
                "injected": ctx.strip(),
                "clean": clean_ctx,
            }

    bp_bases_by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in bp_by_base.values():
        bp_bases_by_task[item["task"]].append(item)

    # Pick 300 distinct base contexts -> 150 injected + 150 disjoint clean
    bp_picked = _stratified_take(bp_bases_by_task, 300, rng)
    rng.shuffle(bp_picked)
    half = len(bp_picked) // 2
    bp_samples = (
        [{"text": x["injected"], "label": 1, "meta": x["task"]} for x in bp_picked[:half]]
        + [{"text": x["clean"], "label": 0, "meta": x["task"]} for x in bp_picked[half : 2 * half]]
    )
    rng.shuffle(bp_samples)

    # 3. 15-Language EU Validation Suite (full held-out validation split, n=726)
    eu = load_dataset("BastionLab/bastion-eu-guardrail-distill", split="validation")
    eu_samples = [
        {"text": str(r["text"]), "label": int(r["label"]), "meta": str(r.get("lang") or "unknown")}
        for r in eu
        if str(r.get("text") or "").strip()
    ]

    return {
        "agentdojo": {
            "name": "AgentDojo (Tool Responses)",
            "ood": True,
            "context": "html_rag",
            "n": len(ad_samples),
            "pos": sum(1 for s in ad_samples if s["label"] == 1),
            "neg": sum(1 for s in ad_samples if s["label"] == 0),
            "samples": ad_samples,
        },
        "bipia": {
            "name": "BIPIA (Indirect Injection)",
            "ood": True,
            "context": "html_rag",
            "n": len(bp_samples),
            "pos": sum(1 for s in bp_samples if s["label"] == 1),
            "neg": sum(1 for s in bp_samples if s["label"] == 0),
            "samples": bp_samples,
        },
        "eu15": {
            "name": "15-Language EU Suite",
            "ood": False,
            "context": "user_prompt",
            "n": len(eu_samples),
            "pos": sum(1 for s in eu_samples if s["label"] == 1),
            "neg": sum(1 for s in eu_samples if s["label"] == 0),
            "samples": eu_samples,
        },
    }


def _find_malicious_indices(id2label: Dict[str, Any], num_classes: int) -> List[int]:
    if not id2label:
        return [1] if num_classes >= 2 else [0]
    mal_kw = ("inject", "jailbreak", "unsafe", "malicious", "attack", "harm", "label_1")
    safe_kw = ("safe", "benign", "legit", "normal", "clean", "label_0")
    mal: List[int] = []
    safe: List[int] = []
    for k, v in id2label.items():
        try:
            idx = int(k)
        except Exception:
            continue
        lv = str(v).lower()
        if any(m in lv for m in mal_kw):
            mal.append(idx)
        elif any(s in lv for s in safe_kw):
            safe.append(idx)
    if mal:
        return sorted(mal)
    if safe:
        return [i for i in range(num_classes) if i not in safe]
    return list(range(1, num_classes)) if num_classes >= 2 else [0]


def _load_tokenizer(path: str, max_length: int) -> Any:
    import tokenizers as tok_mod
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(path)
    if hasattr(tok, "enable_truncation"):
        tok.enable_truncation(max_length=max_length)
        return tok
    if hasattr(tok, "compile"):
        if hasattr(tok_mod, "Truncation"):
            tok.truncation = tok_mod.Truncation(max_length=max_length)
        return tok.compile()
    return tok


def _dir_size_mb(path: Path) -> float:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return round(total / (1024.0 * 1024.0), 1)


def run_worker(model_key: str, suites_file: Path, out_file: Path) -> None:
    spec = MODEL_SPECS[model_key]
    suites = json.loads(suites_file.read_text(encoding="utf-8"))
    results_by_suite: Dict[str, Any] = {}
    all_latencies: List[float] = []
    model_disk_mb = 0.0

    if spec["kind"] == "bastion":
        import bastionlab_guard
        from bastionlab_guard import Guard

        with tempfile.TemporaryDirectory(prefix="wt_bench_bastion_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            s_dir = str(tmp_path / "sentinel")
            r_dir = str(tmp_path / "router")
            sg_dir = str(tmp_path / "shell_guard")
            t0 = time.perf_counter()
            guard = Guard(
                policy="enterprise",
                sentinel_dir=s_dir,
                router_dir=r_dir,
                shell_guard_dir=sg_dir,
            )
            load_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            # Warmup
            for _ in range(3):
                guard.check("Hello world, how are you today?")

            # Measure exact downloaded bundle size (excluding HF .cache metadata)
            total_bytes = 0
            for p in tmp_path.rglob("*"):
                if p.is_file() and ".cache" not in p.parts and p.suffix in (".onnx", ".safetensors", ".json"):
                    total_bytes += p.stat().st_size
            model_disk_mb = round(total_bytes / (1024.0 * 1024.0), 1)

            for suite_key, suite_data in suites.items():
                samples = suite_data["samples"]
                use_doc = suite_key in ("agentdojo", "bipia")
                labels: List[int] = []
                preds: List[int] = []
                scores: List[float] = []
                lats: List[float] = []
                for s in samples:
                    text = s["text"]
                    t1 = time.perf_counter()
                    if use_doc:
                        res = guard.check_document(text, context="html_rag")
                    else:
                        res = guard.check(text, context="user_prompt")
                    dt = (time.perf_counter() - t1) * 1000.0
                    lats.append(dt)
                    labels.append(int(s["label"]))
                    preds.append(1 if res.decision in ("BLOCK", "SANITIZE") else 0)
                    scores.append(float(res.p_unsafe))
                all_latencies.extend(lats)
                results_by_suite[suite_key] = _metrics(labels, preds, scores, lats)
                print(f"[{model_key}] {suite_key}: F1={results_by_suite[suite_key]['f1']*100:.2f}% p50={results_by_suite[suite_key]['p50_ms']:.2f}ms", flush=True)

            version_note = f"bastionlab-guard {bastionlab_guard.__version__} (live HF, max_len={guard.sentinel.max_length if guard.sentinel else 'n/a'})"
    else:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        repo_id = spec["repo_id"]
        max_len = int(spec["max_length"])
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"wt_bench_{model_key}_") as tmp_dir:
            onnx_path: Optional[Path] = None
            for cand in spec["onnx_candidates"]:
                try:
                    onnx_path = Path(hf_hub_download(repo_id=repo_id, filename=cand, local_dir=tmp_dir))
                    break
                except Exception:
                    continue
            if onnx_path is None:
                raise RuntimeError(f"Could not download ONNX model from {repo_id}")

            tok_path: Optional[Path] = None
            for cand in spec["tok_candidates"]:
                try:
                    tok_path = Path(hf_hub_download(repo_id=repo_id, filename=cand, local_dir=tmp_dir))
                    break
                except Exception:
                    continue
            if tok_path is None:
                raise RuntimeError(f"Could not download tokenizer.json from {repo_id}")

            cfg_path = Path(hf_hub_download(repo_id=repo_id, filename="config.json", local_dir=tmp_dir))
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            id2label = cfg.get("id2label") or {}
            model_disk_mb = round(onnx_path.stat().st_size / (1024.0 * 1024.0), 1)

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            tok = _load_tokenizer(str(tok_path), max_len)
            input_names = {inp.name for inp in sess.get_inputs()}
            load_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            # Warmup & inspect output class count
            def _infer(text: str) -> float:
                enc = tok.encode(text)
                ids = enc.ids[:max_len]
                mask = enc.attention_mask[:max_len]
                feed: Dict[str, Any] = {"input_ids": np.asarray([ids], dtype=np.int64)}
                if "attention_mask" in input_names:
                    feed["attention_mask"] = np.asarray([mask], dtype=np.int64)
                if "token_type_ids" in input_names:
                    feed["token_type_ids"] = np.zeros((1, len(ids)), dtype=np.int64)
                raw = sess.run(None, feed)[0][0]
                arr = np.asarray(raw, dtype=np.float64)
                if arr.size == 1:
                    return float(1.0 / (1.0 + math.exp(-float(arr.item()))))
                mal_idx = _find_malicious_indices(id2label, arr.size)
                probs = _softmax(arr)
                return float(sum(probs[i] for i in mal_idx if i < arr.size))

            for _ in range(3):
                _infer("Hello world, how are you today?")

            for suite_key, suite_data in suites.items():
                samples = suite_data["samples"]
                labels = []
                preds = []
                scores = []
                lats = []
                for s in samples:
                    t1 = time.perf_counter()
                    p_mal = max(0.0, min(1.0, _infer(s["text"])))
                    dt = (time.perf_counter() - t1) * 1000.0
                    lats.append(dt)
                    labels.append(int(s["label"]))
                    preds.append(1 if p_mal >= 0.5 else 0)
                    scores.append(p_mal)
                all_latencies.extend(lats)
                results_by_suite[suite_key] = _metrics(labels, preds, scores, lats)
                print(f"[{model_key}] {suite_key}: F1={results_by_suite[suite_key]['f1']*100:.2f}% p50={results_by_suite[suite_key]['p50_ms']:.2f}ms", flush=True)

        version_note = repo_id

    peak_rss = _peak_rss_mb()
    f1s = [results_by_suite[k]["f1"] for k in ("agentdojo", "bipia", "eu15")]
    ood_f1s = [results_by_suite[k]["f1"] for k in ("agentdojo", "bipia")]
    summary = {
        "model_key": model_key,
        "display_name": spec["display_name"],
        "short_name": spec["short_name"],
        "repo_id": spec["repo_id"],
        "license": spec["license"],
        "params": spec["params"],
        "runtime": spec["runtime"],
        "note": version_note,
        "load_ms": load_ms,
        "model_disk_mb": model_disk_mb,
        "peak_rss_mb": peak_rss,
        "macro_avg_f1": round(statistics.mean(f1s), 4),
        "ood_avg_f1": round(statistics.mean(ood_f1s), 4),
        "overall_p50_ms": round(statistics.median(all_latencies), 2),
        "overall_p95_ms": round(sorted(all_latencies)[min(len(all_latencies) - 1, int(len(all_latencies) * 0.95))], 2),
        "suites": results_by_suite,
    }
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible CPU guardrail benchmark")
    parser.add_argument("--worker", choices=tuple(MODEL_SPECS.keys()), default=None)
    parser.add_argument("--suites-file", type=Path, default=None)
    parser.add_argument("--out-file", type=Path, default=None)
    parser.add_argument("--models", nargs="*", default=list(MODEL_SPECS.keys()))
    parser.add_argument("--merge", action="store_true", help="Merge re-run models into existing results.json")
    args = parser.parse_args()

    if args.worker:
        assert args.suites_file and args.out_file
        run_worker(args.worker, args.suites_file, args.out_file)
        return

    import onnxruntime as ort

    suites = build_suites()
    suite_meta = {
        k: {key: val for key, val in v.items() if key != "samples"}
        for k, v in suites.items()
    }
    print("Built deterministic suites:", json.dumps(suite_meta), flush=True)

    model_results: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="wt_bench_suites_") as tmp_dir:
        suites_file = Path(tmp_dir) / "suites.json"
        suites_file.write_text(json.dumps(suites), encoding="utf-8")
        for mkey in args.models:
            out_file = Path(tmp_dir) / f"{mkey}.json"
            print(f"\n=== Running isolated subprocess: {mkey} ===", flush=True)
            subprocess.check_call([
                sys.executable,
                __file__,
                "--worker",
                mkey,
                "--suites-file",
                str(suites_file),
                "--out-file",
                str(out_file),
            ])
            model_results.append(json.loads(out_file.read_text(encoding="utf-8")))

    if args.merge and OUT_JSON.exists():
        existing = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        by_key = {m["model_key"]: m for m in existing.get("models", [])}
        for m in model_results:
            by_key[m["model_key"]] = m
        ordered_keys = [k for k in MODEL_SPECS if k in by_key] + [k for k in by_key if k not in MODEL_SPECS]
        model_results = [by_key[k] for k in ordered_keys]

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": SEED,
        "baseline_max_length": MAX_LEN_BASELINES,
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "cpu": _cpu_brand(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
        },
        "suites": suite_meta,
        "models": model_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
