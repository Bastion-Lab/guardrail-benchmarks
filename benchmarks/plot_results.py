#!/usr/bin/env python3
"""Generate publication-quality SVG + PNG chart from `benchmarks/results.json`."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from html import escape
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"
OUT_SVG = REPO_ROOT / "assets" / "benchmark_f1_latency_ram.svg"
OUT_PNG = REPO_ROOT / "assets" / "benchmark_f1_latency_ram.png"

COLORS = {
    "bastionlab-guard": "#00f59b",
    "protectai-deberta-v3-v2": "#38bdf8",
    "meta-prompt-guard-2-86m": "#f59e0b",
    "modernbert-pi": "#c084fc",
}

SUITE_COLORS = {
    "agentdojo": "#00f59b",
    "bipia": "#38bdf8",
    "eu15": "#a78bfa",
}


def build_svg(data: dict) -> str:
    models = data["models"]
    env = data["environment"]
    max_len = data.get("baseline_max_length", 512)
    suites = data["suites"]

    W, H = 1280, 680
    bg = "#07110b"
    panel = "#0c1912"
    border = "#1e3a2b"
    grid = "#172d21"
    text_hi = "#f8fafc"
    text_mid = "#cbd5e1"
    text_lo = "#94a3b8"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Inter, -apple-system, BlinkMacSystemFont, Helvetica Neue, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="{bg}"/>',
        f'<text x="48" y="48" fill="#00f59b" font-size="12" font-weight="600" letter-spacing="1.6">REPRODUCIBLE CPU GUARDRAIL BENCHMARK · ZERO GPU · ZERO PYTORCH</text>',
        f'<text x="48" y="80" fill="{text_hi}" font-size="28" font-weight="700">F1 Score vs. CPU Latency vs. Peak RAM</text>',
        f'<text x="48" y="106" fill="{text_lo}" font-size="13.5">max_len={max_len} ({escape(env["cpu"])}, ONNX Runtime {escape(env["onnxruntime"])}). Exact same prompts across all 4 models; isolated subprocess Peak RSS.</text>',
    ]

    # --- LEFT PANEL: Bubble Scatter (Latency log-X vs Macro Avg F1 Y, size = Peak RSS) ---
    lp_x, lp_y, lp_w, lp_h = 48, 134, 620, 466
    parts.append(f'<rect x="{lp_x}" y="{lp_y}" width="{lp_w}" height="{lp_h}" rx="12" fill="{panel}" stroke="{border}" stroke-width="1"/>')
    parts.append(f'<text x="{lp_x + 22}" y="{lp_y + 30}" fill="{text_hi}" font-size="15" font-weight="600">Macro Avg F1 vs. CPU p50 Latency</text>')
    parts.append(f'<text x="{lp_x + 22}" y="{lp_y + 49}" fill="{text_lo}" font-size="11.5">Bubble area = Peak RSS RAM (MB) · Top-left is best (high F1, low latency)</text>')

    px0, px1 = lp_x + 68, lp_x + lp_w - 30
    py0, py1 = lp_y + 76, lp_y + lp_h - 62

    lats = [max(1.0, float(m["overall_p50_ms"])) for m in models]
    f1s = [float(m["macro_avg_f1"]) * 100.0 for m in models]
    rsss = [float(m["peak_rss_mb"]) for m in models]

    log_min = math.floor(math.log10(min(lats) * 0.7))
    log_max = math.ceil(math.log10(max(lats) * 1.4))
    if log_max - log_min < 2:
        log_max = log_min + 2

    y_min = max(0.0, math.floor((min(f1s) - 10.0) / 10.0) * 10.0)
    y_max = min(100.0, math.ceil((max(f1s) + 8.0) / 10.0) * 10.0)
    if y_max - y_min < 30.0:
        y_min = max(0.0, y_max - 40.0)

    def map_x(val: float) -> float:
        lv = math.log10(max(1.0, val))
        return px0 + (lv - log_min) / (log_max - log_min) * (px1 - px0)

    def map_y(val: float) -> float:
        return py1 - (val - y_min) / (y_max - y_min) * (py1 - py0)

    max_rss = max(rsss) if rsss else 1000.0

    def map_r(rss: float) -> float:
        return 14.0 + 26.0 * math.sqrt(max(0.05, rss / max_rss))

    # Y gridlines
    step = 10 if (y_max - y_min) <= 60 else 20
    yv = int(y_min)
    while yv <= int(y_max):
        yy = map_y(yv)
        parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{grid}" stroke-width="1"/>')
        parts.append(f'<text x="{px0 - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{text_lo}" font-size="11">{yv}%</text>')
        yv += step

    # X gridlines (log ticks)
    tick_vals = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
    for tv in tick_vals:
        if 10 ** log_min <= tv <= 10 ** log_max:
            xx = map_x(tv)
            parts.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" stroke="{grid}" stroke-width="1" stroke-dasharray="3 3"/>')
            parts.append(f'<text x="{xx:.1f}" y="{py1 + 18}" text-anchor="middle" fill="{text_lo}" font-size="11">{tv} ms</text>')

    parts.append(f'<text x="{(px0 + px1)/2:.1f}" y="{py1 + 42}" text-anchor="middle" fill="{text_mid}" font-size="12" font-weight="500">Median CPU Latency per Sample (ms, log scale) → slower</text>')
    parts.append(f'<text x="{lp_x + 20}" y="{(py0 + py1)/2:.1f}" transform="rotate(-90 {lp_x + 20} {(py0 + py1)/2:.1f})" text-anchor="middle" fill="{text_mid}" font-size="12" font-weight="500">Macro Avg F1 (%) — 3 Suites</text>')

    # Bubbles (draw largest first so small bubbles sit on top)
    for m in sorted(models, key=lambda x: x["peak_rss_mb"], reverse=True):
        key = m["model_key"]
        col = COLORS.get(key, "#94a3b8")
        cx = map_x(float(m["overall_p50_ms"]))
        cy = map_y(float(m["macro_avg_f1"]) * 100.0)
        r = map_r(float(m["peak_rss_mb"]))
        sw = "2.5" if key == "bastionlab-guard" else "1.5"
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{col}" fill-opacity="0.24" stroke="{col}" stroke-width="{sw}"/>')
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="{col}"/>')

    # Smart non-overlapping labels (explicitly offset per model where dense)
    for m in models:
        key = m["model_key"]
        cx = map_x(float(m["overall_p50_ms"]))
        cy = map_y(float(m["macro_avg_f1"]) * 100.0)
        r = map_r(float(m["peak_rss_mb"]))
        col = COLORS.get(key, "#94a3b8")
        f1_pct = float(m["macro_avg_f1"]) * 100.0
        p50 = float(m["overall_p50_ms"])
        rss = float(m["peak_rss_mb"])

        if key == "bastionlab-guard":
            anchor, lx, ly = "start", max(px0 + 4, cx - r), cy + r + 22
        elif key == "protectai-deberta-v3-v2":
            anchor, lx, ly = "start", cx + r + 10, cy - 2
        elif key == "modernbert-pi":
            anchor, lx, ly = "end", cx - r - 10, cy - 4
        else:
            anchor, lx, ly = "end", cx - r - 10, cy - 2

        lx = max(px0 + 4, min(px1 - 4, lx))
        ly = max(py0 + 18, min(py1 - 22, ly))
        parts.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" fill="{col}" font-size="12" font-weight="700">{escape(m["short_name"])}</text>')
        parts.append(f'<text x="{lx:.1f}" y="{ly + 15:.1f}" text-anchor="{anchor}" fill="{text_mid}" font-size="10.8">{f1_pct:.1f}% F1 · {p50:.1f} ms · {rss:.0f} MB RSS</text>')

    # --- RIGHT PANEL: Grouped Horizontal Bar Chart (Per-Suite F1) ---
    rp_x, rp_y, rp_w, rp_h = 692, 134, 540, 466
    parts.append(f'<rect x="{rp_x}" y="{rp_y}" width="{rp_w}" height="{rp_h}" rx="12" fill="{panel}" stroke="{border}" stroke-width="1"/>')
    parts.append(f'<text x="{rp_x + 22}" y="{rp_y + 30}" fill="{text_hi}" font-size="15" font-weight="600">Per-Suite F1 Breakdown (%)</text>')

    # Legend
    leg_items = [
        ("agentdojo", f"AgentDojo (OOD*, n={suites['agentdojo']['n']})"),
        ("bipia", f"BIPIA (OOD*, n={suites['bipia']['n']})"),
        ("eu15", f"15-Lang EU (val*, n={suites['eu15']['n']})"),
    ]
    lx_cur = rp_x + 22
    for sk, slabel in leg_items:
        sc = SUITE_COLORS[sk]
        parts.append(f'<rect x="{lx_cur}" y="{rp_y + 45}" width="10" height="10" rx="2" fill="{sc}"/>')
        parts.append(f'<text x="{lx_cur + 15}" y="{rp_y + 54}" fill="{text_lo}" font-size="11">{escape(slabel)}</text>')
        lx_cur += 166 if sk != "bipia" else 148

    bx0 = rp_x + 152
    bx1 = rp_x + rp_w - 54
    bw_max = bx1 - bx0

    for tick in (0, 25, 50, 75, 100):
        tx = bx0 + (tick / 100.0) * bw_max
        parts.append(f'<line x1="{tx:.1f}" y1="{rp_y + 74}" x2="{tx:.1f}" y2="{rp_y + rp_h - 46}" stroke="{grid}" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="{rp_y + rp_h - 28}" text-anchor="middle" fill="{text_lo}" font-size="10.5">{tick}%</text>')

    ordered = sorted(models, key=lambda x: x["macro_avg_f1"], reverse=True)
    group_h = 84
    bar_h = 16
    bar_gap = 5
    start_y = rp_y + 88

    for idx, m in enumerate(ordered):
        gy = start_y + idx * group_h
        is_b = m["model_key"] == "bastionlab-guard"
        name_col = "#00f59b" if is_b else text_hi
        parts.append(f'<text x="{bx0 - 12}" y="{gy + 26}" text-anchor="end" fill="{name_col}" font-size="12" font-weight="600">{escape(m["short_name"])}</text>')
        parts.append(f'<text x="{bx0 - 12}" y="{gy + 42}" text-anchor="end" fill="{text_lo}" font-size="10.5">OOD avg: {float(m["ood_avg_f1"])*100:.1f}%</text>')

        for si, sk in enumerate(("agentdojo", "bipia", "eu15")):
            val = float(m["suites"][sk]["f1"]) * 100.0
            by = gy + si * (bar_h + bar_gap)
            bw = max(2.0, (val / 100.0) * bw_max)
            sc = SUITE_COLORS[sk]
            parts.append(f'<rect x="{bx0}" y="{by}" width="{bw:.1f}" height="{bar_h}" rx="3" fill="{sc}" fill-opacity="0.88"/>')
            parts.append(f'<text x="{bx0 + bw + 6:.1f}" y="{by + 12}" fill="{text_mid}" font-size="10.5" font-weight="600">{val:.1f}%</text>')

    # Footer / Caveat
    parts.append(f'<text x="48" y="636" fill="{text_lo}" font-size="11">*AgentDojo &amp; BIPIA: 0% training overlap for bastionlab-guard (baselines evaluated out-of-the-box; third-party training overlap unknown). 15-Lang EU: held-out validation (in-distribution for bastionlab-guard).</text>')
    parts.append(f'<text x="48" y="655" fill="{text_lo}" font-size="11">Default thresholds: 0.50 for baselines, policy="enterprise" (0.75) for bastionlab-guard (sliding-window check_document on AgentDojo/BIPIA). Source: github.com/Bastion-Lab/guardrail-benchmarks</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    svg = build_svg(data)
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text(svg, encoding="utf-8")
    print(f"Wrote {OUT_SVG}")

    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        subprocess.check_call([rsvg, "-w", "2400", "-o", str(OUT_PNG), str(OUT_SVG)])
        print(f"Wrote {OUT_PNG}")
    else:
        print("rsvg-convert not found; SVG generated only.")


if __name__ == "__main__":
    main()
