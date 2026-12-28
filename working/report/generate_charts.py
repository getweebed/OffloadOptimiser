#!/usr/bin/env python3
"""Reproducible SVG + high-DPI PNG chart generator for OffloadOptimiser.

Reads 100% of plotted benchmark metrics dynamically from
``working/benchmarks/raw/*.jsonl`` (zero hardcoded benchmark arrays).
Generates publication-grade SVG charts using only the Python standard library
and rasterizes high-DPI PNGs (>= 1920 px wide) via ``rsvg-convert``.

Usage:
    python3 working/report/generate_charts.py
"""

from __future__ import annotations

import glob
import html
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "working" / "benchmarks" / "raw"
OUT_DIR = ROOT / "working" / "report" / "charts" / "v1"

# Colorblind-friendly palette (Okabe-Ito + crisp slate neutrals)
C_BG = "#FFFFFF"
C_PANEL = "#F8FAFC"
C_BORDER = "#CBD5E1"
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"
C_SUB = "#475569"
C_MUTED = "#64748B"

C_BLUE = "#0072B2"
C_BLUE_LIGHT = "#DBEAFE"
C_TEAL = "#009E73"
C_TEAL_LIGHT = "#D1FAE5"
C_AMBER = "#E69F00"
C_AMBER_DARK = "#B45309"
C_AMBER_LIGHT = "#FEF3C7"
C_VERMILION = "#D55E00"
C_VERMILION_LIGHT = "#FFEDD5"
C_PURPLE = "#9333EA"
C_PURPLE_LIGHT = "#F3E8FF"
C_SLATE_BAR = "#94A3B8"
C_SLATE_DARK = "#475569"

FONT_SANS = "DejaVu Sans, Arial, Helvetica, sans-serif"
FONT_MONO = "DejaVu Sans Mono, Menlo, Consolas, monospace"


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def load_all_records() -> list[dict[str, Any]]:
    files = sorted(glob.glob(str(RAW_DIR / "*.jsonl")))
    if not files:
        raise FileNotFoundError(f"No raw JSONL files found in {RAW_DIR}")
    records: list[dict[str, Any]] = []
    for path in files:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def group_records(
    records: list[dict[str, Any]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        key = (rec["device"]["id"], rec["model"]["filename"])
        grouped.setdefault(key, []).append(rec)
    return grouped


def ok_verified(recs: list[dict[str, Any]], allow_single_rep: bool = False) -> list[dict[str, Any]]:
    ok = [r for r in recs if r["metrics"]["status"] == "ok" and r["metrics"]["tg_tps_mean"] is not None]
    if allow_single_rep:
        return ok
    ver = [r for r in ok if (r["workload"].get("repetitions") or 0) >= 3]
    return ver if ver else ok


def best_decode_record(recs: list[dict[str, Any]], allow_single_rep: bool = False) -> dict[str, Any]:
    candidates = ok_verified(recs, allow_single_rep=allow_single_rep)
    if not candidates:
        raise ValueError("No ok records found for group")
    return max(candidates, key=lambda r: float(r["metrics"]["tg_tps_mean"]))


def model_size_gib(recs: list[dict[str, Any]]) -> float:
    return int(recs[0]["model"]["file_size_bytes"]) / (1024**3)


def find_run_by_suffix(recs: list[dict[str, Any]], suffix: str) -> dict[str, Any]:
    for r in recs:
        if r["run_id"].endswith(suffix):
            return r
    raise KeyError(f"No record ending with {suffix!r}")


def format_strategy_badge(rec: dict[str, Any]) -> str:
    """Build a concise, accurate strategy label from record config."""
    strat = rec["config"]["strategy"]
    p = rec["config"]["params"]
    if strat == "llamacpp_auto_fit":
        parts = ["auto-fit"]
        lm = p.get("load_mode")
        if lm and lm != "mmap":
            parts.append(f"-lm {lm}")
        ub = p.get("ubatch_size")
        if ub and ub != 512:
            parts.append(f"-ub {ub}")
        return " ".join(parts)
    if strat == "dense_full_gpu":
        parts = ["-ngl all"]
        kv = p.get("cache_type_k")
        if kv and kv != "f16":
            parts.append(f"KV {kv}")
        ub = p.get("ubatch_size")
        if ub and ub != 512:
            parts.append(f"-ub {ub}")
        return " ".join(parts)
    if strat == "dense_partial_ngl":
        parts = [f"-ngl {p.get('n_gpu_layers')}"]
        kv = p.get("cache_type_k")
        if kv and kv != "f16":
            parts.append(f"KV {kv}")
        t = p.get("threads")
        if t and t != 8:
            parts.append(f"-t {t}")
        ub = p.get("ubatch_size")
        if ub and ub != 512:
            parts.append(f"-ub {ub}")
        return " ".join(parts)
    if strat == "moe_partial_cpu":
        parts = ["-ngl all", f"-ncmoe {p.get('n_cpu_moe')}"]
        kv = p.get("cache_type_k")
        if kv and kv != "f16":
            parts.append(f"KV {kv}")
        return " ".join(parts)
    if strat == "moe_full_gpu":
        parts = ["-ngl all"]
        kv = p.get("cache_type_k")
        if kv and kv != "f16":
            parts.append(f"KV {kv}")
        lm = p.get("load_mode")
        if lm and lm != "mmap":
            parts.append(f"-lm {lm}")
        ub = p.get("ubatch_size")
        if ub and ub != 512:
            parts.append(f"-ub {ub}")
        return " ".join(parts)
    if strat == "bnb_4bit":
        return "bnb 4-bit NF4 (BF16)"
    return strat


def pareto_vram_frontier(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return non-dominated (min peak_vram_mb, max tg_tps_mean) points sorted by VRAM asc."""
    valid = [
        r for r in recs
        if r["metrics"]["status"] == "ok"
        and r["metrics"]["peak_vram_mb"] is not None
        and r["metrics"]["tg_tps_mean"] is not None
    ]
    valid.sort(key=lambda r: (float(r["metrics"]["peak_vram_mb"]), -float(r["metrics"]["tg_tps_mean"])))
    frontier: list[dict[str, Any]] = []
    best_tg = -1.0
    for r in valid:
        tg = float(r["metrics"]["tg_tps_mean"])
        if tg > best_tg + 1e-6:
            frontier.append(r)
            best_tg = tg
    return frontier


class SvgCanvas:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.elems: list[str] = []

    def raw(self, snippet: str) -> None:
        self.elems.append(snippet)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str = "none",
        stroke: str = "none",
        stroke_width: float = 1.0,
        rx: float = 0.0,
        opacity: float | None = None,
        dash: str | None = None,
    ) -> None:
        attrs = [
            f'x="{x:.2f}"',
            f'y="{y:.2f}"',
            f'width="{max(w, 0):.2f}"',
            f'height="{max(h, 0):.2f}"',
            f'fill="{fill}"',
        ]
        if stroke != "none":
            attrs.append(f'stroke="{stroke}"')
            attrs.append(f'stroke-width="{stroke_width:.2f}"')
        if rx > 0:
            attrs.append(f'rx="{rx:.2f}"')
        if opacity is not None:
            attrs.append(f'opacity="{opacity:.2f}"')
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        self.elems.append(f'<rect {" ".join(attrs)} />')

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str = C_GRID,
        stroke_width: float = 1.0,
        dash: str | None = None,
        opacity: float | None = None,
    ) -> None:
        attrs = [
            f'x1="{x1:.2f}"',
            f'y1="{y1:.2f}"',
            f'x2="{x2:.2f}"',
            f'y2="{y2:.2f}"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width:.2f}"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if opacity is not None:
            attrs.append(f'opacity="{opacity:.2f}"')
        self.elems.append(f'<line {" ".join(attrs)} />')

    def polyline(
        self,
        points: list[tuple[float, float]],
        stroke: str,
        stroke_width: float = 2.0,
        fill: str = "none",
        dash: str | None = None,
        opacity: float | None = None,
    ) -> None:
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        attrs = [
            f'points="{pts}"',
            f'fill="{fill}"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width:.2f}"',
            'stroke-linejoin="round"',
            'stroke-linecap="round"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if opacity is not None:
            attrs.append(f'opacity="{opacity:.2f}"')
        self.elems.append(f'<polyline {" ".join(attrs)} />')

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str,
        stroke: str = "#FFFFFF",
        stroke_width: float = 1.5,
        opacity: float | None = None,
    ) -> None:
        attrs = [
            f'cx="{cx:.2f}"',
            f'cy="{cy:.2f}"',
            f'r="{r:.2f}"',
            f'fill="{fill}"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width:.2f}"',
        ]
        if opacity is not None:
            attrs.append(f'opacity="{opacity:.2f}"')
        self.elems.append(f'<circle {" ".join(attrs)} />')

    def polygon(
        self,
        points: list[tuple[float, float]],
        fill: str,
        stroke: str = "#FFFFFF",
        stroke_width: float = 1.5,
        opacity: float | None = None,
    ) -> None:
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        attrs = [
            f'points="{pts}"',
            f'fill="{fill}"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width:.2f}"',
            'stroke-linejoin="round"',
        ]
        if opacity is not None:
            attrs.append(f'opacity="{opacity:.2f}"')
        self.elems.append(f'<polygon {" ".join(attrs)} />')

    def star(
        self,
        cx: float,
        cy: float,
        r_outer: float,
        r_inner: float,
        fill: str,
        stroke: str = "#FFFFFF",
        stroke_width: float = 1.5,
    ) -> None:
        pts: list[tuple[float, float]] = []
        for i in range(10):
            angle = -math.pi / 2 + i * math.pi / 5
            r = r_outer if i % 2 == 0 else r_inner
            pts.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
        self.polygon(pts, fill=fill, stroke=stroke, stroke_width=stroke_width)

    def cross(
        self,
        cx: float,
        cy: float,
        size: float,
        stroke: str,
        stroke_width: float = 2.0,
    ) -> None:
        self.line(cx - size, cy - size, cx + size, cy + size, stroke=stroke, stroke_width=stroke_width)
        self.line(cx - size, cy + size, cx + size, cy - size, stroke=stroke, stroke_width=stroke_width)

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: float = 12.0,
        fill: str = C_TEXT,
        weight: str = "normal",
        anchor: str = "start",
        font: str = FONT_SANS,
        rotate: float | None = None,
        halo: str | None = None,
        halo_width: float = 4.0,
    ) -> None:
        attrs = [
            f'x="{x:.2f}"',
            f'y="{y:.2f}"',
            f'font-family="{font}"',
            f'font-size="{size:.1f}"',
            f'fill="{fill}"',
            f'text-anchor="{anchor}"',
        ]
        if weight != "normal":
            attrs.append(f'font-weight="{weight}"')
        if rotate is not None:
            attrs.append(f'transform="rotate({rotate:.1f} {x:.2f} {y:.2f})"')
        if halo:
            attrs.append(f'style="paint-order: stroke;"')
            attrs.append(f'stroke="{halo}"')
            attrs.append(f'stroke-width="{halo_width:.1f}"')
            attrs.append('stroke-linejoin="round"')
        self.elems.append(f'<text {" ".join(attrs)}>{esc(content)}</text>')

    def pill(
        self,
        x: float,
        y: float,
        label: str,
        bg: str,
        fg: str,
        border: str | None = None,
        size: float = 10.5,
        pad_x: float = 7.0,
        height: float = 20.0,
        font: str = FONT_SANS,
    ) -> float:
        est_w = max(34.0, len(label) * size * 0.59 + pad_x * 2)
        self.rect(
            x,
            y - height / 2,
            est_w,
            height,
            fill=bg,
            stroke=border or "none",
            stroke_width=1.0 if border else 0.0,
            rx=height / 2,
        )
        self.text(x + est_w / 2, y + size * 0.35, label, size=size, fill=fg, weight="bold", anchor="middle", font=font)
        return est_w

    def render(self) -> str:
        header = (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}">\n'
            f'  <rect x="0" y="0" width="{self.width}" height="{self.height}" fill="{C_BG}" />\n'
        )
        body = "\n".join(f"  {e}" for e in self.elems)
        return f"{header}{body}\n</svg>\n"


def save_chart(canvas: SvgCanvas, stem: str, png_width: int = 1920) -> tuple[Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = OUT_DIR / f"{stem}.svg"
    png_path = OUT_DIR / f"{stem}.png"
    svg_path.write_text(canvas.render(), encoding="utf-8")

    rsvg = shutil.which("rsvg-convert")
    if not rsvg:
        raise RuntimeError("rsvg-convert not found on PATH; cannot rasterize PNG")
    subprocess.run(
        [rsvg, "-w", str(png_width), "-b", "white", "-o", str(png_path), str(svg_path)],
        check=True,
    )
    return svg_path, png_path


def add_header_footer(
    c: SvgCanvas,
    title: str,
    subtitle: str,
    footer_lines: list[str],
) -> None:
    c.rect(0, 0, c.width, 5, fill=C_BLUE)
    c.text(32, 36, title, size=19, fill=C_TEXT, weight="bold")
    c.text(32, 57, subtitle, size=12, fill=C_SUB)
    c.line(32, 68, c.width - 32, 68, stroke=C_GRID, stroke_width=1.2)

    foot_y = c.height - 14 - (len(footer_lines) - 1) * 14
    c.line(32, foot_y - 14, c.width - 32, foot_y - 14, stroke=C_GRID, stroke_width=1.0)
    for i, line in enumerate(footer_lines):
        c.text(32, foot_y + i * 14, line, size=9.8, fill=C_MUTED)


# ---------------------------------------------------------------------------
# Chart 1: RTX 5070 12 GB — Baseline vs OffloadOptimiser Best Decode
# ---------------------------------------------------------------------------
def build_chart_01_rtx5070_speedup(
    grouped: dict[tuple[str, str], list[dict[str, Any]]],
) -> tuple[Path, Path]:
    specs = [
        {
            "key": ("linux-rtx5070", "Qwen3-8B-Q4_K_M.gguf"),
            "name": "Qwen3-8B (GGUF)",
            "meta_fmt": "Dense 8.2B · Q4_K_M · {gib:.2f} GiB · fits VRAM",
            "baseline_suffix": "r1-verify-base",
            "baseline_label": "llama.cpp auto-fit",
            "best_color": C_BLUE,
            "is_probe_base": False,
        },
        {
            "key": ("linux-rtx5070", "Qwen3-30B-A3B-Q4_K_M.gguf"),
            "name": "Qwen3-30B-A3B (MoE)",
            "meta_fmt": "MoE 30.5B / 3.3B active · Q4_K_M · {gib:.2f} GiB",
            "baseline_suffix": "fit-on",
            "baseline_label": "llama.cpp auto-fit†",
            "best_color": C_TEAL,
            "is_probe_base": True,
        },
        {
            "key": ("linux-rtx5070", "Qwen3-14B-Q4_K_M.gguf"),
            "name": "Qwen3-14B (GGUF)",
            "meta_fmt": "Dense 14.8B · Q4_K_M · {gib:.2f} GiB · fits VRAM",
            "baseline_suffix": "r2-verify-base",
            "baseline_label": "llama.cpp auto-fit",
            "best_color": C_BLUE,
            "is_probe_base": False,
        },
        {
            "key": ("linux-rtx5070", "Qwen3-8B-HF"),
            "name": "Qwen3-8B (PyTorch/HF)",
            "meta_fmt": "Dense 8.2B · BF16 {gib:.2f} GiB → 4-bit NF4",
            "baseline_suffix": "accel-gpu-cpu",
            "baseline_label": "accelerate GPU+CPU†",
            "best_color": C_PURPLE,
            "is_probe_base": True,
        },
        {
            "key": ("linux-rtx5070", "Qwen3-32B-Q4_K_M.gguf"),
            "name": "Qwen3-32B (Dense)",
            "meta_fmt": "Dense 32.8B · Q4_K_M · {gib:.2f} GiB · >12 GB",
            "baseline_suffix": "lowmem-verify",
            "baseline_label": "llama.cpp auto-fit",
            "best_color": C_VERMILION,
            "is_probe_base": False,
        },
    ]

    rows = []
    for sp in specs:
        recs = grouped[sp["key"]]
        base_rec = find_run_by_suffix(recs, sp["baseline_suffix"])
        best_rec = best_decode_record(recs)
        base_tg = float(base_rec["metrics"]["tg_tps_mean"])
        best_tg = float(best_rec["metrics"]["tg_tps_mean"])
        ratio = best_tg / base_tg if base_tg > 0 else 0.0
        rows.append(
            {
                **sp,
                "meta": sp["meta_fmt"].format(gib=model_size_gib(recs)),
                "base_tg": base_tg,
                "best_tg": best_tg,
                "ratio": ratio,
                "best_vram": float(best_rec["metrics"]["peak_vram_mb"]),
                "best_strat": format_strategy_badge(best_rec),
            }
        )

    w, h = 1040, 620
    c = SvgCanvas(w, h)
    total_rtx_runs = sum(len(grouped[sp["key"]]) for sp in specs)
    rtx_vram_total = float(grouped[specs[0]["key"]][0]["device"]["vram_total_mb"])
    moe30_best_tg = float(best_decode_record(grouped[("linux-rtx5070", "Qwen3-30B-A3B-Q4_K_M.gguf")])["metrics"]["tg_tps_mean"])
    dense32_best_tg = float(best_decode_record(grouped[("linux-rtx5070", "Qwen3-32B-Q4_K_M.gguf")])["metrics"]["tg_tps_mean"])
    moe_vs_dense = moe30_best_tg / dense32_best_tg
    add_header_footer(
        c,
        "Linux PC (RTX 5070 12 GB + 32 GB RAM): Baseline vs. OffloadOptimiser Best Decode",
        f"Real verified runs across 5 models ({total_rtx_runs} total trials; llama.cpp b13368 & PyTorch 2.11 / transformers 5.27)",
        [
            f"Source: working/benchmarks/raw/linux-rtx5070-*.jsonl (Ryzen 7 7800X3D, RTX 5070 {rtx_vram_total:,.0f} MiB VRAM, 32 GB DDR5, ctx=4096, 3-rep 512/128 verification).",
            f"†Baseline ran as Stage-1 1-rep 128/32 probe (Qwen3-30B-A3B auto-fit; Qwen3-8B-HF accelerate GPU+CPU). Qwen3-30B-A3B MoE ({moe30_best_tg:.2f} tok/s) is {moe_vs_dense:.1f}× faster than Dense 32B ({dense32_best_tg:.2f} tok/s).",
        ],
    )

    # Legend bar (all 5 bar colors represented cleanly across full header width)
    ly = 88
    c.rect(32, ly - 8, 15, 11, fill=C_SLATE_BAR, rx=2)
    c.text(53, ly + 1, "Baseline (auto-fit / accelerate)", size=10.5, fill=C_SUB)
    c.rect(256, ly - 8, 15, 11, fill=C_BLUE, rx=2)
    c.text(277, ly + 1, "Optimized (Dense, fits)", size=10.5, fill=C_SUB)
    c.rect(438, ly - 8, 15, 11, fill=C_TEAL, rx=2)
    c.text(459, ly + 1, "Optimized (MoE)", size=10.5, fill=C_SUB)
    c.rect(584, ly - 8, 15, 11, fill=C_PURPLE, rx=2)
    c.text(605, ly + 1, "Optimized (PyTorch/HF)", size=10.5, fill=C_SUB)
    c.rect(766, ly - 8, 15, 11, fill=C_VERMILION, rx=2)
    c.text(787, ly + 1, "Optimized (Oversized Dense)", size=10.5, fill=C_SUB)

    plot_x0, plot_x1 = 248.0, 804.0
    plot_y0, plot_y1 = 112.0, 520.0
    max_x = 125.0

    c.rect(plot_x0, plot_y0, plot_x1 - plot_x0, plot_y1 - plot_y0, fill=C_PANEL, stroke=C_BORDER, rx=6)

    # Vertical grid lines
    for tick in range(0, 121, 20):
        tx = plot_x0 + (tick / max_x) * (plot_x1 - plot_x0)
        c.line(tx, plot_y0, tx, plot_y1, stroke=C_GRID, stroke_width=1.0, dash="3,3" if tick > 0 else None)
        c.text(tx, plot_y1 + 18, f"{tick}", size=10.5, fill=C_SUB, anchor="middle")
    c.text((plot_x0 + plot_x1) / 2, plot_y1 + 38, "Decode Throughput (tokens / second, higher is better)", size=11.5, fill=C_TEXT, weight="bold", anchor="middle")

    # Right column header for Winning Strategy
    c.text(822, plot_y0 - 6, "Winning Strategy & Speedup", size=10.8, fill=C_SUB, weight="bold")

    row_h = (plot_y1 - plot_y0) / len(rows)
    for idx, row in enumerate(rows):
        yc = plot_y0 + (idx + 0.5) * row_h
        if idx > 0:
            c.line(plot_x0, plot_y0 + idx * row_h, plot_x1, plot_y0 + idx * row_h, stroke=C_GRID, stroke_width=0.9)

        # Model label on left
        c.text(plot_x0 - 14, yc - 5, row["name"], size=12.5, fill=C_TEXT, weight="bold", anchor="end")
        c.text(plot_x0 - 14, yc + 11, row["meta"], size=9.4, fill=C_MUTED, anchor="end")

        bar_h = 21.0
        y_best = yc - bar_h - 2.0
        y_base = yc + 2.0

        w_best = max(3.0, (row["best_tg"] / max_x) * (plot_x1 - plot_x0))
        w_base = max(3.0, (row["base_tg"] / max_x) * (plot_x1 - plot_x0))

        # Best bar (top) — place label inside bar in white if near right edge
        c.rect(plot_x0, y_best, w_best, bar_h, fill=row["best_color"], rx=3)
        best_lbl = f"{row['best_tg']:.2f} tok/s"
        if plot_x0 + w_best + 95 > plot_x1:
            c.text(plot_x0 + w_best - 8, y_best + 14.8, best_lbl, size=11.2, fill="#FFFFFF", weight="bold", anchor="end")
        else:
            c.text(plot_x0 + w_best + 7, y_best + 14.8, best_lbl, size=11.2, fill=row["best_color"], weight="bold")

        # Baseline bar (bottom) — place label inside bar if near right edge
        c.rect(plot_x0, y_base, w_base, bar_h, fill=C_SLATE_BAR, rx=3)
        base_lbl = f"{row['base_tg']:.2f} tok/s ({row['baseline_label']})"
        est_base_w = len(base_lbl) * 5.8
        if plot_x0 + w_base + est_base_w + 10 > plot_x1:
            c.text(plot_x0 + w_base - 8, y_base + 14.5, base_lbl, size=10.0, fill="#FFFFFF", weight="bold", anchor="end")
        else:
            c.text(plot_x0 + w_base + 7, y_base + 14.5, base_lbl, size=10.0, fill=C_SUB)

        # Right-hand strategy badge + speedup pill
        rx_x = 822.0
        ratio_str = f"{row['ratio']:.1f}×" if row["ratio"] >= 2.0 else f"{row['ratio']:.2f}×"
        pill_bg = C_TEAL_LIGHT if row["ratio"] >= 1.08 else C_BLUE_LIGHT
        pill_fg = C_TEAL if row["ratio"] >= 1.08 else C_BLUE
        if row["ratio"] >= 5.0:
            pill_bg, pill_fg = C_PURPLE_LIGHT, C_PURPLE
        c.pill(rx_x, yc - 9, f"{ratio_str} vs base", bg=pill_bg, fg=pill_fg, size=10.2, height=19.0)
        c.text(rx_x, yc + 13, row["best_strat"], size=9.8, fill=C_TEXT, font=FONT_MONO)
        c.text(rx_x, yc + 26, f"Peak VRAM: {row['best_vram']:,.0f} MiB", size=9.2, fill=C_MUTED)

    return save_chart(c, "chart-01-rtx5070-speedup-v1", png_width=2080)


# ---------------------------------------------------------------------------
# Chart 2: RTX 5070 12 GB — Decode vs. Peak VRAM Pareto Frontiers
# ---------------------------------------------------------------------------
def build_chart_02_rtx5070_pareto(
    grouped: dict[tuple[str, str], list[dict[str, Any]]],
) -> tuple[Path, Path]:
    m14 = grouped[("linux-rtx5070", "Qwen3-14B-Q4_K_M.gguf")]
    m30 = grouped[("linux-rtx5070", "Qwen3-30B-A3B-Q4_K_M.gguf")]
    m32 = grouped[("linux-rtx5070", "Qwen3-32B-Q4_K_M.gguf")]

    vram_total = float(m30[0]["device"]["vram_total_mb"])
    total_pareto_runs = len(m14) + len(m30) + len(m32)

    oom_14 = sum(1 for r in m14 if r["metrics"]["status"] == "oom_vram")
    oom_30 = sum(1 for r in m30 if r["metrics"]["status"] == "oom_vram")
    oom_32 = sum(1 for r in m32 if r["metrics"]["status"] == "oom_vram")

    w, h = 1100, 640
    c = SvgCanvas(w, h)
    add_header_footer(
        c,
        "RTX 5070 (12 GB VRAM): Decode Throughput vs. Peak VRAM Pareto Frontiers",
        f"Comparing oversized Dense (32B) vs. oversized MoE (30B-A3B) vs. boundary Dense (14B) up to the {vram_total:,.0f} MiB hardware wall",
        [
            f"Source: working/benchmarks/raw/linux-rtx5070-qwen3-{{14b,30b-a3b,32b}}-gguf.jsonl ({total_pareto_runs} total runs; includes ~1.4 GB Linux desktop compositor VRAM baseline).",
            f"OOM failures recorded by OffloadOptimiser binary search & refinement: Qwen3-14B = {oom_14}, Qwen3-30B-A3B = {oom_30} (-ncmoe ≤22 f16, -ub 1024), Qwen3-32B = {oom_32} (-ngl ≥34 f16, -ncffn ≤41, -ub 1024).",
        ],
    )

    # Shared top legend bar above panels (keeps plot areas 100% unobstructed)
    ly = 84.0
    c.polygon([(82, ly - 5), (87, ly), (82, ly + 5), (77, ly)], fill=C_TEAL, stroke="#FFFFFF")
    c.text(94, ly + 3.5, f"Qwen3-30B-A3B MoE ({oom_30} OOMs)", size=10.2, fill=C_TEXT, weight="bold")
    c.circle(300, ly, 4.8, fill=C_BLUE, stroke="#FFFFFF")
    c.text(311, ly + 3.5, f"Qwen3-14B Dense ({oom_14} OOMs)", size=10.2, fill=C_TEXT, weight="bold")
    c.rect(505, ly - 4.5, 9, 9, fill=C_VERMILION, stroke="#FFFFFF", rx=1)
    c.text(520, ly + 3.5, f"Qwen3-32B Dense ({oom_32} OOMs)", size=10.2, fill=C_TEXT, weight="bold")
    c.polygon([(740, ly - 4.5), (745, ly + 4.5), (735, ly + 4.5)], fill=C_AMBER_DARK)
    c.text(752, ly + 3.5, "32B -ncffn (FFN on CPU)", size=10.2, fill=C_TEXT, weight="bold")

    # Panel A (Left): Log-Y full landscape across all 3 models
    ax0, ax1 = 76.0, 665.0
    ay0, ay1 = 122.0, 526.0
    c.rect(ax0, ay0, ax1 - ax0, ay1 - ay0, fill=C_PANEL, stroke=C_BORDER, rx=6)
    c.text(ax0 + 4, ay0 - 8, "A. All 3 Models — Log-Scale Throughput vs. Total Peak VRAM", size=11.5, fill=C_TEXT, weight="bold")

    v_min_a, v_max_a = 1000.0, 12700.0
    y_min_log, y_max_log = math.log10(2.0), math.log10(115.0)

    def sx_a(vram: float) -> float:
        return ax0 + ((vram - v_min_a) / (v_max_a - v_min_a)) * (ax1 - ax0)

    def sy_a(tg: float) -> float:
        lv = math.log10(max(tg, 2.0))
        return ay1 - ((lv - y_min_log) / (y_max_log - y_min_log)) * (ay1 - ay0)

    # Gridlines Panel A
    for vt in [2000, 4000, 6000, 8000, 10000, 12000]:
        gx = sx_a(vt)
        c.line(gx, ay0, gx, ay1, stroke=C_GRID, dash="3,3")
        c.text(gx, ay1 + 17, f"{vt // 1000}k", size=10, fill=C_SUB, anchor="middle")
    for yt in [2, 5, 10, 20, 40, 80]:
        gy = sy_a(yt)
        c.line(ax0, gy, ax1, gy, stroke=C_GRID, dash="3,3")
        c.text(ax0 - 8, gy + 3.5, f"{yt}", size=10, fill=C_SUB, anchor="end")

    c.text((ax0 + ax1) / 2, ay1 + 36, "Peak Total GPU VRAM (MiB)", size=11, fill=C_TEXT, weight="bold", anchor="middle")
    c.text(24, (ay0 + ay1) / 2, "Decode Throughput (tok/s, log scale)", size=11, fill=C_TEXT, weight="bold", anchor="middle", rotate=-90)

    # VRAM Wall (dynamic from device.vram_total_mb)
    wall_x = sx_a(vram_total)
    c.rect(wall_x, ay0, ax1 - wall_x, ay1 - ay0, fill=C_VERMILION_LIGHT, opacity=0.75)
    c.line(wall_x, ay0, wall_x, ay1, stroke=C_VERMILION, stroke_width=2.0, dash="6,3")
    c.text(wall_x - 5, ay0 + 16, f"{vram_total:,.0f} MiB Wall", size=9.4, fill=C_VERMILION, weight="bold", anchor="end")

    # Plot each model's ok points + Pareto frontier
    series = [
        (f"Qwen3-30B-A3B MoE ({model_size_gib(m30):.1f} GiB)", m30, C_TEAL, "diamond"),
        (f"Qwen3-14B Dense ({model_size_gib(m14):.1f} GiB)", m14, C_BLUE, "circle"),
        (f"Qwen3-32B Dense ({model_size_gib(m32):.1f} GiB)", m32, C_VERMILION, "square"),
    ]
    for _label, recs, color, shape in series:
        ok_pts = [
            r for r in recs
            if r["metrics"]["status"] == "ok"
            and r["metrics"]["peak_vram_mb"] is not None
            and r["metrics"]["tg_tps_mean"] is not None
        ]
        # Background scatter points (faded)
        for r in ok_pts:
            px, py = sx_a(float(r["metrics"]["peak_vram_mb"])), sy_a(float(r["metrics"]["tg_tps_mean"]))
            c.circle(px, py, 3.3, fill=color, stroke="none", opacity=0.30)

        # Pareto frontier polyline + bold markers
        front = pareto_vram_frontier(recs)
        pts = [(sx_a(float(r["metrics"]["peak_vram_mb"])), sy_a(float(r["metrics"]["tg_tps_mean"]))) for r in front]
        if len(pts) >= 2:
            c.polyline(pts, stroke=color, stroke_width=2.4)
        for px, py in pts:
            if shape == "diamond":
                c.polygon([(px, py - 5.5), (px + 5.5, py), (px, py + 5.5), (px - 5.5, py)], fill=color, stroke="#FFFFFF", stroke_width=1.4)
            elif shape == "square":
                c.rect(px - 4.5, py - 4.5, 9, 9, fill=color, stroke="#FFFFFF", stroke_width=1.4, rx=1.2)
            else:
                c.circle(px, py, 4.8, fill=color, stroke="#FFFFFF", stroke_width=1.4)

    # Dynamic key annotations in Panel A — placed in wide open whitespace
    r30_best = best_decode_record(m30)
    r30_cmoe = find_run_by_suffix(m30, "-cmoe")
    r30_cache = find_run_by_suffix(m30, "cache6286")
    r14_best = best_decode_record(m14)
    r32_best = best_decode_record(m32)

    def callout(px: float, py: float, tx: float, ty: float, line1: str, line2: str, color: str, anchor: str = "end") -> None:
        c.line(px, py, tx, ty, stroke=color, stroke_width=1.1, opacity=0.75)
        c.text(tx + (-4 if anchor == "end" else 4), ty - 3, line1, size=9.6, fill=color, weight="bold", anchor=anchor)
        if line2:
            c.text(tx + (-4 if anchor == "end" else 4), ty + 9, line2, size=8.8, fill=C_SUB, anchor=anchor)

    callout(
        sx_a(float(r30_best["metrics"]["peak_vram_mb"])),
        sy_a(float(r30_best["metrics"]["tg_tps_mean"])),
        sx_a(9600),
        sy_a(96),
        f"30B-A3B Best: {r30_best['metrics']['tg_tps_mean']:.2f} tok/s",
        "-ncmoe 22 + q4_0 KV",
        C_TEAL,
        anchor="end",
    )
    callout(
        sx_a(float(r30_cmoe["metrics"]["peak_vram_mb"])),
        sy_a(float(r30_cmoe["metrics"]["tg_tps_mean"])),
        sx_a(2600),
        sy_a(76),
        f"-cmoe: {r30_cmoe['metrics']['tg_tps_mean']:.1f} tok/s",
        f"only {r30_cmoe['metrics']['peak_vram_mb']:.0f} MiB VRAM",
        C_TEAL,
        anchor="start",
    )
    callout(
        sx_a(float(r30_cache["metrics"]["peak_vram_mb"])),
        sy_a(float(r30_cache["metrics"]["tg_tps_mean"])),
        sx_a(7100),
        sy_a(36),
        f"MoE cache 6 GiB: {r30_cache['metrics']['tg_tps_mean']:.1f}",
        "slower than -ncmoe",
        C_TEAL,
        anchor="end",
    )
    callout(
        sx_a(float(r14_best["metrics"]["peak_vram_mb"])),
        sy_a(float(r14_best["metrics"]["tg_tps_mean"])),
        sx_a(9700),
        sy_a(14.5),
        f"14B Best: {r14_best['metrics']['tg_tps_mean']:.2f} tok/s",
        "auto-fit + mlock",
        C_BLUE,
        anchor="end",
    )
    callout(
        sx_a(float(r32_best["metrics"]["peak_vram_mb"])),
        sy_a(float(r32_best["metrics"]["tg_tps_mean"])),
        sx_a(8800),
        sy_a(3.0),
        f"32B Dense Best: {r32_best['metrics']['tg_tps_mean']:.2f} tok/s",
        "-ngl 34 + q4_0 KV -t 4",
        C_VERMILION,
        anchor="end",
    )

    # Panel B (Right): Linear zoom on Qwen3-32B Dense (-ngl vs -ncffn vs auto-fit + OOM cliff)
    bx0, bx1 = 735.0, 1068.0
    by0, by1 = 122.0, 526.0
    c.rect(bx0, by0, bx1 - bx0, by1 - by0, fill=C_PANEL, stroke=C_BORDER, rx=6)
    c.text(bx0 + 4, by0 - 8, "B. Zoom: Qwen3-32B Dense (-ngl vs. -ncffn)", size=11.5, fill=C_TEXT, weight="bold")

    v_min_b, v_max_b = 9800.0, 12450.0
    y_min_b, y_max_b = 3.5, 6.1

    def sx_b(vram: float) -> float:
        return bx0 + ((vram - v_min_b) / (v_max_b - v_min_b)) * (bx1 - bx0)

    def sy_b(tg: float) -> float:
        return by1 - ((tg - y_min_b) / (y_max_b - y_min_b)) * (by1 - by0)

    for vt in [10000, 10500, 11000, 11500, 12000]:
        gx = sx_b(vt)
        c.line(gx, by0, gx, by1, stroke=C_GRID, dash="3,3")
        c.text(gx, by1 + 17, f"{vt / 1000:.1f}k", size=9.5, fill=C_SUB, anchor="middle")
    for yt in [4.0, 4.5, 5.0, 5.5, 6.0]:
        gy = sy_b(yt)
        c.line(bx0, gy, bx1, gy, stroke=C_GRID, dash="3,3")
        c.text(bx0 - 7, gy + 3.5, f"{yt:.1f}", size=9.5, fill=C_SUB, anchor="end")

    c.text((bx0 + bx1) / 2, by1 + 36, "Peak Total GPU VRAM (MiB)", size=11, fill=C_TEXT, weight="bold", anchor="middle")
    c.text(bx0 - 38, (by0 + by1) / 2, "Decode (tok/s, linear)", size=10.5, fill=C_TEXT, weight="bold", anchor="middle", rotate=-90)

    wall_xb = sx_b(vram_total)
    c.rect(wall_xb, by0, bx1 - wall_xb, by1 - by0, fill=C_VERMILION_LIGHT, opacity=0.75)
    c.line(wall_xb, by0, wall_xb, by1, stroke=C_VERMILION, stroke_width=2.0, dash="6,3")
    c.text(wall_xb - 4, by0 + 16, "OOM Wall", size=8.8, fill=C_VERMILION, weight="bold", anchor="end")

    # Separate 32B points by strategy in zoom window
    strat_styles = {
        "dense_partial_ngl": (C_VERMILION, "-ngl partial layers"),
        "dense_hybrid_ncffn": (C_AMBER_DARK, "-ncffn FFN offload"),
        "llamacpp_auto_fit": (C_BLUE, "auto-fit (-fit on)"),
    }
    for strat_key, (col, _lbl) in strat_styles.items():
        pts_s = [
            r for r in m32
            if r["metrics"]["status"] == "ok"
            and r["config"]["strategy"] == strat_key
            and float(r["metrics"]["peak_vram_mb"]) >= v_min_b
            and float(r["metrics"]["tg_tps_mean"]) >= y_min_b
        ]
        for r in pts_s:
            px, py = sx_b(float(r["metrics"]["peak_vram_mb"])), sy_b(float(r["metrics"]["tg_tps_mean"]))
            if strat_key == "dense_hybrid_ncffn":
                c.polygon([(px, py - 5), (px + 5, py + 4), (px - 5, py + 4)], fill=col, stroke="#FFFFFF", stroke_width=1.2)
            elif strat_key == "llamacpp_auto_fit":
                c.circle(px, py, 5.0, fill=col, stroke="#FFFFFF", stroke_width=1.2)
            else:
                c.rect(px - 4.2, py - 4.2, 8.4, 8.4, fill=col, stroke="#FFFFFF", stroke_width=1.2, rx=1)

    # Connect key -ncffn scaling points (48 -> 44 -> 42)
    ncffn_pts = sorted(
        [r for r in m32 if r["metrics"]["status"] == "ok" and r["config"]["strategy"] == "dense_hybrid_ncffn"],
        key=lambda r: float(r["metrics"]["peak_vram_mb"]),
    )
    if len(ncffn_pts) >= 2:
        c.polyline(
            [(sx_b(float(r["metrics"]["peak_vram_mb"])), sy_b(float(r["metrics"]["tg_tps_mean"]))) for r in ncffn_pts],
            stroke=C_AMBER_DARK,
            stroke_width=1.8,
            dash="4,2",
        )

    # Highlight specific 32B points dynamically with non-overlapping callouts
    r32_ngl34_best = find_run_by_suffix(m32, "r2-t4")
    r32_ngl33_q4 = find_run_by_suffix(m32, "r1-kv-q4_0")
    r32_ncffn42 = find_run_by_suffix(m32, "ncffn42")
    r32_ncffn48 = find_run_by_suffix(m32, "ncffn48")
    r32_fit1 = find_run_by_suffix(m32, "fit-on")
    r32_fit3 = find_run_by_suffix(m32, "lowmem-verify")
    r32_t16 = find_run_by_suffix(m32, "r1-t16")

    callout(
        sx_b(float(r32_ngl34_best["metrics"]["peak_vram_mb"])),
        sy_b(float(r32_ngl34_best["metrics"]["tg_tps_mean"])),
        sx_b(11480),
        sy_b(5.86),
        f"-ngl 34 q4_0 -t 4 ({r32_ngl34_best['metrics']['tg_tps_mean']:.2f})",
        "fastest 32B decode",
        C_VERMILION,
        anchor="end",
    )
    callout(
        sx_b(float(r32_ngl33_q4["metrics"]["peak_vram_mb"])),
        sy_b(float(r32_ngl33_q4["metrics"]["tg_tps_mean"])),
        sx_b(10820),
        sy_b(5.58),
        f"-ngl 33 q4_0 ({r32_ngl33_q4['metrics']['tg_tps_mean']:.2f})",
        "",
        C_VERMILION,
        anchor="end",
    )
    callout(
        sx_b(float(r32_fit1["metrics"]["peak_vram_mb"])),
        sy_b(float(r32_fit1["metrics"]["tg_tps_mean"])),
        sx_b(10580),
        sy_b(5.26),
        f"auto-fit ({r32_fit1['metrics']['tg_tps_mean']:.2f}–{r32_fit3['metrics']['tg_tps_mean']:.2f})",
        "",
        C_BLUE,
        anchor="end",
    )
    callout(
        sx_b(float(r32_ncffn42["metrics"]["peak_vram_mb"])),
        sy_b(float(r32_ncffn42["metrics"]["tg_tps_mean"])),
        sx_b(11650),
        sy_b(4.68),
        f"-ncffn 42 ({r32_ncffn42['metrics']['tg_tps_mean']:.2f})",
        "FFN-on-CPU max",
        C_AMBER_DARK,
        anchor="end",
    )
    c.text(sx_b(float(r32_ncffn48["metrics"]["peak_vram_mb"])) + 6, sy_b(float(r32_ncffn48["metrics"]["tg_tps_mean"])) + 15, f"-ncffn 48 ({r32_ncffn48['metrics']['tg_tps_mean']:.2f})", size=8.8, fill=C_AMBER_DARK, anchor="start")
    c.text(sx_b(float(r32_t16["metrics"]["peak_vram_mb"])) + 8, sy_b(float(r32_t16["metrics"]["tg_tps_mean"])) + 3.5, f"SMT -t 16 ({r32_t16['metrics']['tg_tps_mean']:.2f})", size=8.6, fill=C_SUB, anchor="start")

    # Compact OOM summary box in Panel B bottom-left (open space)
    c.rect(bx0 + 10, by1 - 54, 178, 44, fill="#FFFFFF", stroke=C_GRID, rx=5, opacity=0.95)
    c.text(bx0 + 18, by1 - 37, f"OOM Cliff ({oom_32} CUDA OOMs):", size=8.8, fill=C_VERMILION, weight="bold")
    c.text(bx0 + 18, by1 - 24, "-ngl ≥34 (f16), -ncffn ≤41,", size=8.4, fill=C_SUB)
    c.text(bx0 + 18, by1 - 13, "-ub 1024 at -ngl 34 (q4_0)", size=8.4, fill=C_SUB)

    return save_chart(c, "chart-02-rtx5070-pareto-v1", png_width=2200)


# ---------------------------------------------------------------------------
# Chart 3: MacBook Air M2 (8 GB Unified RAM) — Two-Panel
# ---------------------------------------------------------------------------
def build_chart_03_macbook_m2(
    grouped: dict[tuple[str, str], list[dict[str, Any]]],
) -> tuple[Path, Path]:
    models = [
        ("Qwen3-1.7B", "Dense {gib:.2f} GiB · battery", ("macbook-m2-8gb", "Qwen3-1.7B-Q4_K_M.gguf"), C_BLUE),
        ("Qwen3-4B", "Dense {gib:.2f} GiB · bat→AC", ("macbook-m2-8gb", "Qwen3-4B-Q4_K_M.gguf"), C_BLUE),
        ("Qwen3-8B", "Dense {gib:.2f} GiB · battery", ("macbook-m2-8gb", "Qwen3-8B-Q4_K_M.gguf"), C_VERMILION),
        ("OLMoE-1B-7B", "MoE {gib:.2f} GiB · AC power", ("macbook-m2-8gb", "OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf"), C_TEAL),
    ]

    left_rows = []
    for name, sub_fmt, key, col in models:
        recs = grouped[key]
        base = find_run_by_suffix(recs, "fit-on")
        best = best_decode_record(recs)
        base_tg = float(base["metrics"]["tg_tps_mean"])
        best_tg = float(best["metrics"]["tg_tps_mean"])
        left_rows.append(
            {
                "name": name,
                "sub": sub_fmt.format(gib=model_size_gib(recs)),
                "col": col,
                "base_tg": base_tg,
                "best_tg": best_tg,
                "ratio": best_tg / base_tg,
                "best_strat": format_strategy_badge(best),
            }
        )

    # Right panel data: OLMoE-1B-7B thread scaling & KV RSS reduction
    olmoe_recs = grouped[("macbook-m2-8gb", "OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf")]
    r_t8 = find_run_by_suffix(olmoe_recs, "r2-verify-base")
    r_t4 = find_run_by_suffix(olmoe_recs, "r2-t4")
    r_full = best_decode_record(olmoe_recs)

    r_kv_f16 = find_run_by_suffix(olmoe_recs, "r2-verify-base")
    r_kv_q8 = find_run_by_suffix(olmoe_recs, "r2-kv-q8_0")
    r_kv_q4 = find_run_by_suffix(olmoe_recs, "r2-kv-q4_0")

    r_fg_f16 = find_run_by_suffix(olmoe_recs, "r1-verify-base")
    r_fg_q8 = find_run_by_suffix(olmoe_recs, "r1-kv-q8_0")
    r_fg_q4 = find_run_by_suffix(olmoe_recs, "r1-kv-q4_0")

    w, h = 1100, 620
    c = SvgCanvas(w, h)
    total_mb_runs = sum(len(grouped[k]) for _, _, k, _ in models)
    ok_mb_runs = sum(sum(1 for r in grouped[k] if r["metrics"]["status"] == "ok") for _, _, k, _ in models)
    mb_17_fit3 = float(find_run_by_suffix(grouped[("macbook-m2-8gb", "Qwen3-1.7B-Q4_K_M.gguf")], "r2-verify-base")["metrics"]["tg_tps_mean"])
    mb_4b_fit3 = float(find_run_by_suffix(grouped[("macbook-m2-8gb", "Qwen3-4B-Q4_K_M.gguf")], "r2-verify-base")["metrics"]["tg_tps_mean"])
    mb_4b_best = float(best_decode_record(grouped[("macbook-m2-8gb", "Qwen3-4B-Q4_K_M.gguf")])["metrics"]["tg_tps_mean"])
    add_header_footer(
        c,
        "MacBook Air M2 (8 GB Unified RAM): Auto-Fit Rescue, P-Core Scaling & KV RSS",
        f"Real verified Metal runs ({total_mb_runs} trials, {ok_mb_runs} ok; llama.cpp b13368, macOS 27.3, ctx=4096)",
        [
            f"Source: working/benchmarks/raw/macbook-m2-8gb-*.jsonl. Left baseline is Stage-1 default -fit on probe (Stage-3 3-rep -fit on: {mb_17_fit3:.2f} tok/s on 1.7B, {mb_4b_fit3:.2f} tok/s on 4B -> {mb_4b_best / mb_4b_fit3:.2f}× verified gain).",
            "Power states: 1.7B & 8B on battery (8B stopped cleanly at trial #22 after 18 swap timeouts + 1 Metal OOM; -ngl 2 -ub 128 passed full 3-rep); 4B battery→AC; OLMoE on AC. OLMoE full GPU uses -ngl all.",
        ],
    )

    # Panel A (Left): Baseline vs Best across 4 models
    ax0, ax1 = 152.0, 588.0
    ay0, ay1 = 110.0, 512.0
    c.rect(ax0, ay0, ax1 - ax0, ay1 - ay0, fill=C_PANEL, stroke=C_BORDER, rx=6)
    c.text(32, ay0 - 10, "A. Default auto-fit vs. OffloadOptimiser Best (tok/s)", size=12, fill=C_TEXT, weight="bold")

    # Panel A legend
    c.rect(ax0 + 10, ay0 + 10, 14, 10, fill=C_SLATE_BAR, rx=2)
    c.text(ax0 + 30, ay0 + 19, "Default -fit on", size=10, fill=C_SUB)
    c.rect(ax0 + 135, ay0 + 10, 14, 10, fill=C_BLUE, rx=2)
    c.text(ax0 + 155, ay0 + 19, "Best Dense", size=10, fill=C_SUB)
    c.rect(ax0 + 240, ay0 + 10, 14, 10, fill=C_TEAL, rx=2)
    c.text(ax0 + 260, ay0 + 19, "Best MoE", size=10, fill=C_SUB)
    c.rect(ax0 + 335, ay0 + 10, 14, 10, fill=C_VERMILION, rx=2)
    c.text(ax0 + 355, ay0 + 19, "8B Rescue", size=10, fill=C_SUB)

    plot_top_a = ay0 + 34
    max_x_a = 44.0
    for tick in range(0, 41, 10):
        tx = ax0 + (tick / max_x_a) * (ax1 - ax0)
        c.line(tx, plot_top_a, tx, ay1, stroke=C_GRID, dash="3,3" if tick > 0 else None)
        c.text(tx, ay1 + 17, f"{tick}", size=10, fill=C_SUB, anchor="middle")
    c.text((ax0 + ax1) / 2, ay1 + 36, "Decode Throughput (tokens / second)", size=11, fill=C_TEXT, weight="bold", anchor="middle")

    row_h = (ay1 - plot_top_a) / len(left_rows)
    for i, row in enumerate(left_rows):
        yc = plot_top_a + (i + 0.5) * row_h
        if i > 0:
            c.line(ax0, plot_top_a + i * row_h, ax1, plot_top_a + i * row_h, stroke=C_GRID, stroke_width=0.9)

        c.text(ax0 - 10, yc - 5, row["name"], size=11.8, fill=C_TEXT, weight="bold", anchor="end")
        c.text(ax0 - 10, yc + 10, row["sub"], size=9.0, fill=C_MUTED, anchor="end")

        bh = 18.0
        yb = yc - 30.0
        ybase = yc - 8.0
        w_best = max(3.0, (row["best_tg"] / max_x_a) * (ax1 - ax0))
        w_base = max(2.5, (row["base_tg"] / max_x_a) * (ax1 - ax0))

        # Colored winning bar (top)
        c.rect(ax0, yb, w_best, bh, fill=row["col"], rx=3)
        ratio_lbl = f"{row['ratio']:.1f}×" if row["ratio"] >= 2.0 else f"{row['ratio']:.2f}×"
        c.text(ax0 + w_best + 6, yb + 13.0, f"{row['best_tg']:.2f} ({ratio_lbl})", size=10.5, fill=row["col"], weight="bold")

        # Grey baseline bar (middle) — labeled strictly with -fit on
        c.rect(ax0, ybase, w_base, bh, fill=C_SLATE_BAR, rx=3)
        c.text(ax0 + w_base + 6, ybase + 12.8, f"{row['base_tg']:.2f} (-fit on)", size=9.4, fill=C_SUB)

        # Dedicated winning-config sub-line (bottom) — unambiguously linked to colored Best bar
        y_cfg = yc + 27.0
        c.text(ax0 + 2, y_cfg, "Best:", size=9.1, fill=row["col"], weight="bold")
        c.text(ax0 + 36, y_cfg, row["best_strat"], size=9.0, fill=C_TEXT, font=FONT_MONO)

    # Panel B (Top-Right): OLMoE-1B-7B P-core thread scaling
    bx0, bx1 = 638.0, 1068.0
    by0, by1 = 110.0, 294.0
    c.rect(bx0, by0, bx1 - bx0, by1 - by0, fill=C_PANEL, stroke=C_BORDER, rx=6)
    c.text(bx0, by0 - 10, "B. OLMoE-1B-7B: Apple M2 P-Core Thread Scaling (-ncmoe 1)", size=11.5, fill=C_TEXT, weight="bold")

    t_rows = [
        ("-ncmoe 1 · -t 8 (4P+4E)", float(r_t8["metrics"]["tg_tps_mean"]), C_SLATE_BAR, "E-core straggler limit"),
        ("-ncmoe 1 · -t 4 (4 P-cores)", float(r_t4["metrics"]["tg_tps_mean"]), C_AMBER, f"{float(r_t4['metrics']['tg_tps_mean']) / float(r_t8['metrics']['tg_tps_mean']):.2f}× vs -t 8"),
        ("Full Metal GPU (-ngl all)", float(r_full["metrics"]["tg_tps_mean"]), C_TEAL, "q8_0 KV, -lm none, -ub 256"),
    ]
    tx0 = bx0 + 162.0
    tx1 = bx1 - 14.0
    max_tx = 46.0
    for tick in [0, 10, 20, 30, 40]:
        gx = tx0 + (tick / max_tx) * (tx1 - tx0)
        c.line(gx, by0 + 14, gx, by1 - 24, stroke=C_GRID, dash="3,3" if tick > 0 else None)
        c.text(gx, by1 - 8, f"{tick}", size=9.2, fill=C_SUB, anchor="middle")

    tr_h = (by1 - 38 - by0) / len(t_rows)
    for i, (lbl, val, col, note) in enumerate(t_rows):
        yc = by0 + 14 + (i + 0.5) * tr_h
        c.text(tx0 - 8, yc + 3.5, lbl, size=9.5, fill=C_TEXT, weight="bold" if i > 0 else "normal", anchor="end")
        bw = max(4.0, (val / max_tx) * (tx1 - tx0))
        c.rect(tx0, yc - 13, bw, 26, fill=col, rx=3)
        if i == 2:
            # Place long note cleanly inside/beside without clipping
            c.text(tx0 + bw - 7, yc + 3.8, f"{val:.2f} tok/s", size=10.2, fill="#FFFFFF", weight="bold", anchor="end")
            c.text(tx0 + bw + 6, yc - 1, "q8_0 KV, -lm none", size=8.4, fill=C_TEAL, weight="bold")
            c.text(tx0 + bw + 6, yc + 10, "-ub 256 (best)", size=8.4, fill=C_SUB)
        else:
            c.text(tx0 + bw + 6, yc - 1, f"{val:.2f} tok/s", size=10.2, fill=C_TEXT, weight="bold")
            c.text(tx0 + bw + 6, yc + 10.5, note, size=8.5, fill=C_SUB)

    # Panel C (Bottom-Right): OLMoE-1B-7B KV Quantization Peak RSS Reduction
    cx0, cx1 = 638.0, 1068.0
    cy0, cy1 = 336.0, 512.0
    c.rect(cx0, cy0, cx1 - cx0, cy1 - cy0, fill=C_PANEL, stroke=C_BORDER, rx=6)
    c.text(cx0, cy0 - 10, "C. OLMoE-1B-7B: KV-Cache Quantization Peak RSS Savings", size=11.5, fill=C_TEXT, weight="bold")

    rss_f16_p = float(r_kv_f16["metrics"]["peak_rss_mb"])
    rss_q8_p = float(r_kv_q8["metrics"]["peak_rss_mb"])
    rss_q4_p = float(r_kv_q4["metrics"]["peak_rss_mb"])
    rss_f16_g = float(r_fg_f16["metrics"]["peak_rss_mb"])
    rss_q8_g = float(r_fg_q8["metrics"]["peak_rss_mb"])
    rss_q4_g = float(r_fg_q4["metrics"]["peak_rss_mb"])

    # Grouped vertical bars for f16 / q8_0 / q4_0 across Full GPU vs -ncmoe 1
    c_plot_x0, c_plot_x1 = cx0 + 56.0, cx1 - 18.0
    c_plot_y0, c_plot_y1 = cy0 + 28.0, cy1 - 28.0
    r_min, r_max = 3600.0, 4800.0

    def sy_c(rss: float) -> float:
        return c_plot_y1 - ((rss - r_min) / (r_max - r_min)) * (c_plot_y1 - c_plot_y0)

    for rt in [3600, 4000, 4400, 4800]:
        gy = sy_c(rt)
        c.line(c_plot_x0, gy, c_plot_x1, gy, stroke=C_GRID, dash="3,3")
        c.text(c_plot_x0 - 6, gy + 3.5, f"{rt}", size=9.2, fill=C_SUB, anchor="end")
    c.text(cx0 + 13, (c_plot_y0 + c_plot_y1) / 2, "Peak RSS (MiB)", size=9.6, fill=C_TEXT, weight="bold", anchor="middle", rotate=-90)

    # Legend inside Panel C top
    c.rect(c_plot_x0 + 6, cy0 + 8, 11, 9, fill=C_TEAL, rx=1.5)
    c.text(c_plot_x0 + 21, cy0 + 16, f"Full GPU (-{rss_f16_g - rss_q4_g:.0f} MiB)", size=9.2, fill=C_TEXT)
    c.rect(c_plot_x0 + 178, cy0 + 8, 11, 9, fill=C_AMBER, rx=1.5)
    c.text(c_plot_x0 + 193, cy0 + 16, f"-ncmoe 1 (-{rss_f16_p - rss_q4_p:.0f} MiB)", size=9.2, fill=C_TEXT)

    kv_groups = [
        ("f16 KV", rss_f16_g, rss_f16_p),
        ("q8_0 KV", rss_q8_g, rss_q8_p),
        ("q4_0 KV", rss_q4_g, rss_q4_p),
    ]
    gw = (c_plot_x1 - c_plot_x0) / len(kv_groups)
    bw_c = 34.0
    for i, (klbl, vg, vp) in enumerate(kv_groups):
        gx_mid = c_plot_x0 + (i + 0.5) * gw
        yg = sy_c(vg)
        yp = sy_c(vp)
        c.rect(gx_mid - bw_c - 3, yg, bw_c, c_plot_y1 - yg, fill=C_TEAL, rx=2.5)
        c.text(gx_mid - bw_c / 2 - 3, yg - 4, f"{vg:.0f}", size=9.0, fill=C_TEAL, weight="bold", anchor="middle")
        c.rect(gx_mid + 3, yp, bw_c, c_plot_y1 - yp, fill=C_AMBER, rx=2.5)
        c.text(gx_mid + bw_c / 2 + 3, yp - 4, f"{vp:.0f}", size=9.0, fill=C_AMBER_DARK, weight="bold", anchor="middle")
        c.text(gx_mid, c_plot_y1 + 15, klbl, size=10.0, fill=C_TEXT, weight="bold", anchor="middle")

    return save_chart(c, "chart-03-macbook-m2-8gb-v1", png_width=2200)


# ---------------------------------------------------------------------------
# Chart 4: iPhone 15 (6 GB RAM, A16 Bionic, PocketPal AI)
# ---------------------------------------------------------------------------
def build_chart_04_iphone15(
    grouped: dict[tuple[str, str], list[dict[str, Any]]],
) -> tuple[Path, Path]:
    q17 = grouped[("iphone-15", "Qwen3-1.7B-Q4_K_M.gguf")]
    smol = grouped[("iphone-15", "SmolLM2-1.7B-Instruct-Q4_K_M.gguf")]
    q4 = grouped[("iphone-15", "Qwen3-4B-Q4_K_M.gguf")]

    r_cpu = find_run_by_suffix(q17, "mobile_cpu_only")
    r_f16 = find_run_by_suffix(q17, "mobile_metal_gguf")
    r_q8 = find_run_by_suffix(q17, "mobile_metal_kv_q8")
    r_smol = smol[0]
    r_4b_f16 = find_run_by_suffix(q4, "mobile_metal_gguf")
    r_4b_q4 = find_run_by_suffix(q4, "mobile_metal_ctx1024_kv_q4")

    rows = [
        ("Qwen3-1.7B", "CPU-only (ngl=0, f16 KV)", r_cpu, C_SLATE_BAR),
        ("Qwen3-1.7B", "Metal GPU (f16 KV, ctx 2048)", r_f16, C_BLUE),
        ("Qwen3-1.7B", "Metal GPU (q8_0 KV, ctx 2048)", r_q8, C_TEAL),
        ("SmolLM2-1.7B†", "Metal GPU (f16 KV, ctx 2048)", r_smol, C_AMBER),
        ("Qwen3-4B†", "Metal GPU (f16 KV, ctx 2048)", r_4b_f16, C_PURPLE),
        ("Qwen3-4B†", "Metal GPU (q4_0 KV, ctx 1024)", r_4b_q4, C_VERMILION),
    ]

    w, h = 1080, 610
    c = SvgCanvas(w, h)
    metal_gain = float(r_q8["metrics"]["tg_tps_mean"]) / float(r_cpu["metrics"]["tg_tps_mean"])
    add_header_footer(
        c,
        "iPhone 15 (6 GB RAM, Apple A16 Bionic): PocketPal AI Decode & Cold-vs-Warm TTFT",
        f"Real mobile runs (iOS 27.3.1, PocketPal AI v1.25.1, Q4_K_M, battery) — Metal GPU delivers {metal_gain:.2f}× speedup over CPU-only",
        [
            "Source: working/benchmarks/raw/iphone-15-pocketpal.jsonl (6 ok runs, n_prompt=64, n_gen=128). Error bars on Qwen3-1.7B show ±1 SD across n=3 reps.",
            "†Single-repetition runs (repetitions=1) on SmolLM2-1.7B (file_size_bytes=0 in metadata) and Qwen3-4B (survived 6 GB iOS Jetsam ceiling). Right panel separates Rep-1 cold TTFT from cached mean TTFT.",
        ],
    )

    # Panel A (Left): Decode throughput horizontal bars
    ax0, ax1 = 205.0, 632.0
    ay0, ay1 = 122.0, 510.0
    c.rect(ax0, ay0, ax1 - ax0, ay1 - ay0, fill=C_PANEL, stroke=C_BORDER, rx=6)
    c.text(32, ay0 - 24, "A. Decode Throughput (tok/s) Across All 6 Mobile Configs", size=11.8, fill=C_TEXT, weight="bold")

    max_tg = 46.0
    for tick in [0, 10, 20, 30, 40]:
        tx = ax0 + (tick / max_tg) * (ax1 - ax0)
        c.line(tx, ay0, tx, ay1, stroke=C_GRID, dash="3,3" if tick > 0 else None)
        c.text(tx, ay1 + 17, f"{tick}", size=10, fill=C_SUB, anchor="middle")
    c.text((ax0 + ax1) / 2, ay1 + 36, "Decode Throughput (tokens / second)", size=11, fill=C_TEXT, weight="bold", anchor="middle")

    rh = (ay1 - ay0) / len(rows)
    for i, (mname, cfg_lbl, rec, col) in enumerate(rows):
        yc = ay0 + (i + 0.5) * rh
        if i in (3, 4):
            c.line(32, ay0 + i * rh, ax1, ay0 + i * rh, stroke=C_BORDER, stroke_width=1.0, dash="4,3")
        elif i > 0:
            c.line(ax0, ay0 + i * rh, ax1, ay0 + i * rh, stroke=C_GRID, stroke_width=0.8)

        c.text(ax0 - 10, yc - 3, mname, size=11.2, fill=C_TEXT, weight="bold", anchor="end")
        c.text(ax0 - 10, yc + 11, cfg_lbl, size=9.0, fill=C_MUTED, anchor="end")

        tg = float(rec["metrics"]["tg_tps_mean"])
        sd = float(rec["metrics"].get("tg_tps_stddev") or 0.0)
        reps = int(rec["workload"]["repetitions"])

        bw = (tg / max_tg) * (ax1 - ax0)
        c.rect(ax0, yc - 14, bw, 28, fill=col, rx=3.5)

        label_x = ax0 + bw + 8
        if reps >= 3 and sd > 0:
            x_lo = ax0 + ((tg - sd) / max_tg) * (ax1 - ax0)
            x_hi = ax0 + ((tg + sd) / max_tg) * (ax1 - ax0)
            c.line(x_lo, yc, x_hi, yc, stroke=C_TEXT, stroke_width=1.6)
            c.line(x_lo, yc - 4.5, x_lo, yc + 4.5, stroke=C_TEXT, stroke_width=1.6)
            c.line(x_hi, yc - 4.5, x_hi, yc + 4.5, stroke=C_TEXT, stroke_width=1.6)
            label_x = x_hi + 7
            val_txt = f"{tg:.2f} ± {sd:.2f}"
        else:
            val_txt = f"{tg:.2f} (n=1)"
        c.text(label_x, yc + 4, val_txt, size=10.3, fill=C_TEXT, weight="bold")

    # Panel B (Right): Cold Rep-1 TTFT vs Mean TTFT (ms)
    bx0, bx1 = 682.0, 1048.0
    by0, by1 = 122.0, 510.0
    c.rect(bx0, by0, bx1 - bx0, by1 - by0, fill=C_PANEL, stroke=C_BORDER, rx=6)
    c.text(bx0, by0 - 24, "B. Cold Rep-1 TTFT vs. Mean TTFT (ms)", size=11.8, fill=C_TEXT, weight="bold")

    # Legend cleanly above Panel B (zero bar overlap)
    c.rect(bx0, by0 - 15, 12, 9, fill=C_VERMILION, rx=2)
    c.text(bx0 + 17, by0 - 7, "Cold Rep-1 TTFT", size=9.6, fill=C_TEXT, weight="bold")
    c.rect(bx0 + 138, by0 - 15, 12, 9, fill=C_BLUE, rx=2)
    c.text(bx0 + 155, by0 - 7, "3-Rep Mean (KV-cached)", size=9.6, fill=C_SUB)

    max_ttft = 1580.0
    b_bar_x0 = bx0 + 10.0
    b_bar_w_max = bx1 - bx0 - 24.0
    for tick in [0, 400, 800, 1200]:
        tx = b_bar_x0 + (tick / max_ttft) * b_bar_w_max
        c.line(tx, by0, tx, by1, stroke=C_GRID, dash="3,3" if tick > 0 else None)
        c.text(tx, by1 + 17, f"{tick}", size=9.8, fill=C_SUB, anchor="middle")
    c.text((bx0 + bx1) / 2, by1 + 36, "Time to First Token — TTFT (ms, lower is better)", size=10.8, fill=C_TEXT, weight="bold", anchor="middle")

    # Same row vertical alignment as Panel A so reader scans straight across
    for i, (_mname, _cfg, rec, _col) in enumerate(rows):
        yc = ay0 + (i + 0.5) * rh
        if i in (3, 4):
            c.line(bx0, ay0 + i * rh, bx1, ay0 + i * rh, stroke=C_BORDER, stroke_width=1.0, dash="4,3")
        elif i > 0:
            c.line(bx0, ay0 + i * rh, bx1, ay0 + i * rh, stroke=C_GRID, stroke_width=0.8)

        samples = rec["metrics"].get("ttft_ms_samples") or []
        cold_ttft = float(samples[0]) if samples else float(rec["metrics"]["ttft_ms_mean"])
        mean_ttft = float(rec["metrics"]["ttft_ms_mean"])
        reps = int(rec["workload"]["repetitions"])

        if reps >= 3:
            w_cold = (cold_ttft / max_ttft) * b_bar_w_max
            w_mean = (mean_ttft / max_ttft) * b_bar_w_max
            c.rect(b_bar_x0, yc - 15, w_cold, 13, fill=C_VERMILION, rx=2.5)
            c.text(b_bar_x0 + w_cold + 5, yc - 4.5, f"{cold_ttft:.0f} ms (cold)", size=9.1, fill=C_VERMILION, weight="bold")
            c.rect(b_bar_x0, yc + 1, w_mean, 13, fill=C_BLUE, rx=2.5)
            c.text(b_bar_x0 + w_mean + 5, yc + 11.5, f"{mean_ttft:.0f} ms (mean)", size=9.1, fill=C_BLUE)
        else:
            w_cold = (cold_ttft / max_ttft) * b_bar_w_max
            c.rect(b_bar_x0, yc - 8, w_cold, 16, fill=C_VERMILION, rx=2.5)
            c.text(b_bar_x0 + w_cold + 5, yc + 3.5, f"{cold_ttft:.0f} ms (n=1)", size=9.3, fill=C_TEXT, weight="bold")

    return save_chart(c, "chart-04-iphone15-mobile-v1", png_width=2160)


# ---------------------------------------------------------------------------
# Chart 5: Cross-Device Constrained-Hardware Landscape
# ---------------------------------------------------------------------------
def build_chart_05_cross_device(
    grouped: dict[tuple[str, str], list[dict[str, Any]]],
) -> tuple[Path, Path]:
    # Collect all targets with valid non-zero file_size_bytes dynamically
    point_defs = [
        # iPhone 15 (6 GB)
        (("iphone-15", "Qwen3-1.7B-Q4_K_M.gguf"), "Qwen3-1.7B", "iphone-15", False, (8, -10), "start"),
        (("iphone-15", "Qwen3-4B-Q4_K_M.gguf"), "Qwen3-4B†", "iphone-15", False, (8, 5), "start"),
        # MacBook Air M2 (8 GB Unified)
        (("macbook-m2-8gb", "Qwen3-1.7B-Q4_K_M.gguf"), "Qwen3-1.7B", "macbook-m2-8gb", False, (8, 12), "start"),
        (("macbook-m2-8gb", "Qwen3-4B-Q4_K_M.gguf"), "Qwen3-4B", "macbook-m2-8gb", False, (8, 12), "start"),
        (("macbook-m2-8gb", "OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf"), "OLMoE-1B-7B (MoE)", "macbook-m2-8gb", True, (10, -8), "start"),
        (("macbook-m2-8gb", "Qwen3-8B-Q4_K_M.gguf"), "Qwen3-8B (rescue)", "macbook-m2-8gb", False, (10, 4), "start"),
        # Linux PC RTX 5070 (12 GB VRAM + 32 GB RAM)
        (("linux-rtx5070", "Qwen3-8B-Q4_K_M.gguf"), "Qwen3-8B (GGUF)", "linux-rtx5070", False, (-10, 4), "end"),
        (("linux-rtx5070", "Qwen3-14B-Q4_K_M.gguf"), "Qwen3-14B (GGUF)", "linux-rtx5070", False, (8, -6), "start"),
        (("linux-rtx5070", "Qwen3-8B-HF"), "Qwen3-8B (HF NF4)", "linux-rtx5070", False, (10, 4), "start"),
        (("linux-rtx5070", "Qwen3-30B-A3B-Q4_K_M.gguf"), "Qwen3-30B-A3B (MoE)", "linux-rtx5070", True, (-11, -10), "end"),
        (("linux-rtx5070", "Qwen3-32B-Q4_K_M.gguf"), "Qwen3-32B (Dense)", "linux-rtx5070", False, (-10, 4), "end"),
    ]

    points = []
    for key, label, dev, is_moe, (dx, dy), anchor in point_defs:
        recs = grouped[key]
        best = best_decode_record(recs, allow_single_rep=(dev == "iphone-15"))
        size_bytes = int(best["model"]["file_size_bytes"])
        size_gib = size_bytes / (1024**3)
        tg = float(best["metrics"]["tg_tps_mean"])
        points.append(
            {
                "key": key,
                "label": label,
                "dev": dev,
                "is_moe": is_moe,
                "size_gib": size_gib,
                "tg": tg,
                "dx": dx,
                "dy": dy,
                "anchor": anchor,
            }
        )

    # Also read SmolLM2-1.7B dynamically for summary box (omitted from GiB X-axis because file_size_bytes=0)
    smol_best = best_decode_record(grouped[("iphone-15", "SmolLM2-1.7B-Instruct-Q4_K_M.gguf")], allow_single_rep=True)
    smol_tg = float(smol_best["metrics"]["tg_tps_mean"])

    # Compute device run totals dynamically
    dev_counts: dict[str, tuple[int, int]] = {}
    for (dev, _mod), recs in grouped.items():
        tot, okc = dev_counts.get(dev, (0, 0))
        okc += sum(1 for r in recs if r["metrics"]["status"] == "ok")
        dev_counts[dev] = (tot + len(recs), okc)

    total_all = sum(v[0] for v in dev_counts.values())
    ok_all = sum(v[1] for v in dev_counts.values())

    hf_best = best_decode_record(grouped[("linux-rtx5070", "Qwen3-8B-HF")])
    hf_size_gib = int(hf_best["model"]["file_size_bytes"]) / (1024**3)
    hf_vram_mb = float(hf_best["metrics"]["peak_vram_mb"])
    mb8_best = best_decode_record(grouped[("macbook-m2-8gb", "Qwen3-8B-Q4_K_M.gguf")])
    mb8_base = find_run_by_suffix(grouped[("macbook-m2-8gb", "Qwen3-8B-Q4_K_M.gguf")], "fit-on")
    mb8_ratio = float(mb8_best["metrics"]["tg_tps_mean"]) / float(mb8_base["metrics"]["tg_tps_mean"])

    w, h = 1100, 650
    c = SvgCanvas(w, h)
    add_header_footer(
        c,
        "Cross-Device Constrained-Hardware Landscape: Best Verified Decode vs. Model Size",
        f"{total_all} real benchmark runs ({ok_all} ok) across 3 hardware tiers — showing the dense memory wall & MoE breakthrough",
        [
            f"Source: working/benchmarks/raw/*.jsonl (10 files). †iPhone 15 Qwen3-4B is n=1 rep. SmolLM2-1.7B ({smol_tg:.2f} tok/s, n=1) omitted from GiB axis because file_size_bytes=0 in metadata.",
            f"Qwen3-8B (HF NF4) plotted at its BF16 on-disk checkpoint size ({hf_size_gib:.2f} GiB) quantized on-the-fly to 4-bit NF4 ({hf_vram_mb:,.0f} MiB peak VRAM). Stars denote Mixture-of-Experts (MoE) architectures.",
        ],
    )

    px0, px1 = 80.0, 818.0
    py0, py1 = 104.0, 540.0
    c.rect(px0, py0, px1 - px0, py1 - py0, fill=C_PANEL, stroke=C_BORDER, rx=6)

    x_min, x_max = 0.0, 20.0
    y_min_l, y_max_l = math.log10(1.5), math.log10(150.0)

    def sx(gib: float) -> float:
        return px0 + ((gib - x_min) / (x_max - x_min)) * (px1 - px0)

    def sy(tg: float) -> float:
        return py1 - ((math.log10(max(tg, 1.5)) - y_min_l) / (y_max_l - y_min_l)) * (py1 - py0)

    # Interactive comfort reference band (>= 10 tok/s)
    y_10 = sy(10.0)
    c.rect(px0, py0, px1 - px0, y_10 - py0, fill=C_TEAL_LIGHT, opacity=0.22)
    c.line(px0, y_10, px1, y_10, stroke=C_TEAL, stroke_width=1.2, dash="5,4", opacity=0.7)

    # Gridlines
    for xt in range(0, 21, 2):
        gx = sx(xt)
        c.line(gx, py0, gx, py1, stroke=C_GRID, dash="3,3" if xt > 0 else None)
        c.text(gx, py1 + 17, f"{xt}", size=10, fill=C_SUB, anchor="middle")
    for yt in [2, 5, 10, 20, 40, 80, 120]:
        gy = sy(yt)
        c.line(px0, gy, px1, gy, stroke=C_GRID, dash="3,3")
        c.text(px0 - 8, gy + 3.5, f"{yt}", size=10, fill=C_SUB, anchor="end")

    c.text((px0 + px1) / 2, py1 + 37, "Model Checkpoint Size on Disk (GiB)", size=11.2, fill=C_TEXT, weight="bold", anchor="middle")
    c.text(24, (py0 + py1) / 2, "Best Verified Decode Throughput (tok/s, log scale)", size=11.2, fill=C_TEXT, weight="bold", anchor="middle", rotate=-90)

    # Device memory ceiling vertical lines (computed dynamically from device metadata)
    ip_mem_gib = float(grouped[("iphone-15", "Qwen3-1.7B-Q4_K_M.gguf")][0]["device"]["ram_total_mb"]) / 1024.0
    mb_mem_gib = float(grouped[("macbook-m2-8gb", "Qwen3-1.7B-Q4_K_M.gguf")][0]["device"]["ram_total_mb"]) / 1024.0
    rtx_vram_gib = float(grouped[("linux-rtx5070", "Qwen3-30B-A3B-Q4_K_M.gguf")][0]["device"]["vram_total_mb"]) / 1024.0
    ceilings = [
        (ip_mem_gib, f"iPhone 15\n{ip_mem_gib:.0f} GB RAM", C_TEAL, py0 + 18),
        (mb_mem_gib, f"MacBook M2\n{mb_mem_gib:.0f} GB Unified", C_AMBER_DARK, py0 + 18),
        (rtx_vram_gib, f"RTX 5070\n{rtx_vram_gib:.0f} GB VRAM", C_BLUE, py0 + 18),
    ]
    for gib_c, clbl, col, top_y in ceilings:
        cx = sx(gib_c)
        c.line(cx, py0, cx, py1, stroke=col, stroke_width=1.5, dash="5,4", opacity=0.75)
        lines = clbl.split("\n")
        c.text(cx + 4, top_y, lines[0], size=9.0, fill=col, weight="bold", halo="#F0FDF4", halo_width=3.5)
        c.text(cx + 4, top_y + 11, lines[1], size=8.6, fill=col, halo="#F0FDF4", halo_width=3.5)

    # Interactive reference label rendered after ceiling lines with crisp halo
    c.text(sx(11.75), y_10 - 7, "Interactive reading speed (~10 tok/s)", size=9.3, fill=C_TEAL, weight="bold", anchor="end", halo="#FFFFFF", halo_width=4.5)

    dev_colors = {
        "iphone-15": C_TEAL,
        "macbook-m2-8gb": C_AMBER_DARK,
        "linux-rtx5070": C_BLUE,
    }

    # Connect dense scaling curves per device (sorted by GiB, excluding MoE & HF BF16)
    for dev_id in ["iphone-15", "macbook-m2-8gb", "linux-rtx5070"]:
        dense_pts = sorted(
            [p for p in points if p["dev"] == dev_id and not p["is_moe"] and p["key"][1] != "Qwen3-8B-HF"],
            key=lambda p: p["size_gib"],
        )
        if len(dense_pts) >= 2:
            c.polyline(
                [(sx(p["size_gib"]), sy(p["tg"])) for p in dense_pts],
                stroke=dev_colors[dev_id],
                stroke_width=1.8,
                dash="4,3",
                opacity=0.65,
            )

    # Plot markers & labels
    for p in points:
        px, py = sx(p["size_gib"]), sy(p["tg"])
        col = dev_colors[p["dev"]]
        if p["is_moe"]:
            c.star(px, py, 9.5, 4.5, fill=col, stroke="#FFFFFF", stroke_width=1.5)
        elif p["dev"] == "iphone-15":
            c.circle(px, py, 6.2, fill=col, stroke="#FFFFFF", stroke_width=1.6)
        elif p["dev"] == "macbook-m2-8gb":
            c.rect(px - 5.5, py - 5.5, 11, 11, fill=col, stroke="#FFFFFF", stroke_width=1.6, rx=1.8)
        else:
            c.polygon([(px, py - 7), (px + 6.8, py + 5.5), (px - 6.8, py + 5.5)], fill=col, stroke="#FFFFFF", stroke_width=1.6)

        tx = px + p["dx"]
        ty = py + p["dy"]
        c.text(
            tx,
            ty,
            f"{p['label']} ({p['tg']:.1f})",
            size=9.6,
            fill=col if p["is_moe"] else C_TEXT,
            weight="bold" if p["is_moe"] else "normal",
            anchor=p["anchor"],
            halo="#FFFFFF",
            halo_width=4.5,
        )

    # Right sidebar: Hardware Tier Summary Cards
    sx0 = 840.0
    sw = 228.0
    c.text(sx0, py0 - 8, "3 Hardware Tiers Tested", size=11.8, fill=C_TEXT, weight="bold")

    cards = [
        (
            "Desktop GPU",
            "Linux · RTX 5070 12 GB",
            "Ryzen 7 7800X3D · 32 GB RAM",
            C_BLUE,
            C_BLUE_LIGHT,
            [
                f"Runs: {dev_counts['linux-rtx5070'][0]} ({dev_counts['linux-rtx5070'][1]} ok)",
                f"8B GGUF: {best_decode_record(grouped[('linux-rtx5070', 'Qwen3-8B-Q4_K_M.gguf')])['metrics']['tg_tps_mean']:.2f} tok/s",
                f"30B MoE: {best_decode_record(grouped[('linux-rtx5070', 'Qwen3-30B-A3B-Q4_K_M.gguf')])['metrics']['tg_tps_mean']:.2f} tok/s",
                f"32B Dense: {best_decode_record(grouped[('linux-rtx5070', 'Qwen3-32B-Q4_K_M.gguf')])['metrics']['tg_tps_mean']:.2f} tok/s",
            ],
        ),
        (
            "Unified-RAM Laptop",
            "MacBook Air M2 · 8 GB",
            "Apple M2 (4P+4E) · macOS 27.3",
            C_AMBER_DARK,
            C_AMBER_LIGHT,
            [
                f"Runs: {dev_counts['macbook-m2-8gb'][0]} ({dev_counts['macbook-m2-8gb'][1]} ok)",
                f"OLMoE 7B: {best_decode_record(grouped[('macbook-m2-8gb', 'OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf')])['metrics']['tg_tps_mean']:.2f} tok/s",
                f"1.7B / 4B: {best_decode_record(grouped[('macbook-m2-8gb', 'Qwen3-1.7B-Q4_K_M.gguf')])['metrics']['tg_tps_mean']:.1f} / {best_decode_record(grouped[('macbook-m2-8gb', 'Qwen3-4B-Q4_K_M.gguf')])['metrics']['tg_tps_mean']:.1f}",
                f"8B Rescue: {float(mb8_best['metrics']['tg_tps_mean']):.2f} tok/s ({mb8_ratio:.1f}×)",
            ],
        ),
        (
            "Mobile SoC (Jetsam)",
            "iPhone 15 · 6 GB RAM",
            "A16 Bionic · PocketPal AI",
            C_TEAL,
            C_TEAL_LIGHT,
            [
                f"Runs: {dev_counts['iphone-15'][0]} ({dev_counts['iphone-15'][1]} ok)",
                f"Qwen3-1.7B: {best_decode_record(grouped[('iphone-15', 'Qwen3-1.7B-Q4_K_M.gguf')], allow_single_rep=True)['metrics']['tg_tps_mean']:.2f} tok/s",
                f"SmolLM2-1.7B†: {smol_tg:.2f} tok/s",
                f"Qwen3-4B†: {best_decode_record(grouped[('iphone-15', 'Qwen3-4B-Q4_K_M.gguf')], allow_single_rep=True)['metrics']['tg_tps_mean']:.2f} tok/s",
            ],
        ),
    ]

    cy_card = py0
    for tier, hw, sub, fg, bg, bullets in cards:
        ch = 114.0
        c.rect(sx0, cy_card, sw, ch, fill="#FFFFFF", stroke=fg, stroke_width=1.4, rx=6)
        c.rect(sx0, cy_card, sw, 24, fill=bg, rx=6)
        c.rect(sx0, cy_card + 16, sw, 8, fill=bg)
        c.text(sx0 + 10, cy_card + 16, f"{tier} · {hw.split('·')[1].strip()}", size=9.6, fill=fg, weight="bold")
        c.text(sx0 + 10, cy_card + 36, f"{hw.split('·')[0].strip()} ({sub})", size=8.4, fill=C_SUB)
        for bi, btxt in enumerate(bullets):
            c.text(sx0 + 12, cy_card + 52 + bi * 14.5, f"• {btxt}", size=9.2, fill=C_TEXT)
        cy_card += ch + 12.0

    # Marker legend box at bottom-right
    c.rect(sx0, cy_card, sw, 68, fill=C_PANEL, stroke=C_BORDER, rx=6)
    c.text(sx0 + 10, cy_card + 16, "Shape Key", size=9.8, fill=C_TEXT, weight="bold")
    c.polygon([(sx0 + 18, cy_card + 27), (sx0 + 23, cy_card + 36), (sx0 + 13, cy_card + 36)], fill=C_BLUE)
    c.text(sx0 + 30, cy_card + 35, "RTX 5070", size=9.0, fill=C_SUB)
    c.rect(sx0 + 104, cy_card + 27, 9, 9, fill=C_AMBER_DARK, rx=1.5)
    c.text(sx0 + 119, cy_card + 35, "MacBook M2", size=9.0, fill=C_SUB)
    c.circle(sx0 + 18, cy_card + 52, 4.8, fill=C_TEAL)
    c.text(sx0 + 30, cy_card + 55, "iPhone 15", size=9.0, fill=C_SUB)
    c.star(sx0 + 109, cy_card + 51, 7.0, 3.2, fill=C_SLATE_DARK, stroke="#FFFFFF", stroke_width=1.0)
    c.text(sx0 + 119, cy_card + 55, "MoE Architecture", size=9.0, fill=C_TEXT, weight="bold")

    return save_chart(c, "chart-05-cross-device-overview-v1", png_width=2200)


def main() -> int:
    records = load_all_records()
    grouped = group_records(records)
    print(f"Loaded {len(records)} real benchmark records across {len(grouped)} (device, model) groups from {RAW_DIR}")

    generators = [
        ("Chart 01 (RTX 5070 Speedup)", build_chart_01_rtx5070_speedup),
        ("Chart 02 (RTX 5070 Pareto)", build_chart_02_rtx5070_pareto),
        ("Chart 03 (MacBook Air M2)", build_chart_03_macbook_m2),
        ("Chart 04 (iPhone 15 Mobile)", build_chart_04_iphone15),
        ("Chart 05 (Cross-Device Landscape)", build_chart_05_cross_device),
    ]
    for title, fn in generators:
        svg_p, png_p = fn(grouped)
        print(f"  [ok] {title}: {svg_p.relative_to(ROOT)} ({svg_p.stat().st_size:,} B), {png_p.relative_to(ROOT)} ({png_p.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
