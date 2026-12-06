"""Step 2A: Decoding Strategies Benchmark on LoRA-Adapted DistilGPT2.

Loads base distilgpt2 + the Step 1 Cebuano LoRA adapter
(checkpoints/distilgpt2-cebuano-lora) and compares four autoregressive decoding
strategies across canonical Cebuano prompts P1-P5:
1. Greedy Decoding (do_sample=False)
2. Top-k Sampling (do_sample=True, top_k=50, temperature=0.8)
3. Nucleus / Top-p Sampling (do_sample=True, top_p=0.9, top_k=0, temperature=0.8)
4. Beam Search (do_sample=False, num_beams=4, no_repeat_ngram_size=2, early_stopping=True)

Outputs:
- results/step2_decoding_summary.json
- results/step2_decoding_comparison.md
- results/step2_decoding_chart.png
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from step0_baseline import PROMPTS  # noqa: E402

STRATEGIES: list[dict[str, Any]] = [
    {
        "id": "greedy",
        "label": "Greedy",
        "color": "#2b6cb0",
        "gen_kwargs": {"do_sample": False},
        "config_desc": "do_sample=False",
    },
    {
        "id": "top_k",
        "label": "Top-k (k=50)",
        "color": "#dd6b20",
        "gen_kwargs": {"do_sample": True, "top_k": 50, "temperature": 0.8},
        "config_desc": "do_sample=True, top_k=50, temperature=0.8",
    },
    {
        "id": "top_p",
        "label": "Nucleus Top-p (p=0.9)",
        "color": "#2f855a",
        "gen_kwargs": {"do_sample": True, "top_p": 0.9, "top_k": 0, "temperature": 0.8},
        "config_desc": "do_sample=True, top_p=0.9, top_k=0, temperature=0.8",
    },
    {
        "id": "beam_search",
        "label": "Beam Search (b=4)",
        "color": "#6b46c1",
        "gen_kwargs": {
            "do_sample": False,
            "num_beams": 4,
            "no_repeat_ngram_size": 2,
            "early_stopping": True,
        },
        "config_desc": "do_sample=False, num_beams=4, no_repeat_ngram_size=2, early_stopping=True",
    },
]


def compute_lexical_metrics(text: str) -> dict[str, Any]:
    """Compute word-level distinct-n and n-gram repetition rates."""
    words = [w.strip(".,!?;:\"'()[]{}").lower() for w in text.split()]
    words = [w for w in words if w]
    n_words = len(words)

    def distinct_n(n: int) -> float:
        if n_words < n or n_words == 0:
            return 1.0 if n_words > 0 else 0.0
        ngrams = [tuple(words[i : i + n]) for i in range(n_words - n + 1)]
        if not ngrams:
            return 0.0
        return len(set(ngrams)) / len(ngrams)

    d1 = distinct_n(1)
    d2 = distinct_n(2)
    d3 = distinct_n(3)
    return {
        "generated_words": n_words,
        "distinct_1": round(d1, 4),
        "distinct_2": round(d2, 4),
        "distinct_3": round(d3, 4),
        "rep_2": round(1.0 - d2, 4),
        "rep_3": round(1.0 - d3, 4),
    }


def sync_device(device: torch.device) -> None:
    """Synchronize CUDA stream before reading wall-clock timer."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def run_decoding_benchmark(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    max_new_tokens: int = 60,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run all 4 decoding strategies across PROMPTS and compute per-prompt and aggregate stats."""
    per_prompt_results: list[dict[str, Any]] = []
    strategy_records: dict[str, list[dict[str, Any]]] = {s["id"]: [] for s in STRATEGIES}

    for prompt_entry in PROMPTS:
        inputs = tokenizer(prompt_entry["prompt"], return_tensors="pt").to(device)
        prompt_len = int(inputs["input_ids"].shape[1])
        prompt_outputs: dict[str, Any] = {}

        for strat in STRATEGIES:
            set_seed(seed)
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "use_cache": True,
                "pad_token_id": tokenizer.eos_token_id,
                **strat["gen_kwargs"],
            }
            sync_device(device)
            t0 = time.perf_counter()
            out_ids = model.generate(**inputs, **gen_kwargs)
            sync_device(device)
            elapsed_s = time.perf_counter() - t0

            new_ids = out_ids[0, prompt_len:]
            gen_tokens = int(new_ids.shape[0])
            continuation = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            lex = compute_lexical_metrics(continuation)
            latency_ms = round(elapsed_s * 1000.0, 2)
            tok_per_sec = round(gen_tokens / elapsed_s, 2) if elapsed_s > 0 else 0.0

            rec = {
                "strategy_id": strat["id"],
                "strategy_label": strat["label"],
                "continuation": continuation,
                "generated_tokens": gen_tokens,
                "latency_ms": latency_ms,
                "tokens_per_sec": tok_per_sec,
                **lex,
            }
            prompt_outputs[strat["id"]] = rec
            strategy_records[strat["id"]].append(rec)

        per_prompt_results.append(
            {
                "id": prompt_entry["id"],
                "register": prompt_entry["register"],
                "prompt": prompt_entry["prompt"],
                "prompt_tokens": prompt_len,
                "strategies": prompt_outputs,
            }
        )

    aggregate: dict[str, Any] = {}
    for strat in STRATEGIES:
        recs = strategy_records[strat["id"]]
        aggregate[strat["id"]] = {
            "label": strat["label"],
            "config_desc": strat["config_desc"],
            "mean_distinct_1": round(statistics.mean(r["distinct_1"] for r in recs), 4),
            "mean_distinct_2": round(statistics.mean(r["distinct_2"] for r in recs), 4),
            "mean_distinct_3": round(statistics.mean(r["distinct_3"] for r in recs), 4),
            "mean_rep_2": round(statistics.mean(r["rep_2"] for r in recs), 4),
            "mean_rep_3": round(statistics.mean(r["rep_3"] for r in recs), 4),
            "mean_latency_ms": round(statistics.mean(r["latency_ms"] for r in recs), 2),
            "mean_tokens_per_sec": round(statistics.mean(r["tokens_per_sec"] for r in recs), 2),
        }

    return per_prompt_results, aggregate


def plot_decoding_chart(aggregate: dict[str, Any], out_path: Path) -> None:
    """Create 2-panel chart comparing lexical diversity/repetition and latency."""
    labels = [aggregate[s["id"]]["label"] for s in STRATEGIES]
    d2_vals = [aggregate[s["id"]]["mean_distinct_2"] for s in STRATEGIES]
    rep3_vals = [aggregate[s["id"]]["mean_rep_3"] for s in STRATEGIES]
    lat_vals = [aggregate[s["id"]]["mean_latency_ms"] for s in STRATEGIES]
    colors = [s["color"] for s in STRATEGIES]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    x = list(range(len(STRATEGIES)))
    width = 0.34

    # Panel A: Distinct-2 vs Rep-3
    b1 = axes[0].bar(
        [i - width / 2 for i in x],
        d2_vals,
        width,
        label="Mean Distinct-2 (Higher = More Diverse)",
        color="#2b6cb0",
    )
    b2 = axes[0].bar(
        [i + width / 2 for i in x],
        rep3_vals,
        width,
        label="Mean 3-gram Repetition (Lower = Less Looping)",
        color="#dd6b20",
    )
    axes[0].set_title("Step 2A: Diversity vs. Repetition Across Strategies", fontsize=11, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    axes[0].set_ylabel("Ratio (0.0 to 1.0)")
    axes[0].set_ylim(0, 1.15)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5, loc="upper right")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)

    # Panel B: Mean Latency (ms)
    b3 = axes[1].bar(x, lat_vals, width=0.5, color=colors)
    axes[1].set_title("Mean Generation Latency per Prompt (60 New Tokens)", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    axes[1].set_ylabel("Mean Latency (ms)")
    axes[1].set_ylim(0, max(lat_vals) * 1.25 if lat_vals else 100)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar in b3:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + max(lat_vals) * 0.02, f"{h:.1f} ms", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_comparison_markdown(
    summary: dict[str, Any],
    out_path: Path,
) -> None:
    """Write a readable Markdown report comparing all 4 decoding strategies across P1-P5."""
    agg = summary["aggregate"]
    lines: list[str] = [
        "# Step 2A: Decoding Strategies Benchmark (LoRA-Adapted DistilGPT2)",
        "",
        f"- **Model:** `{summary['model']}`",
        f"- **Device:** `{summary['device']}` (`{summary['device_name']}`)",
        f"- **Settings:** `max_new_tokens={summary['max_new_tokens']}`, `use_cache=True`, `seed={summary['seed']}`",
        "",
        "## 1. Aggregate Strategy Comparison (`P1`–`P5`)",
        "",
        "| Strategy | Config | Mean Distinct-1 | Mean Distinct-2 | Mean Rep-3 | Mean Latency (ms) | Throughput (tok/s) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for strat in STRATEGIES:
        s = agg[strat["id"]]
        lines.append(
            f"| **{s['label']}** | `{s['config_desc']}` | {s['mean_distinct_1']:.4f} | "
            f"{s['mean_distinct_2']:.4f} | {s['mean_rep_3']:.4f} | {s['mean_latency_ms']:.2f} | {s['mean_tokens_per_sec']:.2f} |"
        )

    lines.extend(["", "## 2. Per-Prompt Side-by-Side Continuations", ""])
    for entry in summary["prompts"]:
        lines.append(f"### {entry['id']} ({entry['register']})")
        lines.append(f"- **Prompt:** `{entry['prompt']}`")
        for strat in STRATEGIES:
            rec = entry["strategies"][strat["id"]]
            cont = rec["continuation"].replace("\n", " ")
            lines.append(
                f"- **{strat['label']}** (`distinct-2={rec['distinct_2']:.3f}`, `rep-3={rec['rep_3']:.3f}`, `{rec['latency_ms']:.1f} ms`): {cont}"
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main(
    lora_dir: str | Path = "checkpoints/distilgpt2-cebuano-lora",
    max_new_tokens: int = 60,
    seed: int = 42,
    device_arg: str = "auto",
) -> dict[str, Any]:
    """Run Step 2A decoding benchmark and save JSON, Markdown, and chart outputs."""
    project_root = Path(__file__).resolve().parent.parent
    lora_path = Path(lora_dir)
    if not lora_path.is_absolute():
        lora_path = project_root / lora_path

    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Step 2A Decoding Benchmark on {device.type} ({device_name})...")

    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained("distilgpt2")
    model = PeftModel.from_pretrained(base_model, lora_path).to(device)
    model.eval()

    per_prompt_results, aggregate = run_decoding_benchmark(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )

    summary = {
        "model": f"distilgpt2 + {lora_dir}",
        "device": device.type,
        "device_name": device_name,
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "aggregate": aggregate,
        "prompts": per_prompt_results,
    }

    json_path = results_dir / "step2_decoding_summary.json"
    md_path = results_dir / "step2_decoding_comparison.md"
    chart_path = results_dir / "step2_decoding_chart.png"

    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_comparison_markdown(summary, md_path)
    plot_decoding_chart(aggregate, chart_path)

    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")
    print(f"Saved: {chart_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 2A: Decoding strategies benchmark on LoRA DistilGPT2.")
    parser.add_argument("--lora-dir", default="checkpoints/distilgpt2-cebuano-lora")
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    main(
        lora_dir=args.lora_dir,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        device_arg=args.device,
    )
