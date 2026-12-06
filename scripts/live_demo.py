"""Teams Oral Defense Live Demo: Cebuano DistilGPT2 (Steps 0-2).

Pre-loads base distilgpt2 (Step 0) and the LoRA-adapted Cebuano model (Step 1)
once at startup, then runs fast, readable live demonstrations:
  1. compare  - BPE tokenization breakdown + Step 0 vs. Step 1 LoRA continuations
  2. decoding - Step 2A live comparison (Greedy, Top-k, Top-p, Beam Search)
  3. kvcache  - Step 2B live KV-cache speedometer (use_cache=False vs. True)
  4. interactive - Menu-driven loop supporting preset or custom panelist prompts
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from step0_baseline import PROMPTS, format_bpe_tokens  # noqa: E402
from step2a_decoding import STRATEGIES, compute_lexical_metrics, sync_device  # noqa: E402

SAMPLE_WORDS = [
    ("kagamhanan", "government"),
    ("eskwelahan", "school"),
    ("kapulisan", "police"),
]


def get_prompt_text(prompt_id: str, custom_prompt: str | None = None) -> str:
    """Resolve prompt text from custom override or canonical PROMPTS list."""
    if custom_prompt and custom_prompt.strip():
        return custom_prompt.strip()
    for entry in PROMPTS:
        if entry["id"] == prompt_id:
            return entry["prompt"]
    raise KeyError(f"Unknown prompt_id {prompt_id!r}. Choose from {[p['id'] for p in PROMPTS]}.")


def load_models(
    lora_dir: Path,
    device: torch.device,
) -> tuple[Any, Any, Any]:
    """Load tokenizer, untouched base distilgpt2, and LoRA-adapted model."""
    print(f"Loading tokenizer, base distilgpt2, and LoRA adapter on {device.type}...")
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained("distilgpt2").to(device)
    base_model.eval()

    lora_base = AutoModelForCausalLM.from_pretrained("distilgpt2")
    lora_model = PeftModel.from_pretrained(lora_base, lora_dir).to(device)
    lora_model.eval()
    print("Models ready.\n")
    return tokenizer, base_model, lora_model


@torch.no_grad()
def generate_one(
    model: Any,
    tokenizer: Any,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    seed: int = 42,
    **gen_kwargs: Any,
) -> tuple[str, float, int]:
    """Generate continuation and return (text, latency_ms, generated_tokens)."""
    set_seed(seed)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = int(inputs["input_ids"].shape[1])

    sync_device(device)
    t0 = time.perf_counter()
    out_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
        use_cache=gen_kwargs.pop("use_cache", True),
        **gen_kwargs,
    )
    sync_device(device)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    new_ids = out_ids[0, prompt_len:]
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    return text, latency_ms, int(new_ids.shape[0])


def run_compare(
    tokenizer: Any,
    base_model: Any,
    lora_model: Any,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 50,
    seed: int = 42,
) -> None:
    """Demo 1: Live BPE fragmentation + Step 0 vs. Step 1 LoRA continuations."""
    print("=" * 72)
    print("DEMO 1: BPE TOKENIZER FRAGMENTATION & STEP 0 vs. STEP 1 LoRA")
    print("=" * 72)
    for ceb, eng in SAMPLE_WORDS:
        ceb_toks = tokenizer.tokenize(ceb)
        eng_toks = tokenizer.tokenize(eng)
        print(
            f"  {ceb:12s} ({len(ceb_toks)} tok): {format_bpe_tokens(ceb_toks)}"
            f"   vs.   {eng:10s} ({len(eng_toks)} tok): {format_bpe_tokens(eng_toks)}"
        )

    print(f"\nPrompt: {prompt!r}\n")

    s0_text, s0_ms, _ = generate_one(
        base_model,
        tokenizer,
        prompt,
        device,
        max_new_tokens=max_new_tokens,
        seed=seed,
        do_sample=True,
        top_p=0.9,
        top_k=0,
        temperature=0.8,
    )
    s1_text, s1_ms, _ = generate_one(
        lora_model,
        tokenizer,
        prompt,
        device,
        max_new_tokens=max_new_tokens,
        seed=seed,
        do_sample=True,
        top_p=0.9,
        top_k=0,
        temperature=0.8,
    )

    print(f"[Step 0 - Untouched distilgpt2 | {s0_ms:.0f} ms]")
    print(f"  {s0_text}\n")
    print(f"[Step 1 - LoRA Adapted (r=32, 1.94% params) + Top-p | {s1_ms:.0f} ms]")
    print(f"  {s1_text}\n")


def run_decoding(
    tokenizer: Any,
    lora_model: Any,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 50,
    seed: int = 42,
) -> None:
    """Demo 2: Step 2A live comparison of Greedy, Top-k, Top-p, and Beam Search."""
    print("=" * 72)
    print("DEMO 2: STEP 2A DECODING STRATEGIES COMPARISON")
    print("=" * 72)
    print(f"Prompt: {prompt!r}\n")

    for strat in STRATEGIES:
        kwargs = dict(strat["gen_kwargs"])
        text, latency_ms, _ = generate_one(
            lora_model,
            tokenizer,
            prompt,
            device,
            max_new_tokens=max_new_tokens,
            seed=seed,
            **kwargs,
        )
        lex = compute_lexical_metrics(text)
        print(
            f"[{strat['label']}] distinct-2={lex['distinct_2']:.3f} | "
            f"rep-3={lex['rep_3']:.3f} | {latency_ms:.0f} ms"
        )
        print(f"  {text}\n")


@torch.no_grad()
def run_kvcache(
    tokenizer: Any,
    lora_model: Any,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 128,
) -> None:
    """Demo 3: Step 2B live KV-cache speedometer (use_cache=False vs. True)."""
    print("=" * 72)
    print(f"DEMO 3: STEP 2B KV-CACHE SPEEDOMETER ({max_new_tokens} NEW TOKENS)")
    print("=" * 72)
    print(f"Prompt: {prompt!r}\n")

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    gen_args = {
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": tokenizer.eos_token_id,
    }

    # Quick warm-up
    _ = lora_model.generate(**inputs, max_new_tokens=8, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)

    sync_device(device)
    t0 = time.perf_counter()
    out_nocache = lora_model.generate(**inputs, use_cache=False, **gen_args)
    sync_device(device)
    t_nocache = time.perf_counter() - t0

    sync_device(device)
    t0 = time.perf_counter()
    out_cache = lora_model.generate(**inputs, use_cache=True, **gen_args)
    sync_device(device)
    t_cache = time.perf_counter() - t0

    identical = bool(torch.equal(out_nocache, out_cache))
    speedup = t_nocache / t_cache if t_cache > 0 else 0.0
    saved_pct = (1.0 - (t_cache / t_nocache)) * 100.0 if t_nocache > 0 else 0.0

    print(f"  use_cache=False : {t_nocache:.3f}s ({(t_nocache * 1000 / max_new_tokens):.2f} ms/tok)")
    print(f"  use_cache=True  : {t_cache:.3f}s ({(t_cache * 1000 / max_new_tokens):.2f} ms/tok)")
    print(f"  Speedup         : {speedup:.2f}x ({saved_pct:.1f}% latency saved)")
    print(f"  outputs_identical: {identical}\n")


def run_interactive(
    tokenizer: Any,
    base_model: Any,
    lora_model: Any,
    device: torch.device,
    max_new_tokens: int = 50,
) -> None:
    """Menu-driven live demo loop for Teams defense."""
    current_prompt = get_prompt_text("P4_literary")
    while True:
        print("-" * 72)
        print(f"Current Prompt: {current_prompt!r}")
        print("Options:")
        print("  [1] Demo 1: BPE Split + Step 0 vs. Step 1 LoRA")
        print("  [2] Demo 2: Step 2A Decoding Strategies (Greedy/Top-k/Top-p/Beam)")
        print("  [3] Demo 3: Step 2B KV-Cache Speedometer (128 tokens)")
        print("  [p] Select preset prompt (P1-P5) or enter custom prompt")
        print("  [q] Quit")
        choice = input("Select option: ").strip().lower()

        if choice == "1":
            run_compare(tokenizer, base_model, lora_model, current_prompt, device, max_new_tokens=max_new_tokens)
        elif choice == "2":
            run_decoding(tokenizer, lora_model, current_prompt, device, max_new_tokens=max_new_tokens)
        elif choice == "3":
            run_kvcache(tokenizer, lora_model, current_prompt, device, max_new_tokens=128)
        elif choice == "p":
            for i, entry in enumerate(PROMPTS, start=1):
                print(f"  [{i}] {entry['id']} ({entry['register']}): {entry['prompt']}")
            sel = input("Enter 1-5 or type custom Cebuano prompt: ").strip()
            if sel in {"1", "2", "3", "4", "5"}:
                current_prompt = PROMPTS[int(sel) - 1]["prompt"]
            elif sel:
                current_prompt = sel
        elif choice == "q":
            break
        else:
            print("Invalid option. Choose 1, 2, 3, p, or q.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Oral Defense Live Demo (Steps 0-2).")
    parser.add_argument("--mode", choices=["interactive", "compare", "decoding", "kvcache"], default="interactive")
    parser.add_argument("--prompt-id", default="P4_literary")
    parser.add_argument("--prompt", default=None, help="Custom Cebuano prompt override")
    parser.add_argument("--lora-dir", default="checkpoints/distilgpt2-cebuano-lora")
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    lora_path = Path(args.lora_dir)
    if not lora_path.is_absolute():
        lora_path = project_root / lora_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    tokenizer, base_model, lora_model = load_models(lora_path, device)
    prompt = get_prompt_text(args.prompt_id, args.prompt)

    if args.mode == "interactive":
        run_interactive(tokenizer, base_model, lora_model, device, max_new_tokens=args.max_new_tokens)
    elif args.mode == "compare":
        run_compare(tokenizer, base_model, lora_model, prompt, device, max_new_tokens=args.max_new_tokens)
    elif args.mode == "decoding":
        run_decoding(tokenizer, lora_model, prompt, device, max_new_tokens=args.max_new_tokens)
    elif args.mode == "kvcache":
        run_kvcache(tokenizer, lora_model, prompt, device, max_new_tokens=128)


if __name__ == "__main__":
    main()
