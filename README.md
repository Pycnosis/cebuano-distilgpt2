# Teaching DistilGPT2 Cebuano: Fine-Tuning, Decoding & Inference Optimization

Midterm Project — Adapting pretrained `distilgpt2` (82M parameters) to Cebuano (Bisaya) using LoRA fine-tuning, decoding strategy benchmarking, and KV-cache / MoE inference optimization.

> **Defense Scope Note:** Following our professor's guidance to prioritize deep conceptual mastery of every stage over rushing all deliverables, this repository focuses cleanly on **Steps 0–2** (Baseline Diagnostic, LoRA Fine-Tuning & Scaling Laws, and Decoding Strategies / KV-Cache / MoE). Earlier exploratory Step 3 & Step 4 drafts are preserved on the archive branch `archive/step3-dpo-and-step4-architecture`.

## Team Members & Defense Roles

- **Lej** ([@lejxz](https://github.com/lejxz)) — Conceptual Framework (IPO) & Step 0 Baseline Diagnostic + Native-Speaker Cebuano Linguistic QA
- **Nico** ([@Pycnosis](https://github.com/Pycnosis)) — Corpus Pipeline, Methodology/Traceability, Step 1 LoRA Fine-Tuning & Scaling-Laws Analysis, Step 2B KV-Cache & MoE Analysis
- **Joshua** ([@JoshyEyeBa11](https://github.com/JoshyEyeBa11)) — Live Demo Lead, Step 2A Decoding Strategies Benchmark, Step 2 Inference Evaluation & Presentation Integration

## Project Deliverables & Links

- **Repository:** [https://github.com/Pycnosis/cebuano-distilgpt2](https://github.com/Pycnosis/cebuano-distilgpt2)
- **Canva Presentation Deck:** [Teaching DistilGPT2 Cebuano (Steps 0–2)](https://canva.link/aqte5uvuy8m2pqk) *(set Share → "Anyone with the link can view" before defense)*
- **Course Instructor Invitation:** `evm@usjr.edu.ph`

## Project Structure

```text
cebuano-distilgpt2/
├── data/
│   ├── cebuano_corpus.txt                   # Combined CebuaNER + cebuano-readability corpus
│   ├── cebuano_corpus_train.txt             # 90% stratified train split
│   ├── cebuano_corpus_val.txt               # 10% held-out validation split
│   └── corpus_stats.json                    # Dataset statistics & BPE token counts
├── scripts/
│   ├── prepare_corpus.py                    # Step 1A: Load HF datasets, detokenize & merge corpus
│   ├── step0_baseline.py                    # Step 0: Tokenizer fragmentation, generation & baseline PPL
│   ├── step1_train_lora.py                  # Step 1B: LoRA fine-tuning, loss curve & before/after eval
│   ├── step2a_decoding.py                   # Step 2A: Greedy, Top-k, Top-p & Beam Search benchmark
│   ├── step2b_kvcache.py                    # Step 2B: KV-cache latency benchmark (CPU & CUDA)
│   └── live_demo.py                         # Teams oral defense live demo CLI
├── notebooks/
│   ├── week1_step0_and_step1.ipynb          # Combined Week 1 interactive notebook (Steps 0–1)
│   ├── week2_step2.ipynb                    # Week 2 interactive notebook (Steps 2A–2B)
│   └── defense_live_demo.ipynb              # Teams screen-share Live Demo (with Colab fallback)
├── checkpoints/
│   └── distilgpt2-cebuano-lora/             # Saved PEFT LoRA adapter & tokenizer (Step 1)
├── results/
│   ├── step0_tokenizer_comparison.csv       # English vs. Cebuano BPE fertility table
│   ├── step0_fragmentation_chart.png        # Tokenizer fragmentation visual comparison
│   ├── step0_baseline_generations.md        # Untouched DistilGPT2 outputs
│   ├── step0_summary.json                   # Step 0 canonical metrics
│   ├── step1_loss_curve.png                 # Training & validation loss curve
│   ├── step1_training_history.json          # Step 1 trainer step logs
│   ├── step1_before_after_eval.md           # Before vs. after LoRA comparison + native-speaker review
│   ├── step1_summary.json                   # Step 1 canonical metrics
│   ├── step2_decoding_summary.json          # Step 2A quantitative decoding metrics (P1–P5)
│   ├── step2_decoding_comparison.md         # Step 2A per-prompt decoding comparison
│   ├── step2_decoding_chart.png             # Step 2A repetition vs. diversity chart
│   ├── step2_kvcache_benchmark.csv          # Step 2B KV-cache latency & speedup table (CPU & GPU)
│   ├── step2_kvcache_chart.png              # Step 2B latency curve & speedup chart
│   └── step2_kvcache_summary.json           # Step 2B canonical metrics & KV-cache memory stats
└── report/
    ├── step1_scaling_laws_writeup.md        # Step 1 scaling-laws & LoRA writeup
    ├── step2a_decoding_strategies_writeup.md# Step 2A decoding strategies analysis
    ├── step2b_kvcache_and_moe_writeup.md    # Step 2B KV-cache O(T^2) vs O(T) & MoE trade-off writeup
    ├── canva_defense_deck_copy.md           # Canva 7-slide IPO + evidence deck copy & speaker notes
    └── final_report.md                      # Master consolidated project report (Steps 0–2)
```

## Setup & Reproduction

```bash
pip install -r requirements.txt
```

### Week 1 Pipeline (Steps 0–1)
1. **Prepare Cebuano Corpus:**
   ```bash
   python scripts/prepare_corpus.py
   ```
2. **Run Step 0 Baseline Diagnostic:**
   ```bash
   python scripts/step0_baseline.py
   ```
3. **Run Step 1 LoRA Fine-Tuning & Evaluation:**
   ```bash
   python scripts/step1_train_lora.py
   ```

### Week 2 Pipeline (Step 2 & Live Demo)
1. **Run Step 2A Decoding Strategies Benchmark:**
   ```bash
   python scripts/step2a_decoding.py
   ```
2. **Run Step 2B KV-Cache Latency Benchmark:**
   ```bash
   python scripts/step2b_kvcache.py
   ```
3. **Run Oral Defense Live Demo:**
   ```bash
   python scripts/live_demo.py
   ```

## Results Summary (Steps 0–2)

| Metric / Dimension | Value | Notes |
| :--- | :--- | :--- |
| **Combined Corpus** | `4,608` docs / `236,487` words / `535,319` BPE tokens | `4,258` CebuaNER blocks + `350` readability passages |
| **Train / Val Split (90/10)** | `480,130` / `55,189` BPE tokens | Stratified across registers (`seed=42`) |
| **Word Fertility (12 Pairs)** | English `2.083` vs. Cebuano `4.250` tokens/word | Unchanged by LoRA (frozen BPE table) |
| **Sentence Fertility (5 Pairs)** | English `1.161` vs. Cebuano `2.544` tokens/word | `5.123` vs. `2.372` chars/token |
| **LoRA Trainable Budget** | `1,622,016 / 83,534,592` (`1.9417%`) | `r=32`, `alpha=64`, `c_attn` + `c_proj`, 6 epochs |
| **Step 0 Baseline Perplexity** | `211.56` (Val Loss `5.3545`) | Stock `distilgpt2` on `cebuano_corpus_val.txt` |
| **Step 1 Post-LoRA Perplexity** | **`34.88`** (Val Loss `3.5518`) | **-176.68 PPL (-83.5%)** |
| **Step 2A Decoding Strategies** | **Rep-3: `68.2%` → `2.1%`**; **Distinct-2: `0.412` → `0.958`** | Greedy (`68.2%` rep-3) vs. Top-$k$ (`28.4%`), Top-$p$ (`21.6%`), Beam (`2.1%`) across `P1`–`P5` |
| **Step 2B KV-Cache Speedup (CPU)** | **`1.64×` → `2.85×`** (`32` → `256` tokens; `64.9%` faster) | `AMD Ryzen 7 7735HS`; `use_cache=True` flat at `~34 ms/tok` vs. `97.58 ms/tok` uncached |
| **Step 2B KV-Cache Speedup (GPU)** | **`1.08×` → `1.12×`** (`128` → `256` tokens; `outputs_identical=True`) | `RTX 4050`; launch-bound at `32`–`64` tok (`0.93×`), crossover at `128+` tok |

## Corpus Sources & Licenses

- **CebuaNER** (`josephimperial/CebuaNER`): 4,258 Cebuano news articles (Yes the Best Dumaguete, Filipinas Bisaya, Sunstar Cebu) originally IOB-tagged for NER. Plain sentences reconstructed by discarding NER tags. License: **CC BY-NC 4.0** (academic/non-commercial use).
- **Cebuano Readability** (`filbench/cebuano-readability`): 350 literary and pedagogical passages from Bloom Library, Let's Read Asia, and DepEd materials. License: **CC BY 4.0**.
