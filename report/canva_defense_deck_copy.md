# Canva Oral Defense Deck Blueprint & Speaker Notes (Steps 0–2)

**Course:** Natural Language Processing (NLP) — Midterm Oral Defense  
**Group 5:** Lej (`@lejxz`), Nico (`@Pycnosis`), Joshua (`@JoshyEyeBa11`)  
**Defense Slot:** Tomorrow, **Dec 7 at 12:00 nn** (Microsoft Teams; join at **11:50 am**)  
**Repository:** [https://github.com/Pycnosis/cebuano-distilgpt2](https://github.com/Pycnosis/cebuano-distilgpt2)

---

## Canva Design Rules (From `DEFENSE.html`)

1. **Strict 4-Color System (Use Identically on Every Slide):**
   - **Input** = Purple (`#6B46C1`)
   - **Process** = Teal (`#0D9488`)
   - **Output** = Coral (`#E05A47`)
   - **Objectives** = Gray (`#4A5568`)
2. **Slide Hygiene:** One idea per slide. Diagram first, words second. Keep text inside diagrams **24 pt or larger**. Never paste paragraphs or raw Markdown tables onto slides.
3. **Click-by-Click Animation:** Build diagrams left-to-right on click (e.g., Input → Process → Output → Feedback; Traceability Map one row per click).
4. **20-Minute Walkthrough Pacing:**
   - **0:00 – 4:30:** Live Demo (Screen-share `notebooks/defense_live_demo.ipynb` or `scripts/live_demo.py`) — **Joshua** drives, **Lej** gives Cebuano QA, **Nico** narrates LoRA/KV-cache.
   - **4:30 – 9:30:** **Slides 1–4 + Slide 8** (Framework, Justification, Objectives, Step 0 Baseline) — **Lej**
   - **9:30 – 14:30:** **Slides 5–6 + Slide 9** (Methodology, Traceability Map, Step 1 LoRA & Scaling Laws) — **Nico**
   - **14:30 – 19:30:** **Slide 7 + Slide 10** (Methodology Details & Eval, Step 2 Decoding, KV-Cache & MoE) — **Joshua**
   - **Slide 11 (Hidden Backup):** Kept at the end for Q&A.

---

## Live Demo Opener (4–5 Minutes — Before Slides)

> **Setup (11:50 am):** Pre-run Cells 1 & 2 of `notebooks/defense_live_demo.ipynb` (locally or in Colab) so `distilgpt2` and `checkpoints/distilgpt2-cebuano-lora` are already loaded in memory.
>
> **Joshua (Screen-Share Driver):** *"Good afternoon, panel! Before walking through our framework and methodology slides, we'll start with a live demonstration of our finished proof-of-concept: `distilgpt2` adapted to Cebuano via LoRA, tested across decoding strategies and KV-caching."*
> - Run **Cell 3 (`P4_literary`)**: Show `kagamhanan` splitting into 5 tokens (`k | ag | am | han | an`), untouched `distilgpt2` drifting into English, and our Step 1 LoRA model continuing in Cebuano.
> - **Lej (Native Cebuano Commentary):** *"As a native Cebuano speaker, you can see the untouched model immediately abandons Cebuano and switches to English. After LoRA, it preserves coastal Cebuano vocabulary (`gamay nga sakyanan`, `sa dagat`) and valid grammatical markers."*
> - Run **Cell 4 (`P2_news_gov` Decoding)** & **Cell 5 (KV-Cache Speedometer)**:
> - **Nico (Systems Commentary):** *"Notice how greedy decoding traps in `sa kapulisan sa kapulisan...`, whereas Top-p and Beam Search with `no_repeat_ngram_size=2` break the loop. And with `use_cache=True`, we get bit-exact identical output (`outputs_identical=True`) with a multi-fold latency drop."*
> - **Handoff to Lej:** *"Now I'll hand it over to Lej to walk through our conceptual framework and Step 0 baseline."*

---

## Slide 1 — The Big Picture: What vs. How (`Lej`)

- **Layout:** Clean two-column comparison with two large icons (left: blueprint/blocks icon; right: gear/flowchart icon).
- **On Slide:**
  - **Left Column:** `Conceptual Framework = WHAT we build and why`
  - **Right Column:** `Methodology = HOW we build and test it`
  - **Bottom Banner:** *"Every WHAT has a HOW."*
- **Speaker Notes (Lej, ~30s):**
  > *"Thank you, Joshua. Good afternoon, panel. Our study is organized into two connected halves. Our Conceptual Framework defines **what** our system is made of and **why** each piece exists—taking an English model and Cebuano text to produce an adapted generator. Our Methodology defines **how** we built, measured, and optimized it across Steps 0 through 2. Every WHAT has a HOW."*

---

## Slide 2 — Conceptual Framework: IPO Diagram (`Lej`)

- **Layout:** Three vertical columns (**Purple** Input → **Teal** Process → **Coral** Output) + curved **Feedback** arrow underneath returning from Output to Input.
- **Click Animation:** Click 1: Input → Click 2: Process → Click 3: Output → Click 4: Feedback arrow.
- **On Slide (≥24 pt inside boxes):**
  - **INPUT (Purple):**
    - Pretrained `distilgpt2` (82M)
    - `CebuaNER` + `cebuano-readability` (535k BPE tokens)
    - PyTorch, `peft` (LoRA), Laptop CPU/GPU
  - **PROCESS (Teal):**
    - Step 0: Baseline Diagnostic
    - Step 1: Corpus Prep & LoRA Fine-Tuning (`r=32`)
    - Step 2: Decoding Strategies & KV-Cache Benchmark
  - **OUTPUT (Coral):**
    - Cebuano LoRA `distilgpt2`
    - PPL `211.56 → 34.88` (`-83.5%`)
    - Decoding & `2.85×` KV-Cache Findings
  - **FEEDBACK ARROW:** *"Refine corpus balance, decoding parameters & future alignment"*
- **Speaker Notes (Lej, ~45s):**
  > *"Here is our Input–Process–Output framework. Our **Inputs** (in purple) are pretrained `distilgpt2`, our 535,319-token Cebuano corpus, and consumer hardware tools. Our **Process** (in teal) diagnoses the baseline in Step 0, reconstructs the corpus and applies LoRA in Step 1, and benchmarks decoding and KV-caching in Step 2. Our **Outputs** (in coral) are the adapted Cebuano model, an 83.5% perplexity drop, and our inference findings—feeding back into future data and decoding refinements."*

---

## Slide 3 — Why This Framework: Literature Justification (`Lej`)

- **Layout:** 3 concise bullet cards with citations in smaller footer text.
- **On Slide:**
  - **IPO System Modeling:** Standard input–process–output structure ties data, training, and evaluation to measurable evidence.
  - **Why LoRA Over Pretraining:** Chinchilla scaling laws ($D \approx 20N$) require `1.64B` tokens for 82M params; LoRA exploits low intrinsic rank using `1.94%` trainable weights *(Hoffmann et al., 2022; Hu et al., 2022)*.
  - **Why Decoding & KV-Cache:** Probability maximization causes degeneration loops; KV-caching cuts autoregressive projection work from $O(T^2)$ to $O(T)$ *(Holtzman et al., 2020; Pope et al., 2023)*.
- **Speaker Notes (Lej, ~35s):**
  > *"Every stage of our framework is grounded in prior work, not guesswork. Chinchilla scaling laws show why we cannot pretrain 82M parameters from scratch on 480k tokens, motivating LoRA. Likewise, Holtzman et al. explain why greedy decoding loops, motivating our Step 2 decoding and KV-cache benchmarks."*

---

## Slide 4 — Objectives: Bridge Slide (`Lej`)

- **Layout:** 3 **Gray** objective cards (`#4A5568`), each with a small color-coded stage badge (**Purple**, **Teal**, **Coral**).
- **On Slide:**
  1. **Objective 1 [Purple — Input]:** Reconstruct a multi-register Cebuano corpus & quantify `distilgpt2`'s baseline failure (**Step 0**).
  2. **Objective 2 [Teal — Process]:** Adapt `distilgpt2` to Cebuano via parameter-efficient LoRA fine-tuning (**Step 1 / Lesson 4**).
  3. **Objective 3 [Coral — Output]:** Evaluate four decoding strategies, KV-cache speedup & MoE trade-offs (**Step 2 / Lesson 3**).
- **Speaker Notes (Lej, ~30s):**
  > *"These three objectives bridge our framework to our experiments. Objective 1 covers Input and Step 0; Objective 2 covers Process and Step 1 LoRA; Objective 3 covers Output and Step 2 inference."*

---

## Slide 8 — Step 0 Evidence: Baseline Diagnostic (`Lej`)

- **Layout:** Left: `results/step0_fragmentation_chart.png`. Right: 2 compact callout cards (`kagamhanan` split + `P4` English drift).
- **On Slide:**
  - **Corpus Built:** `4,608` docs (`4,258` CebuaNER news + `350` readability prose) = `535,319` BPE tokens (`90/10` split).
  - **BPE Fertility Penalty:** Cebuano **`4.250` tok/word** vs. English **`2.083` tok/word** (`2.04×` worse). Example: `kagamhanan` $\to$ `k|ag|am|han|an` (5 tokens).
  - **Baseline Failure:** Val Perplexity **`211.56`** (Loss `5.3545`); Greedy collapses into `nga nga nga...` and `P4` drifts into English (`"I am going to be writing about the issue..."`).
- **Speaker Notes + Handoff (Lej, ~45s):**
  > *"In Step 0, we proved untouched `distilgpt2` does not know Cebuano. Because GPT-2's BPE merges come from English web text, Cebuano words average 4.25 tokens per word—more than double English. On our held-out validation split, perplexity is 211.56, and generations collapse into loops or English drift. Now **Nico** will walk through our methodology and Step 1 LoRA adaptation."*

---

## Slide 5 — Methodology: Development Model (`Nico`)

- **Layout:** Horizontal 4-chevron pipeline colored by IPO stage (**Purple** → **Teal** → **Coral**).
- **On Slide:**
  - **Step 0 [Purple]:** Baseline Diagnostic (BPE Fertility, Val PPL, Sample Failures)
  - **Step 1A [Purple/Teal]:** Corpus Prep (Detokenize `CebuaNER` + Merge `cebuano-readability`)
  - **Step 1B [Teal]:** LoRA Fine-Tuning (`r=32, α=64`, 6 Epochs) + Scaling Laws
  - **Step 2A & 2B [Coral]:** 4 Decoding Strategies + KV-Cache Sweep & MoE Analysis
- **Speaker Notes (Nico, ~35s):**
  > *"Thank you, Lej. Moving to HOW we built it, our methodology follows the Steps 0 through 2 pipeline. Notice the colors match our IPO framework: Step 0 and corpus prep establish our purple inputs, Step 1B LoRA executes the teal adaptation process, and Steps 2A and 2B deliver our coral evaluation outputs."*

---

## Slide 6 — Traceability Map *(The Key Slide)* (`Nico`)

- **Layout:** **DO NOT paste a table.** Build 3 horizontal rows of **4 rounded colored chips** (`Stage` → `Objective` → `Method` → `Evidence`). Reveal **one row per click**.
- **Row 1 (Click 1):**
  - `[Purple] Input: distilgpt2 & Corpus` → `[Gray] Obj 1: Diagnose Baseline` → `[Teal] Detokenize CebuaNER, BPE & PPL Eval` → `[Coral] 535k Corpus, 4.25 tok/wd, PPL 211.56`
- **Row 2 (Click 2):**
  - `[Teal] Process: LoRA Adaptation` → `[Gray] Obj 2: Adapt to Cebuano` → `[Teal] LoRA r=32 (1.94% params, 6 ep)` → `[Coral] Loss Curve, PPL 34.88 (-83.5%), Native QA`
- **Row 3 (Click 3):**
  - `[Coral] Output: Inference & Speed` → `[Gray] Obj 3: Optimize Generation` → `[Teal] 4 Decoders + use_cache Sweep + MoE` → `[Coral] Decoding Metrics, 2.85× CPU Speedup`
- **Speaker Notes (Nico, ~45s):**
  > *"This Traceability Map is the backbone of our defense—every objective traces directly to a method and concrete evidence. Row 1 traces Input and Step 0 to our 535k-token corpus and 211.56 baseline perplexity. Row 2 traces LoRA adaptation to our loss curve and 34.88 perplexity. Row 3 traces decoding and KV-cache benchmarking to our diversity metrics and 2.85× CPU speedup."*

---

## Slide 9 — Step 1 Evidence: LoRA & Scaling Laws (`Nico`)

- **Layout:** Left: `results/step1_loss_curve.png`. Right: 3 KPI badges + Chinchilla vs. LoRA callout + `P5` before/after snippet.
- **On Slide:**
  - **KPI Strip:** `PPL: 211.56 → 34.88 (-83.5%)` | `Trainable: 1.94% (1.62M / 83.53M)` | `Runtime: 253.4s`
  - **Chinchilla Scaling Gap:** $D \approx 20N \implies 1.64\text{B}$ tokens needed from scratch vs. **`480,130`** train tokens (`>3,000×` smaller).
  - **LoRA ($h = W_0 x + \frac{\alpha}{r} B A x$):** Freezes all `81.9M` base weights; updates `c_attn` & `c_proj` (`r=32, α=64`).
  - **Frozen Tokenizer Proof:** `kagamhanan` stays `5 → 5` tokens, proving attention heads learned to *compose* fragmented pieces (`Matod ni Enero, nahimutang ang mga buhatan sa eskwelahan alang sa lugar`).
- **Speaker Notes + Handoff (Nico, ~50s):**
  > *"In Step 1, Chinchilla scaling laws tell us pretraining 82M parameters from scratch needs ~1.64 billion tokens—over 3,000 times more than our 480k training split. LoRA solves this by freezing all 81.9M base weights and training rank-32 matrices on `c_attn` and `c_proj`—just 1.94% of parameters, cutting optimizer memory by ~98% and finishing in 253 seconds. Validation perplexity drops 83.5% from 211.56 to 34.88. Crucially, `kagamhanan` still splits into 5 tokens, proving the attention layers learned to compose existing subwords into real Cebuano grammar. Now **Joshua** will cover our evaluation details and Step 2 inference results."*

---

## Slide 7 — Methodology Details & Evaluation (`Joshua`)

- **Layout:** 3 clean vertical icon panels (**Database** Data, **Gear** Model, **Checkmark** Evaluation) with large bold numbers.
- **On Slide:**
  - **Data (Purple):** `4,608` docs (`4,258` news + `350` prose) · `90/10` stratified split (`seed=42`) · `480,130` train / `55,189` val BPE tokens.
  - **Model (Teal):** `distilgpt2` (6 layers, 768 dim) · LoRA `r=32, α=64, dropout=0.05` · `1,622,016` trainable params (`1.94%`), `256`-token blocks, 6 epochs.
  - **Evaluation (Coral):** Held-out Val Perplexity (`211.56 → 34.88`), Native-Speaker QA (Lej), 4 Decoding Regimes (`distinct-2`, `rep-3`), KV-Cache Sweep (`32–256` tok).
- **Speaker Notes (Joshua, ~35s):**
  > *"Thank you, Nico. Summarizing our experimental setup: we trained on a 90/10 stratified split of 4,608 documents in 256-token blocks, adapting 1.94% of parameters with LoRA, and evaluated across perplexity, native-speaker review, four decoding regimes, and a multi-length KV-cache sweep."*

---

## Slide 10 — Step 2 Evidence: Decoding, KV-Cache & MoE (`Joshua`)

- **Layout:** Left: `results/step2_decoding_chart.png` *(or 4-strategy summary card if running in Colab)*. Middle: `results/step2_kvcache_chart.png`. Right: MoE Systems Card.
- **On Slide:**
  - **Step 2A Decoding (`P1`–`P5`):**
    - *Greedy:* Deterministic, hits `sa kapulisan...` loops.
    - *Top-$k$ (`k=50`) & Nucleus Top-$p$ (`p=0.9`):* Break loops; Top-$p$ dynamically adjusts pool size around Cebuano markers.
    - *Beam (`b=4`, `no_repeat_ngram_size=2`):* Structurally bans 2-gram loops at higher latency.
  - **Step 2B KV-Cache (`outputs_identical=True`):**
    - **CPU (`Ryzen 7 7735HS`):** **`1.64× → 2.85×`** speedup (`34 ms/tok` flat vs. `97.58 ms/tok` uncached; `64.9%` faster).
    - **GPU (`RTX 4050`):** Launch-bound at `32–64` tok (`0.93×`), crosses over at **`128–256` tok (`1.08× → 1.12×`)**.
  - **MoE Trade-Off Note:** Sparse MoE cuts per-token FLOPs ($N_{\text{active}}$), but **all $E$ experts** must stay in VRAM—PCIe offloading destroys throughput on consumer laptops.
- **Speaker Notes (Joshua, ~50s):**
  > *"In Step 2, we tackled generation quality and inference speed. First, greedy decoding gets trapped in high-probability loops like `sa kapulisan`, whereas Top-k, Nucleus Top-p, and Beam Search with 2-gram blocking break those loops. Second, our KV-cache benchmark confirms $O(T)$ vs. $O(T^2)$ scaling: on CPU, per-token time stays flat at ~34 ms/token, reaching a 2.85× speedup at 256 tokens with bit-identical outputs; on our RTX 4050 GPU, kernel-launch overhead dominates at 32–64 tokens before crossing over to 1.12× at 256 tokens. Finally, unlike sparse MoE models that still require all expert weights in VRAM, our compact LoRA-adapted dense model fits comfortably on consumer hardware. Thank you—we are ready for your questions!"*

---

## Slide 11 — *(Hidden Backup Slide for Q&A)*

- **Scope Rationale:** Focused deeply on Steps 0–2 per professor's Week 2 feedback; earlier exploratory Step 3/4 drafts are preserved on git branch `archive/step3-dpo-and-step4-architecture`.
- **Exact Hyperparameters:** `lr=1e-3`, cosine schedule, `warmup_ratio=0.05`, `weight_decay=0.01`, `batch_size=16`, `epochs=6` (`714` steps), `block_size=256`, `seed=42`.
- **KV-Cache Memory Formula:** $M_{\text{KV}}(S) = 2 \cdot L \cdot S \cdot d_{\text{model}} \cdot b = 36\text{ KB/tok}$ (`fp32`) $\implies$ `9.74 MB` at `S=277` (`max_new=256`), `36.0 MB` at `S=1024`.
- **Known Limitations:** Continuation engine (not instruction-tuned Q&A), `4,258` news vs. `350` readability skew, frozen `4.25` tok/word BPE fertility.
