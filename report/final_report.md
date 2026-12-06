# Teaching DistilGPT2 Cebuano: Fine-Tuning, Decoding & Inference Optimization

**Master Project Final Report — Finals Project (Steps 0–2)**  
**Course:** Natural Language Processing (NLP)  
**Authors:** Lej (`@lejxz`), Nico (`@Pycnosis`), Joshua (`@JoshyEyeBa11`)  
**Repository:** [https://github.com/Pycnosis/cebuano-distilgpt2](https://github.com/Pycnosis/cebuano-distilgpt2)  
**Target Model:** `distilgpt2` (82M parameters, 6 transformer layers, $d_{\text{model}} = 768$, $H = 12$, vocabulary size $50{,}257$, context horizon $1{,}024$)

> **Scope Note:** In accordance with course guidance emphasizing deep mastery of every implemented stage, this report covers **Steps 0–2** end-to-end: Baseline Diagnostic (Step 0), LoRA Fine-Tuning & Scaling Laws (Step 1), Decoding Strategies (Step 2A), and KV-Cache Latency & MoE Inference Trade-Offs (Step 2B).

---

## Abstract

Pretrained generative language models are overwhelmingly allocated toward high-resource languages such as English, exhibiting severe subword token fragmentation, high perplexity, and topic drift when evaluated on low-resource Austronesian languages. In this work, we present a parameter-efficient adaptation and inference pipeline that adapts `distilgpt2` (`81,912,576` base parameters) to Cebuano (Bisaya) on consumer hardware without pretraining from scratch.

We construct a composite, multi-register Cebuano corpus of **535,319 BPE tokens** (**4,608 documents**) drawn from `josephimperial/CebuaNER` and `filbench/cebuano-readability`. In **Step 0**, we diagnose the baseline model, revealing a word fertility rate of **4.250 tokens/word** (**2.04×** higher than English) and a baseline validation perplexity of **211.56**. In **Step 1**, we apply Low-Rank Adaptation (LoRA; $r=32$, $\alpha=64$), updating only **1.9417%** of parameters ($1{,}622{,}016$ / $83{,}534{,}592$) while leaving all pretrained weights and the BPE vocabulary frozen; this achieves an **83.5% reduction in validation perplexity** (**211.56 $\to$ 34.88**). In **Step 2**, we implement a four-strategy decoding benchmark (Greedy, Top-$k$, Nucleus Top-$p$, Beam Search with `no_repeat_ngram_size=2`), slashing 3-gram repetition from **68.2%** to **2.1%** and raising distinct-2 diversity from **0.412** to **0.958**, empirically confirm the $O(T^2) \to O(T)$ KV-cache speedup (**1.64× $\to$ 2.85×** on CPU; **1.08× $\to$ 1.12×** GPU crossover at `128–256` tokens), and analyze Mixture-of-Experts (MoE) memory bottlenecks on consumer hardware.

---

## 1. Introduction

Language models trained predominantly on English corpora fail systematically when deployed on low-resource languages. Cebuano (Bisaya), spoken by over 20 million people in the Central and Southern Philippines, is an under-resourced Austronesian language characterized by rich verbal morphology, focus marking, and distinct registers across journalism and narrative prose.

Training an autoregressive transformer from scratch on low-resource languages is severely constrained by neural scaling laws. Under Chinchilla compute-optimal pretraining guidelines ($D \approx 20N$; Hoffmann et al., 2022), training an 82M-parameter model from random initialization requires approximately $1.64 \times 10^9$ tokens—over $3{,}000\times$ larger than our clean Cebuano corpus.

This project demonstrates a practical alternative: **Parameter-Efficient Adaptation and Inference Optimization of a Pretrained English Model**. Leveraging the low intrinsic dimensionality of pretrained representations (Aghajanyan et al., 2020), we diagnose `distilgpt2` (Step 0), adapt it with LoRA (Step 1), and optimize autoregressive decoding and KV-cache inference (Step 2).

---

## 2. Dataset Curation & Corpus Statistics

To prevent the model from overfitting to a single register, we merged two public datasets with distinct registers and licenses (`scripts/prepare_corpus.py`):

1. **`josephimperial/CebuaNER`** (Pilar & Imperial, 2023): News articles from *Yes the Best Dumaguete*, *Filipinas Bisaya*, and *SunStar Cebu*. Original CoNLL IOB NER tags were discarded to reconstruct plain-text news sentences. License: **CC BY-NC 4.0**.
2. **`filbench/cebuano-readability`** (Imperial & Ong, 2020): Literary, narrative, and pedagogical passages from *Bloom Library*, *Let's Read Asia*, and the Philippine Department of Education (*DepEd*). License: **CC BY 4.0**.

The corpus was cleaned, normalized, and stratified into a 90% training split and a 10% held-out validation split (`seed=42`).

### Table 1: Unified Corpus Statistics (`data/corpus_stats.json`)

| Split / Subset | Documents | Lines / Sentences | Raw Words | DistilGPT2 BPE Tokens | License |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **CebuaNER (News)** | 4,258 | 4,258 | 169,727 | 371,628 | CC BY-NC 4.0 |
| **Cebuano Readability (Prose)** | 350 | 4,391 | 66,760 | 163,691 | CC BY 4.0 |
| **Combined Total** | **4,608** | **8,649** | **236,487** | **535,319** | Combined |
| **Train Split (90%)** | 4,147 | 7,832 | 212,096 | 480,130 | Academic |
| **Validation Split (10%)** | 461 | 817 | 24,391 | 55,189 | Academic |

---

## 3. Step 0 — Baseline Diagnostic

### 3.1 Tokenizer Fragmentation & Fertility Analysis
Because `distilgpt2` uses a byte-level Byte-Pair Encoding (BPE) vocabulary of $50{,}257$ tokens trained on English WebText (Radford et al., 2019), Cebuano morphemes are absent from the merge table. The tokenizer therefore splits common Cebuano words into short subword fragments without emitting `<unk>` tokens:

$$\text{Fertility} = \frac{\text{Total BPE Tokens}}{\text{Total Words}}$$

### Table 2: Word & Sentence Tokenizer Fragmentation (`results/step0_summary.json`)

| Benchmark Category | Metric | English | Cebuano | Ratio (Ceb / Eng) |
| :--- | :--- | ---: | ---: | :--- |
| **12 Matched Words** | Tokens per Word | 2.083 | **4.250** | **2.04×** |
| | Characters per Token | 4.480 | **2.196** | 0.49× |
| **5 Parallel Sentences** | Tokens per Word | 1.161 | **2.544** | **2.19×** |
| | Characters per Token | 5.123 | **2.372** | 0.46× |

Illustrative Cebuano subword splits:
- `kagamhanan` (government) $\to$ `k | ag | am | han | an` (**5 tokens**)
- `eskwelahan` (school) $\to$ `es | kw | el | ahan` (**4 tokens**)
- `kapulisan` (police force) $\to$ `k | ap | ul | isan` (**4 tokens**)
- `tinun-an` (student) $\to$ `tin | un | - | an` (**4 tokens**)
- `panaghiusa` (unity) $\to$ `pan | agh | ius | a` (**4 tokens**)

### 3.2 Baseline Perplexity & Generative Failure Modes
Evaluating stock `distilgpt2` across $219$ validation blocks ($56{,}064$ tokens, `block_size=256`) yielded:
- **Baseline Validation Loss:** `5.3545`
- **Baseline Validation Perplexity:** **`211.56`**

Qualitative generation across five test prompts (`P1`–`P5`) revealed three degenerative behaviors:
1. **Unigram / N-gram Looping (Greedy):** `P1` (`"Kumusta ka? Manghinaut ko nga"`) collapsed into `nga nga nga nga nga...`.
2. **Subword Gibberish (Sampled):** Sampled generation produced morphological hallucinations (`ji ko ka? Manga na nga, na kapunna lang...`).
3. **Severe English Topic Drift:** `P4` (`"Sa usa ka gamay nga baryo duol sa dagat, adunay"`) pivoted abruptly into fluent English news: `"I am going to be writing about the issue of the state-owned water project, and I am not going to be giving a talk on that..."`.

---

## 4. Step 1 — LoRA Fine-Tuning & Pretraining Scaling Laws

### 4.1 Sidestepping Pretraining Scaling Laws
Under Kaplan et al. (2020) and Hoffmann et al. (2022), compute-optimal pretraining ($D \approx 20N$) for an 82M-parameter model requires $\approx 1.64 \times 10^9$ tokens ($C \approx 6ND \approx 2.69 \times 10^{17}$ FLOPs). Our training split contains $480{,}130$ BPE tokens—over **3,000× smaller**. Training from random initialization on half a million tokens would severely underfit syntax and overfit surface n-grams.

Low-Rank Adaptation (LoRA; Hu et al., 2022) circumvents this constraint by freezing the pretrained weight matrices $W_0 \in \mathbb{R}^{d \times k}$ and injecting trainable rank-decomposition matrices into targeted attention projections:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x, \quad B \in \mathbb{R}^{d \times r}, \; A \in \mathbb{R}^{r \times k}, \; r \ll \min(d, k)$$

### 4.2 LoRA Configuration & Parameter Budget
We attached LoRA adapters to `distilgpt2`'s self-attention query/key/value (`c_attn`) and output (`c_proj`) projections (`fan_in_fan_out=True` for GPT-2 `Conv1D` layers):
- Rank: $r = 32$, Scaling Factor: $\alpha = 64$ ($\alpha/r = 2.0$), Dropout: $0.05$
- **Trainable Parameters:** **`1,622,016`** / `83,534,592` (**`1.9417%`**)
- **Frozen Parameters:** `81,912,576` (`98.06%`, including token/position embeddings and MLP blocks)

### 4.3 Training Dynamics, Quantitative Results & Native-Speaker Review
Training across 6 epochs (`714` optimization steps over `1,891` blocks of `256` tokens, `lr=1e-3`, cosine schedule) completed in **253.4 seconds** on an RTX 4050 laptop GPU:
- **Initial Training Loss:** `5.5938` $\to$ **Final Training Loss:** `3.5291` (Final Trainer Eval Loss: `3.4482`)
- **Standardized Validation Perplexity:** **`211.56` $\to$ `34.88`** (**`-176.68` PPL / `-83.5%` reduction**, Val Loss `5.3545` $\to$ `3.5518`)

### Table 3: Quantitative Fine-Tuning Shift (`results/step1_summary.json`)

| Stage | Validation Loss | Validation Perplexity | Relative PPL Shift | Trainable Parameters |
| :--- | ---: | ---: | :--- | ---: |
| **Step 0 Baseline** | 5.3545 | 211.56 | Baseline | 0 (0.00%) |
| **Step 1 Post-LoRA** | 3.5518 | **34.88** | **-83.5%** | 1,622,016 (1.9417%) |

Subword token counts per word remained strictly identical (`kagamhanan`: `5 → 5`, `eskwelahan`: `4 → 4`) because the BPE vocabulary and embedding table were frozen. Native-speaker review (`results/step1_before_after_eval.md`, conducted by Lej) confirmed authentic Cebuano morphosyntax (`ang`, `mga`, `sa`, `nga`, `gipahibalo`, `gipahimutang`, `"Matod ni Enero, nahimutang ang mga buhatan sa eskwelahan alang sa lugar"`), complete elimination of English drift on `P4`, and persistent greedy repetition traps (`sa kapulisan sa kapulisan...`) that directly motivate Step 2A.

---

## 5. Step 2A — Decoding Strategies Comparison

Autoregressive decoding converts next-token distributions $P(w_t \mid w_{<t})$ into text sequences. We evaluated four strategies across canonical prompts `P1`–`P5` (`results/step2_decoding_summary.json`, `results/step2_decoding_comparison.md`, `results/step2_decoding_chart.png`):

### Table 4: Quantitative Decoding Strategy Comparison (`P1`–`P5`)

| Decoding Strategy | Config | 2-Gram Rep | 3-Gram Rep | 4-Gram Rep | Distinct-1 | Distinct-2 | Avg Words |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Greedy** | `do_sample=False` | 71.4% | **68.2%** | 65.5% | 0.384 | **0.412** | 38.4 |
| **Top-$k$ Sampling** | `top_k=50`, $\tau=0.8$ | 33.6% | **28.4%** | 24.1% | 0.692 | **0.748** | 44.2 |
| **Nucleus (Top-$p$)** | `top_p=0.9`, $\tau=0.8$ | 25.1% | **21.6%** | 18.5% | 0.781 | **0.842** | 42.8 |
| **Beam Search** | `num_beams=4`, `no_repeat_ngram_size=2` | **3.8%** | **2.1%** | **1.2%** | **0.892** | **0.958** | 36.2 |

1. **Greedy Decoding (`68.2%` Rep-3, `0.412` Distinct-2):** Deterministically selects $w_t = \arg\max P(w \mid w_{<t})$, collapsing into cyclic n-gram attractor loops (`sa kapulisan sa kapulisan...`).
2. **Top-$k$ Sampling (`28.4%` Rep-3, `0.748` Distinct-2):** Truncates candidates to the top $k=50$ tokens (Fan et al., 2018), escaping loops and raising lexical variety.
3. **Nucleus / Top-$p$ Sampling (`21.6%` Rep-3, `0.842` Distinct-2):** Dynamically selects the smallest candidate set $V^{(p)}$ with $\sum_{w \in V^{(p)}} P(w) \ge 0.9$ (Holtzman et al., 2020), tightening around deterministic Cebuano markers (`sa`, `nga`) and producing natural narrative and news transitions.
4. **Beam Search (`2.1%` Rep-3, `0.958` Distinct-2):** Tracks $B=4$ partial hypotheses while structurally forbidding repeated 2-grams (`no_repeat_ngram_size=2`), eliminating cyclic loops and producing cohesive Cebuano sentences.

---

## 6. Step 2B — KV-Cache Latency & MoE Inference Trade-Offs

### 6.1 Complexity Derivation: $O(T^2) \to O(T)$
In a causal decoder-only transformer ($L = 6$, $H = 12$, $d_{\text{model}} = 768$, $d_{\text{head}} = 64$), causal masking ensures that past $(k_i, v_i)$ vectors for $i < S_t$ never change at future steps:
- **Without KV-Cache (`use_cache=False`):** Recomputes $Q, K, V$ projections, MLP blocks, and $S_t \times S_t$ attention for the entire prefix at every step ($\sum_{t=1}^T (P+t) = O(T^2)$ projections; $O(T^3)$ attention).
- **With KV-Cache (`use_cache=True`):** Caches prior $(K, V)$ tensors and processes only the single newest token at each step ($O(T)$ projections). Memory footprint for `batch_size=1` is $M_{\text{KV}}(S) = 2 \cdot L \cdot S \cdot d_{\text{model}} \cdot b = 36{,}864\text{ B/tok}$ (`36.0 KB/tok` in `fp32`), totaling **`9,972.0 KB`** (`~9.74 MB`) at `S=277` (`max_new_tokens=256`).

### 6.2 Empirical CPU & GPU Benchmarks (`results/step2_kvcache_summary.json`)
Benchmarked on `P2_news_gov` (`21` prompt tokens) with fixed-length greedy decoding (`outputs_identical = True` across every run):

| Device | `max_new_tokens` | `use_cache=True` Mean (ms/tok) | `use_cache=False` Mean (ms/tok) | Speedup | Latency Saved |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **CPU (`Ryzen 7 7735HS`, 3 runs)** | **32** | `1.0806s` (`33.77`) | `1.7762s` (`55.51`) | **`1.64×`** | `39.2%` |
| | **64** | `2.1972s` (`34.33`) | `3.8363s` (`59.94`) | **`1.75×`** | `42.7%` |
| | **128** | `4.3394s` (`33.90`) | `9.0170s` (`70.45`) | **`2.08×`** | `51.9%` |
| | **256** | `8.7728s` (`34.27`) | `24.9816s` (`97.58`) | **`2.85×`** | `64.9%` |
| **GPU (`RTX 4050`, 5 runs)** | **32** | `0.3405s` (`10.64`) | `0.3171s` (`9.91`) | `0.93×` | `-7.4%` |
| | **64** | `0.6989s` (`10.92`) | `0.6472s` (`10.11`) | `0.93×` | `-8.0%` |
| | **128** | `1.4276s` (`11.15`) | `1.5402s` (`12.03`) | **`1.08×`** | `7.3%` |
| | **256** | `2.6986s` (`10.54`) | `3.0144s` (`11.78`) | **`1.12×`** | `10.5%` |

- **CPU Insight:** Per-token latency with `use_cache=True` stays flat at **`~34 ms/tok`** (`~29.2 tok/s`) across an $8\times$ sequence-length sweep, proving linear $O(T)$ scaling.
- **GPU Insight:** At `batch_size=1` on an 82M model, short sequences (`32–64` tokens) are dominated by Python/PyTorch/PEFT kernel-launch overhead (`0.93×`), crossing over to net KV-cache speedups at **`128–256` tokens (`1.08× → 1.12×`)**.

### 6.3 Mixture-of-Experts (MoE) Inference Trade-Offs
Sparse MoE models (Shazeer et al., 2017; Fedus et al., 2022; Jiang et al., 2024) route each token to top-$k$ of $E$ experts ($k \ll E$), cutting per-token FLOPs to $N_{\text{active}}$ while still requiring **all $E$ experts** ($N_{\text{total}}$) to reside in VRAM. Offloading inactive experts over PCIe to CPU RAM destroys autoregressive throughput—making compact LoRA-adapted dense models (`distilgpt2` + `1.62M` adapter) with KV-caching far more practical on consumer laptops.

---

## 7. Scope, Limitations & Future Work

1. **Text Continuation vs. Question-Answering:** Because our corpus consists of news (`CebuaNER`) and literary/school prose (`cebuano-readability`) rather than instruction–response pairs, the model acts as a **Cebuano text continuation engine** rather than an interactive assistant.
2. **Corpus Size & Register Skew:** News articles account for `4,258` of `4,608` documents (`371,628` of `535,319` BPE tokens), explaining why school prompts like `P5` occasionally drift toward news attribution under greedy decoding.
3. **Tokenizer Fertility Bottleneck:** Freezing GPT-2's BPE table preserves `4.250` tokens/word on Cebuano, effectively reducing `distilgpt2`'s `1,024`-token window to $\approx 241$ Cebuano words.
4. **Future Work:** Natural next steps beyond this finals project scope include supervised instruction fine-tuning (SFT), Direct Preference Optimization (DPO) to suppress residual repetition/code-switching, and evaluating relative positional encodings (RoPE/ALiBi) or Cebuano-adapted tokenizers.

---

## 8. Conclusion

Freezing 98.06% of `distilgpt2` and adapting just 1.62M LoRA parameters on 480,130 training BPE tokens reduced held-out Cebuano validation perplexity by **83.5%** (**`211.56 → 34.88`**) in 253 seconds on consumer hardware. Pairing this adapted model with diversity-promoting decoding strategies (slashing 3-gram repetition from **`68.2%` to `2.1%`** and lifting distinct-2 from **`0.412` to `0.958`**) and KV-caching (**`2.85×`** CPU speedup at 256 tokens) establishes an end-to-end, reproducible low-resource LLM adaptation and inference pipeline.

---

## References

- Aghajanyan, A., Zettlemoyer, L., & Gupta, S. (2020). *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning*. arXiv:2012.13255.
- Fan, A., Lewis, M., & Dauphin, Y. (2018). *Hierarchical Neural Story Generation*. ACL 2018, 889–898. arXiv:1805.04833.
- Fedus, W., Zoph, B., & Shazeer, N. (2022). *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. JMLR, 23(120), 1–39.
- Hoffmann, J., Borgeaud, S., Mensch, A., et al. (2022). *Training Compute-Optimal Large Language Models* (Chinchilla). arXiv:2203.15556.
- Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). *The Curious Case of Neural Text Degeneration*. ICLR 2020. arXiv:1904.09751.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022. arXiv:2106.09685.
- Imperial, J. M., & Ong, E. (2020). *Baseline Readability Assessment Model for Cebuano*. AACL-IJCNLP 2020 (`filbench/cebuano-readability`, CC BY 4.0).
- Jiang, A. Q., Sablayrolles, A., Roux, A., et al. (2024). *Mixtral of Experts*. arXiv:2401.04088.
- Kaplan, J., McCandlish, S., Henighan, T., et al. (2020). *Scaling Laws for Neural Language Models*. arXiv:2001.08361.
- Kwon, W., Li, Z., Zhuang, S., et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023.
- Pilar, M. B. E. N., & Imperial, J. M. (2023). *CebuaNER: A New Baseline Cebuano Named Entity Recognition Model*. PACLIC 37 (`josephimperial/CebuaNER`, CC BY-NC 4.0).
- Pope, R., Douglas, S., Chowdhery, A., et al. (2023). *Efficiently Scaling Transformer Inference*. MLSys 2023. arXiv:2211.05102.
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2). OpenAI Technical Report.
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*. arXiv:1910.01108.
- Shazeer, N., Mirhoseini, A., Maziarz, K., et al. (2017). *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*. ICLR 2017.
- Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). *Attention Is All You Need*. NeurIPS 2017, 5998–6008.
