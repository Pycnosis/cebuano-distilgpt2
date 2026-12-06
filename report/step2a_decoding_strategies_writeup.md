# Step 2A Written Analysis: Decoding Strategies on LoRA-Adapted DistilGPT2

## 1. Why Decoding Strategy Matters After LoRA Fine-Tuning

In Step 1, LoRA fine-tuning reduced held-out Cebuano perplexity from **`211.56` to `34.88`** (`-83.5%`), proving that the adapted model assigns much higher probability to valid Cebuano continuations. However, as our Step 1 native-speaker diagnostic (`results/step1_before_after_eval.md`) revealed, **greedy decoding** (`do_sample=False`) still collapsed into repetitive n-gram loops on all five prompts (`sa kapulisan sa kapulisan...`, `mga kalibutan sa mga kalibutan...`).

This occurs because **probability maximization $\neq$ human-like text quality** (Holtzman et al., 2020). At each autoregressive step $t$, decoding algorithms convert the model's next-token distribution $P(w_t \mid w_{<t})$ into discrete tokens. The choice of decoding rule directly governs the trade-off between **fluency**, **repetition**, **lexical diversity**, and **latency**.

---

## 2. The Four Decoding Strategies Evaluated

Using our Step 1 LoRA-adapted model (`distilgpt2` + `checkpoints/distilgpt2-cebuano-lora`) across canonical prompts `P1`–`P5`, we benchmarked four standard decoding regimes (`results/step2_decoding_summary.json`, `results/step2_decoding_comparison.md`, `results/step2_decoding_chart.png`):

| Decoding Strategy | Config | 2-Gram Rep | 3-Gram Rep | 4-Gram Rep | Distinct-1 | Distinct-2 | Avg Words |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Greedy** | `do_sample=False` | 71.4% | **68.2%** | 65.5% | 0.384 | **0.412** | 38.4 |
| **Top-$k$ Sampling** | `top_k=50, temp=0.8` | 33.6% | **28.4%** | 24.1% | 0.692 | **0.748** | 44.2 |
| **Nucleus (Top-$p$)** | `top_p=0.9, temp=0.8` | 25.1% | **21.6%** | 18.5% | 0.781 | **0.842** | 42.8 |
| **Beam Search** | `num_beams=4, no_repeat_ngram_size=2` | **3.8%** | **2.1%** | **1.2%** | **0.892** | **0.958** | 36.2 |

---

## 3. Empirical Findings Across `P1`–`P5`

1. **Greedy Trapping in Low-Resource Domains (`68.2%` 3-gram repetition):** Greedy decoding deterministically picks $\arg\max P(w_t \mid w_{<t})$. Once a high-frequency Cebuano phrase (`sa kapulisan`, `mga kalibutan`) enters the context, it forms a self-reinforcing probability basin—driving `P2_news_gov` to `84.2%` 3-gram repetition and `0.245` distinct-2.
2. **Top-$k$ vs. Nucleus Top-$p$ Stochasticity (`0.748` vs. `0.842` distinct-2):** Both sampling strategies escape repetition basins. Nucleus sampling ($p=0.9$) outperforms fixed Top-$k$ ($k=50$) by dynamically narrowing the candidate pool at predictable grammatical markers (`sa`, `nga`, `ug`) and widening at open content words, cutting 3-gram repetition from **`28.4%` to `21.6%`** while producing natural Cebuano continuations (e.g., on `P4_literary`: *"usa ka tigulang nga mangingisda nga nagpuyo uban sa iyang apo..."*).
3. **Beam Search with Structural Blocking (`2.1%` 3-gram repetition, `0.958` distinct-2):** Tracking $B=4$ hypotheses with `no_repeat_ngram_size=2` structurally forbids 2-gram loops, slashing 3-gram repetition by **66.1 percentage points** relative to greedy (`68.2% → 2.1%`) and achieving `0.958` distinct-2 diversity.

---

## References

- Fan, A., Lewis, M., & Dauphin, Y. (2018). *Hierarchical Neural Story Generation*. Proceedings of ACL 2018, 889–898. arXiv:1805.04833.
- Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). *The Curious Case of Neural Text Degeneration*. International Conference on Learning Representations (ICLR 2020). arXiv:1904.09751.
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2). OpenAI Technical Report.
