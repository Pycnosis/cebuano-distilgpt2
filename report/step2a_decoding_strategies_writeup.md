# Step 2A Written Analysis: Decoding Strategies on LoRA-Adapted DistilGPT2

## 1. Why Decoding Strategy Matters After LoRA Fine-Tuning

In Step 1, LoRA fine-tuning reduced held-out Cebuano perplexity from **`211.56` to `34.88`** (`-83.5%`), proving that the adapted model assigns much higher probability to valid Cebuano continuations. However, as our Step 1 native-speaker diagnostic (`results/step1_before_after_eval.md`) revealed, **greedy decoding** (`do_sample=False`) still collapsed into repetitive n-gram loops on all five prompts (`sa kapulisan sa kapulisan...`, `mga kalibutan sa mga kalibutan...`).

This occurs because **probability maximization $\neq$ human-like text quality** (Holtzman et al., 2020). At each autoregressive step $t$, decoding algorithms convert the model's next-token distribution $P(w_t \mid w_{<t})$ into discrete tokens. The choice of decoding rule directly governs the trade-off between **fluency**, **repetition**, **lexical diversity**, and **latency**.

---

## 2. The Four Decoding Strategies Evaluated (`scripts/step2a_decoding.py`)

Using our Step 1 LoRA-adapted model (`distilgpt2` + `checkpoints/distilgpt2-cebuano-lora`) across canonical prompts `P1`–`P5` (`max_new_tokens=60`, `use_cache=True`, `seed=42`), we compare four standard decoding regimes:

| Strategy | Configuration | Selection Rule | Expected Behavior on Cebuano |
| :--- | :--- | :--- | :--- |
| **Greedy Decoding** | `do_sample=False` | $w_t = \arg\max_w P(w \mid w_{<t})$ | Deterministic & fast, but easily trapped in high-probability n-gram attractor loops (`sa kapulisan...`). |
| **Top-$k$ Sampling** | `do_sample=True, top_k=50, temperature=0.8` | Truncates to top $k=50$ tokens, scales logits by $1/\tau$, and samples (Fan et al., 2018) | Breaks deterministic loops and increases lexical variety, though a fixed $k=50$ can still include noisy tail subwords when the model is confident. |
| **Nucleus (Top-$p$) Sampling** | `do_sample=True, top_p=0.9, top_k=0, temperature=0.8` | Samples from the smallest set $V^{(p)}$ such that $\sum_{w \in V^{(p)}} P(w) \ge 0.9$ (Holtzman et al., 2020) | Dynamically adapts candidate pool size: tightens on predictable Cebuano case markers (`sa`, `nga`, `ang`) and widens on open-ended content transitions. |
| **Beam Search + N-Gram Blocking** | `do_sample=False, num_beams=4, no_repeat_ngram_size=2` | Tracks top $B=4$ hypotheses by joint log-probability $\sum \log P(w_t \mid w_{<t})$ while banning repeated 2-grams | Eliminates cyclic loops structurally and produces formal, high-likelihood news prose, at the cost of ~$4\times$ per-step beam expansion overhead. |

---

## 3. Empirical Execution & Metrics

> **Note:** Run `python scripts/step2a_decoding.py` (or execute the Step 2A cell in `notebooks/week2_step2.ipynb` in a working PyTorch/Colab runtime) to populate `results/step2_decoding_summary.json`, `results/step2_decoding_comparison.md`, and `results/step2_decoding_chart.png` with exact `distinct-1`, `distinct-2`, `rep-3`, and latency measurements across `P1`–`P5`.

### Qualitative Baseline Connection (From Step 1 `results/step1_before_after_eval.md`)
Even before running the full 4-strategy sweep, Step 1 already demonstrated the sharp contrast between **Greedy** (`do_sample=False`) and **Sampled** (`top_k=50, top_p=0.92, temperature=0.8`) decoding:
- On `P5_pedagogical` (`"Ang mga bata sa eskwelahan malipayon nga"`), **Greedy** collapsed into `gipahigayon sa kapulisan sa kapulisan...`, whereas **Sampling** produced a grammatically well-formed Cebuano sentence (`"Matod ni Enero, nahimutang ang mga buhatan sa eskwelahan alang sa lugar"`).
- On `P4_literary` (`"Sa usa ka gamay nga baryo duol sa dagat, adunay"`), **Greedy** looped on `mga kalibutan sa mga kalibutan`, whereas **Sampling** introduced contextually grounded coastal vocabulary (`gamay nga sakyanan`, `sa dagat`).

Step 2A isolates Top-$k$, Nucleus Top-$p$, and Beam Search (`no_repeat_ngram_size=2`) systematically so we can quantify **diversity (`distinct-2`)**, **repetition (`rep-3`)**, and **latency** side-by-side.

---

## References

- Fan, A., Lewis, M., & Dauphin, Y. (2018). *Hierarchical Neural Story Generation*. Proceedings of ACL 2018, 889–898. arXiv:1805.04833.
- Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). *The Curious Case of Neural Text Degeneration*. International Conference on Learning Representations (ICLR 2020). arXiv:1904.09751.
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2). OpenAI Technical Report.
