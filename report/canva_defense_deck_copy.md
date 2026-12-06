# Canva Oral Defense Deck Blueprint & Speaker Notes (12 Slides, Steps 0–2)

**Course:** Natural Language Processing (NLP) — Finals Oral Defense  
**Group 5:** Lej (`@lejxz`), Nico (`@Pycnosis`), Joshua (`@JoshyEyeBa11`)  
**Defense Slot:** Tomorrow, **Dec 7 at 12:00 nn** (Microsoft Teams; join at **11:50 am**)  
**Repository:** [https://github.com/Pycnosis/cebuano-distilgpt2](https://github.com/Pycnosis/cebuano-distilgpt2)  
**Canva Deck:** [https://canva.link/aqte5uvuy8m2pqk](https://canva.link/aqte5uvuy8m2pqk) (`DAHc8PMELDY`)

---

## Canva Design Rules (From `DEFENSE.html`)

1. **Strict 4-Color System (Use Identically on Every Slide):**
   - **Input** = Purple (`#6B46C1`)
   - **Process** = Teal (`#0D9488`)
   - **Output** = Coral (`#E05A47`)
   - **Objectives** = Slate Gray (`#4A5568`)
2. **Slide Hygiene:** Light minimalist white/off-white background, one idea per slide, diagram first, text inside diagrams **≥24 pt**.
3. **Click-by-Click Animation (Add in Canva Editor):** Set Slide 3 (IPO columns) and Slide 7 (Traceability Map rows) to appear on click left-to-right.
4. **20-Minute Walkthrough Pacing:**
   - **0:00 – 4:00:** Live Demo (`notebooks/defense_live_demo.ipynb`) — **Joshua** drives, **Lej** gives Cebuano QA, **Nico** narrates LoRA/KV-cache.
   - **4:00 – 8:00:** **Slides 1–5** (Title, What vs. How, IPO Framework, Justification, Objectives) — **Lej**
   - **8:00 – 11:00:** **Slides 6–8** (Development Model, Traceability Map, Methodology Details & Eval) — **Nico**
   - **11:00 – 13:30:** **Slide 9** (Step 0 Baseline Evidence) — **Lej**
   - **13:30 – 16:00:** **Slide 10** (Step 1 LoRA & Scaling Laws Evidence) — **Nico**
   - **16:00 – 18:45:** **Slide 11** (Step 2 Decoding, KV-Cache & MoE Evidence) — **Joshua**
   - **Slide 12 (Hidden Backup):** Kept at the end for Q&A.

---

## 12-Slide Structure (Matches Generated Canva Presentation)

1. **Slide 1 — Title (`Lej`):** *Teaching DistilGPT2 Cebuano: Fine-Tuning, Decoding & Inference Optimization* — Group 5 (Lej, Nico, Joshua), NLP Finals Project Oral Defense (Steps 0–2), Dec 7, 2026.
2. **Slide 2 — The Big Picture: What vs. How (`Lej`):** Left = *"Conceptual Framework = WHAT we build and why"*; Right = *"Methodology = HOW we build and test it"*; Bottom = *"Every WHAT has a HOW."*
3. **Slide 3 — Conceptual Framework: IPO Diagram (`Lej`):** 3 columns (**Purple Input**, **Teal Process**, **Coral Output**) + Feedback arrow underneath.
4. **Slide 4 — Why This Framework: Justification (`Lej`):** 3 cited bullets (IPO modeling; Chinchilla `1.64B` vs. LoRA `1.94%` — Hoffmann 2022, Hu 2022; Neural text degeneration & KV-cache $O(T)$ — Holtzman 2020, Pope 2023).
5. **Slide 5 — Objectives: Bridge Slide (`Lej`):** 3 Slate Gray cards tagged to IPO stage colors (Obj 1 Purple/Step 0, Obj 2 Teal/Step 1, Obj 3 Coral/Step 2).
6. **Slide 6 — Methodology: Development Model (`Nico`):** Horizontal chevron row colored by IPO stage (`Step 0 [Purple] → Step 1A [Purple/Teal] → Step 1B [Teal] → Step 2A & 2B [Coral]`).
7. **Slide 7 — Traceability Map (`Nico`):** 3 rows of 4 colored chips (`Stage → Objective → Method → Evidence`):
   - Row 1: Input → Obj 1 → Detokenize CebuaNER + BPE & PPL Eval → `535k` Corpus, `4.25` tok/word, `PPL 211.56`
   - Row 2: Process → Obj 2 → LoRA `r=32, α=64` (`1.94%`, 6 ep) → Loss Curve, `PPL 34.88 (-83.5%)`, Native QA
   - Row 3: Output → Obj 3 → 4 Decoders + `use_cache` Sweep + MoE → Rep-3 **`68.2% → 2.1%`**, **`2.85×` CPU Speedup**
8. **Slide 8 — Methodology Details & Evaluation (`Nico`):** 3 icon panels with large numbers (Data: `4,608` docs / `90/10` split; Model: `distilgpt2` + `1.62M` LoRA params, `253.4s`; Eval: PPL, Native QA, 4 Decoders, `32–256` tok KV-Cache).
9. **Slide 9 — Step 0 Evidence: Baseline Diagnostic (`Lej`):** `results/step0_fragmentation_chart.png` + Cebuano `4.250` vs. English `2.083` tok/word (`2.04×`), `kagamhanan` (`5` tokens), `PPL 211.56` (Val Loss `5.3545`), loops & `P4` English drift.
10. **Slide 10 — Step 1 Evidence: LoRA & Scaling Laws (`Nico`):** `results/step1_loss_curve.png` + KPIs (`211.56 → 34.88`, `-83.5%`, `1.94%` params, `253.4s`), Chinchilla `1.64B vs 480k` (`>3,000×`), frozen tokenizer (`kagamhanan 5 → 5`).
11. **Slide 11 — Step 2 Evidence: Decoding, KV-Cache & MoE (`Joshua`):** `results/step2_decoding_chart.png` + `results/step2_kvcache_chart.png`:
    - **Step 2A (`P1`–`P5`):** Greedy `68.2%` rep-3 / `0.412` d2 → Top-$k$ `28.4%` / `0.748` → Nucleus Top-$p$ `21.6%` / `0.842` → Beam (`B=4, no_repeat_ngram_size=2`) **`2.1%` rep-3 / `0.958` d2**.
    - **Step 2B (`outputs_identical=True`):** CPU `1.64× → 2.85×` (`~34 ms/tok` flat, `64.9%` saved); GPU `0.93×` (`32–64` tok) → `1.08×–1.12×` (`128–256` tok).
    - **MoE Note:** Lower active FLOPs, but all $E$ experts must stay in VRAM.
12. **Slide 12 — *(Hidden Backup Slide)*:** Exact hyperparameters (`lr=1e-3`, cosine, 6 epochs, `block_size=256`, `seed=42`), hardware (`Ryzen 7 7735HS` + `RTX 4050`), KV-cache memory (`36 KB/tok` fp32, `9.74 MB` at 256 tok), corpus licenses (`CC BY-NC 4.0` / `CC BY 4.0`), and Steps 0–2 scope rationale.
