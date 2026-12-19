# `v4.1` Engineering Case Study: Single-Tuple Lexical Compaction & Stage-2 Veo 3.1 Plate Guards

> **Release:** `veo-video-creation-workflow` `v4.1.0`  
> **Benchmark Corpus:** `CSO-WAN-ALBUM-VEO-12` (`N = 12` paired storyboard beats across 4 multi-scene video productions; `72` paired local evaluations across `gemma4:26b` Sparse MoE and `gemma4:31b` Dense + live end-to-end Vertex AI `gemini-4-neon` + Veo 3.1 `.mp4` functional testing; `SHA-256: 855d87577614ef29c5fb4aa30064e8fe1916f0e73d0b6b3345f04ad9bf9f0f41`).

---

## 1. Motivation: Why `v4.0` Failed on Raw DaVinci Resolve Camera Plates

In `v4.0`, the Stage-1 LLM prompt-expansion pass suffered from three systematic production defects:
1. **Conversational & Menu Dilution ("The Blandness Trap"):** Opening with persona framing (*"You are an expert cinematic prompt engineer..."*) followed by 45-item camera/style menus (*Neo-noir*, *Vintage*, *Shaky Cam*, *Whip Pan*) dispersed probability mass across conflicting visual registers and injected baked-in LUTs and synthetic film grain into plates meant for linear color grading.
2. **Trailing Few-Shot Length Collapse:** Ending the system prompt with a **38-word example** truncated generated camera specifications to `~104–110` words (`0%` explicit focal-length + three-plane spatial staging).
3. **Stage-2 Reference & Entity-Expansion Bugs:**
   - Global `.replace("{CHARACTER_DESC}", full_description)` expanded repeated `{CHARACTER_DESC}` tokens into multiple indefinite noun phrases (*"A cinematic character study of..."*), causing Veo 3.1's text encoder to spawn **cloned duplicate characters** in multi-person scenes.
   - Prioritizing location backdrop images ahead of cast portraits inside Veo 3.1's 3-reference-image cap dropped lead cast faces on 3+ character ensembles.
   - Sharing a single regional Vertex AI `LOCATION = "us-central1"` across both Veo 3.1 (`us-central1`) and Gemini 4 frontier prompt steering (`global`) caused HTTP `404` failures on `gemini-4-neon`.

---

## 2. Stage-1 A/B/C Benchmark Design (`Length-Controlled Δ = 0.00%` + Compaction)

We evaluated `N = 12` paired character-bearing storyboard beats (`CSO-WAN-ALBUM-VEO-12`) loaded strictly from external `.txt` files under identical decoding parameters (`temperature = 0.7`, `repeat_penalty = 1.15`, `think = False`, `num_ctx = 8192`):

* **Arm A — Legacy `v4.0` Baseline (`655` system words, Length-Controlled `Δ = 0.00%` vs. Arm B):** Conversational persona opener, `v4.0` 45-item camera/filter menus, and `v4.0`'s 38-word trailing example.
* **Arm B — Full Verbose Lexical Steering (`655` system words):** Front-loaded cinematography verbs in tokens `1–30`, four verbose `CONTEXT -> ENTITY -> ACTION -> CONSTRAINT` rules (`24/35/50/85mm` lenses, Foreground/Midground/Background planes, linear ungraded Resolve plate, zero LUTs/grain), and two ~110-word depth-matched exemplars.
* **Arm C — `v4.1` Compacted Single-Tuple Lexical Steering (`382` system words, `-41.7%`):** Compresses Arm B into **3 single-register cinematography bullets** (`-32.3%` total prompt tokens per scene) plus the two depth-matched single-mention exemplars.

### Cross-Architecture Results (`72` Total Paired Evaluations)

| Model Architecture | Arm | System Words | Mean Prompt Tokens | All 5 Raw-Plate Gates Pass | Mean Rubric (`/5`) | Concrete Lens + 3-Plane (`G4`) | Zero LUT/Grain Leak (`G2`) | Mean Output Words | Mean Latency | Exact McNemar `p` vs. A |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sparse MoE (`gemma4:26b`)** | **A: Legacy `v4.0` Baseline** | `655` | `1,241.8` | **`0.0%` (`0/12`)** | `3.667` | `0.0%` | `83.3%` | `104.3` | `2.14s` | — |
| **Sparse MoE (`gemma4:26b`)** | **B: Full Lexical Steering** | `655` | `1,529.3` | **`91.7%` (`11/12`)** | `4.917` | `100.0%` | `91.7%` | `157.8` | `2.51s` | `0.00098` |
| **Sparse MoE (`gemma4:26b`)** | **C: `v4.1` Compacted Lex** | **`382` (`-41.7%`)** | **`1,035.3` (`-32.3%`)** | **`100.0%` (`12/12`)** | **`5.000`** | **`100.0%`** | **`100.0%`** | `155.0` | **`2.43s`** | **`0.00049`** |
| **Dense (`gemma4:31b`)** | **A: Legacy `v4.0` Baseline** | `655` | `1,241.8` | **`0.0%` (`0/12`)** | `3.750` | `0.0%` | `83.3%` | `109.8` | `50.45s`* | — |
| **Dense (`gemma4:31b`)** | **B: Full Lexical Steering** | `655` | `1,529.3` | **`100.0%` (`12/12`)** | `5.000` | `100.0%` | `100.0%` | `149.6` | `51.65s`* | `0.00049` |
| **Dense (`gemma4:31b`)** | **C: `v4.1` Compacted Lex** | **`382` (`-41.7%`)** | **`1,035.3` (`-32.3%`)** | **`100.0%` (`12/12`)** | **`5.000`** | **`100.0%`** | **`100.0%`** | `153.5` | `60.09s`* | **`0.00049`** |

*\*Dense `31B` timings reflect 2 concurrent client workers queued against a single-slot Apple M1 Max Metal runner (`~25–30s` single-call generation time vs. `2.43s` on Threadripper `26B-A4B`, ~10× lower per-call latency across our heterogeneous local nodes).*

---

## 3. Live Stage-2 Findings (`gemini-4-neon` + Veo 3.1 Visual A/B Inspection)

Live end-to-end `.mp4` rendering with **`gemini-4-neon` (`location="global"`)** and **Veo 3.1 (`location="us-central1"`)** surfaced four critical Stage-2 engineering lessons now enforced in `v4.1`:

1. **Single-Occurrence `{CHARACTER_DESC}` Deduplication Prevents Clone Hallucinations:**
   Reasoning models (`gemini-4-neon`) naturally reference characters across multiple clauses (spatial blocking, lighting, micro-acting). Expanding every `{CHARACTER_DESC}` occurrence into an indefinite `"A cinematic character study of..."` string causes Veo 3.1 to instantiate duplicate twins in ensemble shots. `v4.1` enforces single-placeholder emission in `gemini_prompt_config.txt` **and** deterministic single-expansion (`expand_character_placeholders_once()`) in Python—expanding occurrence #1 in full while converting any 2nd+ mention into a definite anaphoric back-reference, paired with `"duplicate people, twins, cloned characters"` in `negative_prompt`.
2. **Explicit Backdrop-First + Prompt-Order Cast Reference Selection (`<= 3` Images):**
   Veo 3.1 accepts at most `3` reference images per clip. `v4.1` preserves explicit scene `[IMAGE: ...]` location plates in slot `#1` (preventing architectural drift and avoiding portrait-specific input face-age false positives such as `Support code: 17301594`), then fills remaining slots with cast portraits ordered by appearance in the storyboard beat.
3. **Rim-Lit Optical Phrasing Avoids False-Positive Person-Image RAI Blocks:**
   Combining backlit linen/silk wardrobe with words like *"translucent"* or *"sheer"* alongside human reference photos can trip Vertex AI Veo RAI filters (`Support code: 15236754`). Prescribing *"rim-lit edge separation"* achieves the identical backlit optical contour with zero false-positive safety blocks.
4. **Veo 3.1 Model-Tier Selection (`veo-3.1-fast-generate-001` vs. `veo-3.1-generate-001` Standard) & Per-Project Artistic Tuning:**
   While `veo-3.1-fast-generate-001` excels on rapid visual blocking and 1–2 subject shots, 5-character ensembles and scenes requiring **fine industrial-design hierarchy** (`MARK LEVINSON` / `ANTHEM` instrumentation without duplicate-prop or reference-leak hallucinations) benefit substantially from `--veo-model veo-3.1-generate-001` (Standard). Finally, because universal three-plane raw-plate templates prioritize technical hygiene over dramatic asymmetry (risking a visual stock-footage "blandness basin" on intimate scenes), production projects should treat `gemini_prompt_config.txt` as a clean baseline to tune per-project for directorial framing and artistic intent.

---

## 4. Methodological Scope & Hybrid Pipeline Economics (`~3,000 : 1`)

* **Bundled Production Refactor Disclosure:** Arm A reflects the real shipped `v4.0` prompt (`Length-Controlled` at `655` words against Arm B) rather than an instruction-matched `Arm A_Steelman`; `Arm A -> Arm C` therefore measures the complete `v4.0 -> v4.1` production prompt upgrade.
* **Cost Asymmetry (`< 0.05%` Stage-1 Token Share):** Compiling 46 scenes costs `~$0.04–$0.29` in cloud Gemini tokens versus `~$37–$128` in Stage-2 Veo 3.1 video renders (`generate_audio=False`). Using `--prompt-provider ollama` (`gemma4:26b` at `2.43s`/scene) pays off primarily as a **`$0` offline storyboard pre-flight compiler** that catches blocking, placeholder, and reference-image bugs before spending Stage-2 Veo render budget.
