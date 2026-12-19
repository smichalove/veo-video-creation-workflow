# Veo 3.1 Batch Video Generation Workflow (`v4.1` — Causal Lexical Steering Release)

![Python Version](https://img.shields.io/badge/python-3.10%2B-blue)
![Google Cloud Platform](https://img.shields.io/badge/Google%20Cloud-Vertex%20AI-4285F4?logo=google-cloud)
![Veo 3.1 GA](https://img.shields.io/badge/Veo-3.1%20GA-0F9D58)
![Prompt Steerer](https://img.shields.io/badge/Prompt%20Steerer-Gemini%204%20Neon%20%7C%20Gemma%204-8E75B2)

An open-source, Markdown-driven batch video production pipeline for **Google Veo 3.1 GA** (`veo-3.1-fast-generate-001`, `veo-3.1-generate-001`, `veo-3.1-lite-generate-001`) on **Vertex AI**, engineered to compile human-readable `storyboard.md` and `cast.md` files into **ungraded 4K / 720p 8-second linear raw camera plates** ready for **DaVinci Resolve** color grading.

---

## Why `v4.1` Was Created: Escaping the Blandness & Menu-Dilution Trap

In `v4.0`, the upstream LLM prompt-rewriting step suffered from three failure modes common in generative video pipelines:
1. **Conversational & Menu Dilution ("The Blandness Trap"):** Opening with polite persona framing (*"You are an expert cinematic prompt engineer..."*) and dumping 45-item generic camera/filter menus (*Neo-noir*, *Vintage*, *Shaky Cam*, *Whip Pan*) diluted attention and injected baked-in LUTs and synthetic film grain that destroyed linear dynamic range in post-production.
2. **Trailing Few-Shot Length Truncation:** Ending the system prompt with a short **38-word example** anchored the model's output length around ~70–110 words, dropping three-plane spatial geometry and lens optics.
3. **Hardcoded Fallback Prompts & Retired Model IDs:** Embedded prompt strings in Python could silently override external configuration files, while `v4.0` pointed at retired preview model IDs.

### What's New in `v4.1`
* **100% Externalized `.txt` Prompt Architecture (Zero Embedded Prompts):** All LLM instructions live exclusively in three runtime-reloaded `.txt` files (`gemini_prompt_config.txt`, `gemini_user_prompt_template.txt`, `gemini_filename_prompt_template.txt`). Python contains zero hardcoded prompt literals or silent fallbacks (`FileNotFoundError` on missing templates), so prompt tweaks take effect live between scenes.
* **Compacted Single-Tuple Lexical Steering (`-41.7%` System Words, `-32.3%` Total Prompt Tokens):** Replaces verbose prose menus with front-loaded cinematography addressing keys (`24/35/50/85mm` optics, explicit Foreground/Midground/Background depth planes, physical directional lighting, tactile fabric physics, and linear ungraded output) paired with two ~110-word depth-matched exemplars.
* **Vertex AI GA Defaults + Hybrid Local Ollama Support (`--prompt-provider {gemini,ollama}`):** Defaults to live Vertex AI GA **`veo-3.1-fast-generate-001`** and **`gemini-4-neon`** (configurable via `--veo-model` and `--gemini-model`), and supports local **Ollama** (`gemma4:26b` / `gemma4:31b` at `temperature=0.7`, `repeat_penalty=1.15`, `think=False`) for `$0` offline prompt dry-runs and `429`-free batch execution.
* **Cost Optimization (`generate_audio=False` by Default) & Pinned Dependencies:** Disables Veo audio generation by default (~33%+ render cost reduction for silent editorial plates), fixes `--scene-number <N>` single-scene scoping, and pins all packages strictly with `==` in `requirements.txt`.

---

## Empirical Research Summary: `v4.0` vs. `v4.1` A/B/C Benchmark (`26B-MoE` & `31B-Dense`)

To validate `v4.1` before release, we evaluated `N = 12` paired storyboard scenes across four multi-scene production projects (`CSO-WAN-ALBUM-VEO-12`, `SHA-256: 855d87577614ef29c5fb4aa30064e8fe1916f0e73d0b6b3345f04ad9bf9f0f41`) under identical decoding controls (`temperature=0.7`, `repeat_penalty=1.15`, `think=False`, `num_ctx=8192`) on both **Sparse Mixture-of-Experts (`gemma4:26b`, 26B-A4B)** and **Dense (`gemma4:31b`)** models.

### What the Three Test Arms Are
* **Arm A — Legacy `v4.0` Blandness Baseline (`655` system words, Length-Controlled `Δ = 0.00%` vs. Arm B):** Conversational persona opener (*"You are a helpful and experienced video prompt assistant... Please carefully review and enrich..."*), the 45-item `v4.0` camera/style menus (*Neo-noir*, *Vintage*, *Shaky Cam*), and `v4.0`'s **38-word trailing example**—Length-Controlled at `655` words (`0.0%` word-length delta vs. Arm B).
* **Arm B — Full Verbose Lexical Steering (`655` system words):** Front-loaded cinematography verbs in tokens 1–30 (*"Choreograph, block, and expand..."*), full four-section `CONTEXT -> ENTITY -> ACTION -> CONSTRAINT` rules (`24/35/50/85mm` lenses, Foreground/Midground/Background planes, linear ungraded Resolve plate, zero LUTs/grain), and **two ~110-word depth-matched exemplars**.
* **Arm C — `v4.1` Compacted Single-Tuple Lexical Steering (`382` system words, shipped default):** Compresses Arm B's four sections into **3 tight single-register cinematography bullets** (`-41.7%` system words; `-32.3%` total prompt tokens per scene) plus the same **two ~110-word depth-matched exemplars**.

### Cross-Architecture Results (`72` Total Paired Evaluations Across `26B-MoE` & `31B-Dense`)

Each compiled prompt was scored across five deterministic raw-plate production gates:
1. **G1:** `100%` verbatim retention of `{CHARACTER_DESC}` placeholders
2. **G2:** Zero banned LUT, synthetic grain, or camera-gimmick leakage
3. **G3:** Zero audio/dialogue/SFX leakage (`generate_audio=False` silent plate)
4. **G4:** Concrete lens focal length (`24/35/50/85mm`) + explicit multi-plane spatial staging (`Foreground`/`Midground`/`Background`)
5. **G5:** Linear/ungraded raw-plate closure

| Model Architecture | Arm | System Words | Mean Prompt Tokens | All 5 Raw-Plate Gates Pass | Mean Rubric (`/5`) | Concrete Lens + 3-Plane (G4) | Zero LUT/Grain Leak (G2) | Mean Output Words | Exact McNemar `p` vs. Arm A |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sparse MoE (`gemma4:26b`)** | **A: Legacy `v4.0` Baseline** | `655` | `1,241.8` | **`0.0%` (`0/12`)** | `3.667` | `0.0%` | `83.3%` | `104.3` | — |
| **Sparse MoE (`gemma4:26b`)** | **B: Full Lexical Steering** | `655` | `1,529.3` | **`91.7%` (`11/12`)** | `4.917` | `100.0%` | `91.7%` | `157.8` | `p = 0.00098` |
| **Sparse MoE (`gemma4:26b`)** | **C: `v4.1` Compacted Lex** | **`382` (`-41.7%`)** | **`1,035.3` (`-32.3%`)** | **`100.0%` (`12/12`)** | **`5.000`** | **`100.0%`** | **`100.0%`** | `155.0` | **`p = 0.00049`** |
| **Dense (`gemma4:31b`)** | **A: Legacy `v4.0` Baseline** | `655` | `1,241.8` | **`0.0%` (`0/12`)** | `3.750` | `0.0%` | `83.3%` | `109.8` | — |
| **Dense (`gemma4:31b`)** | **B: Full Lexical Steering** | `655` | `1,529.3` | **`100.0%` (`12/12`)** | `5.000` | `100.0%` | `100.0%` | `149.6` | `p = 0.00049` |
| **Dense (`gemma4:31b`)** | **C: `v4.1` Compacted Lex** | **`382` (`-41.7%`)** | **`1,035.3` (`-32.3%`)** | **`100.0%` (`12/12`)** | **`5.000`** | **`100.0%`** | **`100.0%`** | `153.5` | **`p = 0.00049`** |

> **Full Technical Case Study:** See [docs/V4_1_ENGINEERING_CASE_STUDY.md](docs/V4_1_ENGINEERING_CASE_STUDY.md) for the complete cross-architecture methodology, Stage-2 Veo 3.1 visual A/B findings (single-expansion clone prevention, character-first reference priority, and `veo-3.1-fast` vs. `veo-3.1-generate-001` Standard industrial-prop fidelity), and hybrid pipeline economics (`< 0.05%` Stage-1 token cost share).

---

## Which Script to Use?

* **`generate_veo_video_v4.py` (`v4.1` — Recommended Production Workflow):** Full reference-image support, dynamic storyboard/cast hot-reloading, externalized Compacted Lexical Steering `.txt` templates, DaVinci Resolve AI clip naming (`FMP_010_ACTION_CAST.mp4`), and dual `gemini` / `ollama` prompt-steerer backends.
* **`generate_veo_video_v3.py` (Direct Storyboard Mode):** Passes `storyboard.md` descriptions (with `{CHARACTER_DESC}` expansion and `[IMAGE: ...]` references) directly to Veo without an intermediate LLM prompt-expansion pass.
* **`generate_veo_video_v2.py` / `generate_veo_video_ext.py` (Legacy Examples):** Minimal standalone examples kept for historical reference.

---

## Prerequisites & Google Cloud Setup

1. **Python 3.10+** and **Google Cloud SDK (`gcloud`)** installed in your `PATH`.
2. **Install Pinned Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Authenticate & Configure Vertex AI + Cloud Storage:**
   ```bash
   gcloud auth login
   gcloud config set project YOUR_PROJECT_ID
   gcloud services enable aiplatform.googleapis.com storage.googleapis.com
   gcloud storage buckets create gs://YOUR_BUCKET_NAME --location=us-central1
   gcloud auth application-default login
   ```
4. **Set Required Environment Variables:**
   ```bash
   export GOOGLE_CLOUD_PROJECT="YOUR_PROJECT_ID"
   export GCS_BUCKET_URI="gs://YOUR_BUCKET_NAME"
   ```
   *(On Windows PowerShell: `$env:GOOGLE_CLOUD_PROJECT="YOUR_PROJECT_ID"; $env:GCS_BUCKET_URI="gs://YOUR_BUCKET_NAME"`)*

---

## Input Files & External Prompt Templates

### 1. `cast.md`
Define each character once using `KEY: [IMAGE: "optional/ref.jpg"] Physical & wardrobe description`:
```markdown
# --- Cast Definitions ---
HERO_DESC: [IMAGE: "assets/hero_ref.jpg"] Character study of a 30-year-old mountaineer in a weathered navy wool coat, wind-chapped skin, NO GLASSES.
JESSE_DESC: Jesse Sinclair, 28-year-old rider in a structured dark leather jacket and denim...
```

### 2. `storyboard.md`
Write each 8-second camera beat as a `-` bullet referencing `{CAST_KEYS}` and optional scene-level `[IMAGE: "path.jpg"]` plates:
```markdown
# --- ACT 1 ---
# Scene 1
- {JESSE_DESC} walks along the quiet harbor edge at dusk. 4K, raw plate.

# Scene 2
- [IMAGE: "assets/chapel_wide.jpg"] {HERO_DESC} steps into a darkened stone interior and clicks on a metal flashlight. 4K, raw plate.
```

### 3. External `.txt` Prompt Templates (Required in `v4.1`)
`generate_veo_video_v4.py` loads all three templates fresh on every scene (no code edits or restarts needed):
* **`gemini_prompt_config.txt`**: Compacted Single-Tuple Lexical Steering system prompt + depth-matched raw-plate exemplars.
* **`gemini_user_prompt_template.txt`**: User-turn template (`<<STORY_CONTEXT>>`, `<<CAST_CONTEXT>>`, `<<SCENE_PROMPT>>`).
* **`gemini_filename_prompt_template.txt`**: Deterministic DaVinci Resolve filename classifier (`<<PREFIX>>_XXX_ACTION_CAST.mp4`).

---

## Usage (`generate_veo_video_v4.py`)

```bash
# Preview all parsed scenes and reference images offline (no API calls)
python generate_veo_video_v4.py --list-scenes --storyboard storyboard.md --cast cast.md

# Render a single scene using Vertex AI Gemini 4 Neon + Veo 3.1 Fast GA (default)
python generate_veo_video_v4.py --scene-number 1

# Render using High-Fidelity Standard Veo 3.1 GA and a custom Resolve clip prefix
python generate_veo_video_v4.py --scene-number 1 --veo-model veo-3.1-generate-001 --filename-prefix MYFILM

# Use local Ollama (Gemma 4 26B MoE or 31B Dense) as the prompt steerer + Vertex Veo 3.1 renderer
python generate_veo_video_v4.py --run-all --prompt-provider ollama --ollama-url http://localhost:11434 --ollama-model gemma4:26b
```

### CLI Reference (`v4.1`)
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--run-all` | `False` | Render all storyboard scenes sequentially (reloads `storyboard.md` & `cast.md` live before each scene). |
| `--scene-number <N>` | `None` | Render only scene `<N>`. |
| `--list-scenes` | `False` | Parse and print scenes + active reference images offline, then exit. |
| `--veo-model` | `veo-3.1-fast-generate-001` | Vertex AI Veo 3.1 GA model ID (`veo-3.1-fast-generate-001`, `veo-3.1-generate-001`, `veo-3.1-lite-generate-001`). |
| `--prompt-provider` | `gemini` | Stage-1 prompt-steering backend (`gemini` on Vertex AI or `ollama` locally). |
| `--gemini-model` | `gemini-4-neon` | Vertex AI Gemini GA model ID (`gemini-4-neon`, `gemini-4-hydrogen`, `gemini-3.8-flash`). |
| `--gemini-location` | `global` | Vertex AI endpoint location for Gemini 4 prompt steering (`global`; Veo 3.1 uses `GOOGLE_CLOUD_LOCATION`, default `us-central1`). |
| `--ollama-url` | `http://localhost:11434` | Base URL of local Ollama server when `--prompt-provider ollama`. |
| `--ollama-model` | `gemma4:26b` | Local Ollama model tag (`gemma4:26b` or `gemma4:31b`). |
| `--filename-prefix` / `--prefix` | `FMP` | Prefix for AI-classified DaVinci Resolve filenames (`<PREFIX>_010_ACTION_CAST.mp4`; also reads `PROJECT_PREFIX` / `FILENAME_PREFIX`). |
| `--storyboard` / `--cast` | `storyboard.md` / `cast.md` | Input Markdown file paths (supports freeform or `-` scene lines, per-scene `negative_prompt: ...`, and section-level `cast_file: ...` overrides). |
| `--output-dir` | `rendered_clips` | Destination directory for rendered `.mp4` plates (also reads `OUTPUT_DIR`). |
| `--duration` | `8` | Clip duration in seconds (`generate_audio=False` unless `--generate-audio` is passed). |
| `--overwrite` | `False` | Re-render scenes even if a matching clip already exists in `--output-dir`. |
