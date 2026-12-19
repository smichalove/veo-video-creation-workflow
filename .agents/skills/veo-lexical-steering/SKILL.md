---
name: veo-lexical-steering
description: >-
  Guides prompt compilation, Single-Tuple Lexical Compaction, Attention-Drift
  mitigation, and Two-Layer Stage-1/Stage-2 Veo 3.1 video conditioning for
  veo-video-creation-workflow (v4.1+). Activate whenever editing
  gemini_prompt_config.txt, storyboard.md, cast.md, or generate_veo_video_v4.py.
---

# Veo 3.1 Causal Lexical Steering & Two-Layer Conditioning Skill (`v4.1+`)

Enforces zero-embedded-prompt hygiene, Single-Tuple Prompt Compaction, and Stage-2 diffusion safety across Vertex AI `gemini-4-neon` (`GEMINI_LOCATION=global`), local Ollama (`gemma4:26b` / `gemma4:31b`), and Google Veo 3.1 (`us-central1`).

---

## 1. External `.txt` Prompt Isolation (Zero Hardcoded Prompts)

- Keep all LLM system instructions, filename classifiers, and user-turn templates strictly in external `.txt` files loaded dynamically at runtime:
  - `gemini_prompt_config.txt` (Layer-1 raw-plate system rules + 2 depth-matched exemplars)
  - `gemini_filename_prompt_template.txt` (DaVinci Resolve clip naming)
  - `gemini_user_prompt_template.txt` (user-turn scene expansion wrapper)

---

## 2. Single-Tuple Prompt Compaction & Attention-Drift Guardrails

1. **Tokens `1–30` Single-Register Front-Loading:** Open `gemini_prompt_config.txt` directly with cinematography verbs, optical constraints, and ungraded linear-plate modifiers. Ban persona/politeness openers (`"You are an expert..."`, `"Please enrich..."`) and style/LUT menus (`Neo-noir`, `Vintage`, `Film grain`, `Whip Pan`).
2. **Compact System Footprint (`<= 400` System Words):** Packing operational constraints tightly near opening attention-sink tokens mitigates mid-context attention decay across local sliding-window layers and preserves `>= 35%` KV-cache headroom (`num_ctx=8192`, single-slot on 16 GB VRAM GPUs).
3. **Depth-Matched Few-Shot Exemplars:** End `gemini_prompt_config.txt` with `2` full `~110–130`-word raw-plate exemplars—never end with a terse (`< 50`-word) example, which collapses output length via recency bias.

---

## 3. Two-Layer Conditioning (Preventing the Second-Order Video Blandness Trap)

- **Layer 1 (`gemini_prompt_config.txt` — Immutable Mechanical Hygiene ONLY):**
  - `generate_audio=False` (zero dialogue, voiceover, music, or SFX descriptors).
  - Ungraded linear camera plate (zero LUTs, film grain, or lens-flare gimmicks).
  - **At-most-once `{CHARACTER_DESC}` emission** (`expand_character_placeholders_once()` prevents multi-mention duplicate-actor clone hallucinations in Veo 3.1).
  - **Multimodal RAI Optical Hygiene:** Use `"rim-lit edge separation"` rather than `"translucent"` or `"sheer"` on backlit wardrobe paired with human portrait references.
  - Keep named hero props/hardware uncropped inside the primary plane of focus.
- **Layer 2 (`storyboard.md` — Per-Beat Artistic Intent):**
  - Do not force uniform `35mm` lateral tracking or mandatory 3-plane inventories on intimate beats (causes `-54%` to `-75%` face-area pullback and inter-scene motion flattening).
  - Specify per-scene focal intimacy (`85mm` locked portrait vs. `24mm` wide), chiaroscuro lighting asymmetry, and camera motion directly per scene in `storyboard.md`.

---

## 4. Vertex AI Endpoint & Reference-Image Routing

- **Global Gemini + Regional Veo:** Keep `GEMINI_LOCATION=global` for frontier Gemini prompt compilation (`gemini-4-neon`) and `LOCATION=us-central1` for Veo 3.1 (`veo-3.1-fast-generate-001` or `veo-3.1-generate-001`).
- **Reference Priority (`MAX_REF_IMAGES = 3`):** Preserve **Storyboard-First + Prompt-Order Cast** reference ordering, skip `{PENDING_...}` image placeholders gracefully, and escalate 5-character ensemble beats to standard `veo-3.1-generate-001` when multi-actor identity fidelity is critical.
