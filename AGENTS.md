# Agent & Contributor Guidelines — `veo-video-creation-workflow` (`v4.1+`)

All AI agents and contributors modifying this repository must adhere strictly to these engineering, prompt-compaction, and multimodal conditioning rules.

---

## 1. Zero Embedded Prompts (External `.txt` Runtime Templates Only)

- Never hardcode LLM system instructions, filename-classification prompts, or user-turn expansion wrappers inside Python scripts (`generate_veo_video_v4.py`).
- Load all prompt templates dynamically from external `.txt` files at runtime (`gemini_prompt_config.txt`, `gemini_filename_prompt_template.txt`, `gemini_user_prompt_template.txt`) so operators can tune cinematography rules without editing Python code.

---

## 2. Single-Tuple Prompt Compaction & Attention-Drift Mitigation

- **Front-Loaded Single-Register Anchors (Tokens 1–30):** Open `gemini_prompt_config.txt` directly with cinematography action verbs, optical constraints, and raw-plate modifiers. Ban conversational persona filler (`"You are an expert..."`, `"Please enrich..."`) and multi-style LUT menus (`Neo-noir`, `Vintage`, `Film grain`, `Whip Pan`).
- **Compaction Target (`<= 400` System Words):** Keep system instructions compact near the opening attention-sink tokens to prevent mid-context attention decay across local sliding-window layers and preserve `>= 35%` KV-cache headroom on local `gemma4:26b` / `gemma4:31b` runners.
- **Depth-Matched Few-Shot Exemplars:** Maintain `2` complete `~110–130`-word raw-plate exemplars at the end of `gemini_prompt_config.txt`. Never append a terse (`< 50`-word) trailing example, which triggers recency-bias length collapse.

---

## 3. Two-Layer Conditioning & Stage-2 Video Diffusion Safety

1. **Layer 1 (Global Mechanical Plate Hygiene) vs. Layer 2 (Per-Beat Artistic Intent):**
   - Keep global `gemini_prompt_config.txt` focused on immutable raw-plate invariants: `generate_audio=False` (zero dialogue/music/SFX tokens), ungraded linear color (zero LUTs/grain), uncropped hero hardware, and **at-most-once `{CHARACTER_DESC}` emission**.
   - Avoid forcing identical `35mm` medium-wide lateral tracking or mandatory 3-plane inventories on intimate close-ups, which triggers the **Second-Order Video Blandness Trap** (camera pullback, reduced subject scale, and inter-scene motion homogenization). Let `storyboard.md` govern per-scene focal intimacy (`85mm` locked portrait vs. `24mm` environmental wide) and chiaroscuro contrast.
2. **Duplicate-Entity Clone Prevention:**
   - Emit each `{CHARACTER_DESC}` token **at most once** in the generated prompt and expand via `expand_character_placeholders_once()` (subsequent mentions use brief deterministic role labels). Multi-mention indefinite expansion causes Veo 3.1 to spawn duplicate actor clones.
3. **Multimodal RAI Optical Hygiene & Reference Ordering:**
   - Use `"rim-lit edge separation"` rather than `"translucent"` or `"sheer"` on backlit wardrobe paired with human portrait references (avoids Vertex AI RAI false-positive filter `15236754`).
   - Preserve **Storyboard-First + Prompt-Order Cast** selection (`MAX_REF_IMAGES = 3`) and escalate 5-character ensemble scenes from `veo-3.1-fast-generate-001` to standard `veo-3.1-generate-001` when cast identity separation is critical.
4. **Endpoint Separation:**
   - Route frontier Gemini prompt compilation (`gemini-4-neon` / `gemini-3.1-pro-preview`) through `GEMINI_LOCATION = "global"` and Veo 3.1 video generation through regional `LOCATION = "us-central1"`.

---

## 4. Python Standards, Security & Pre-Commit Hygiene

- Enforce strict PEP 484 type annotations (zero `Any`), Google-style module/function docstrings, exact `==` version pins in `requirements.txt`, Zero-PII relative paths (no hardcoded personal drive letters or user directories), and `gitleaks detect --source=. --verbose` (`0` leaks) prior to any Git commit.
