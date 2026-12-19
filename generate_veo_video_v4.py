"""Generates video scenes using Google's Veo 3.1 model via the Google Gen AI SDK (Vertex AI).
Version 4.1: Causally Lexically Steered external prompt templates (zero embedded prompts),
dual prompt-steerer support (Vertex AI Gemini 4 Neon or local Ollama Gemma 4), configurable
GA Veo 3.1 model tiers ('veo-3.1-fast-generate-001', 'veo-3.1-generate-001', 'veo-3.1-lite-generate-001'),
reference image conditioning, and 'generate_audio=False' cost optimization.

Setup:
1. Install required packages: `pip install -r requirements.txt`
2. Authenticate with Google Cloud: `gcloud auth application-default login`
3. Ensure you have a GCS bucket and the `GCS_BUCKET_URI` environment variable is set.
"""

import os
import argparse
import time
import sys
import subprocess
import shutil
import platform
import re
import tempfile
import mimetypes
import glob
from PIL import Image
import qrcode
import io
from google.cloud import storage
import google.genai as genai
from google.genai import types
import requests
from urllib.parse import urlparse
import google.auth

# Force UTF-8 encoding for standard streams to prevent UnicodeEncodeError on Windows consoles
if sys.platform.startswith("win"):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
# --- Configuration (Vertex AI GA Model IDs) ---
# Veo 3.1 GA tiers: 'veo-3.1-fast-generate-001' ($), 'veo-3.1-generate-001' ($$$), 'veo-3.1-lite-generate-001'
VEO_MODEL_NAME = os.environ.get("VEO_MODEL_NAME", "veo-3.1-fast-generate-001")
GEMINI_MODEL_NAME = os.environ.get("GEMINI_MODEL_NAME", "gemini-4-neon")
PROMPT_PROVIDER = os.environ.get("PROMPT_PROVIDER", "gemini")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:26b")
FILENAME_PREFIX = os.environ.get("PROJECT_PREFIX", os.environ.get("FILENAME_PREFIX", "FMP"))
def _resolve_default_gcp_project():
    """Resolves GOOGLE_CLOUD_PROJECT from environment or gcloud ADC default."""
    env_proj = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if env_proj:
        return env_proj
    try:
        _, adc_proj = google.auth.default()
        return adc_proj
    except Exception:
        return None


PROJECT_ID = _resolve_default_gcp_project()
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
# Gemini 4 frontier models ('gemini-4-neon', 'gemini-4-hydrogen') are served via Vertex AI 'global' endpoint,
# whereas Veo 3.1 video generation ('veo-3.1-fast-generate-001') runs on regional 'us-central1'.
GEMINI_LOCATION = os.environ.get("GEMINI_LOCATION", "global")

# !!! YOUR BUCKET URI !!!
GCS_BUCKET_URI = os.environ.get("GCS_BUCKET_URI")

CAST_FILE = os.environ.get("CAST_FILE", "cast.md")
STORYBOARD_FILE = os.environ.get("STORYBOARD_FILE", "storyboard.md")

def _load_text_file_robustly(filename):
    """Loads a text file, attempting to decode with UTF-8 and falling back to UTF-16.

    This handles common text editor saving formats on Windows, including BOM.

    Args:
        filename (str): The path to the text file to load.

    Returns:
        list[str]: A list of lines from the file.

    Raises:
        IOError: If the file cannot be read or decoded.
    """
    try:
        # The most common and correct encoding. 'utf-8-sig' handles BOM.
        with open(filename, "r", encoding="utf-8-sig") as f:
            return f.readlines()
    except UnicodeDecodeError:
        # If the above fails, it's often because the file was saved as UTF-16.
        print(f"    - ⚠️  UTF-8 decoding failed for '{os.path.basename(filename)}'. Falling back to UTF-16.")
        try:
            with open(filename, "r", encoding="utf-16") as f:
                return f.readlines()
        except Exception as e:
            # If both fail, we raise an error.
            raise IOError(f"Could not decode file '{filename}' with UTF-8 or UTF-16.") from e
    except Exception as e:
        raise IOError(f"Could not read file '{filename}'.") from e

def load_cast(filename=CAST_FILE):
    """Reads a cast markdown file and parses character descriptions and associated images into a dictionary.

    The function expects a file where each line is in the format 'KEY: Description'.
    It ignores empty lines and lines starting with '#'.

    Args:
        filename (str): The path to the cast markdown file.

    Returns:
        dict: A dictionary mapping character keys to their descriptions and a list of image paths.
    """
    print(f"Loading cast from {filename}...")
    cast = {}
    if not os.path.exists(filename):
        print(f"⚠️  Cast file '{filename}' not found. Using empty cast.")
        return cast

    try:
        lines = _load_text_file_robustly(filename)
    except IOError as e:
        print(f"❌ Error loading cast file: {e}")
        return cast

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        
        # Expecting format KEY: Description (or {KEY}: Description)
        parts = line.split(":", 1)
        if len(parts) == 2:
            key = parts[0].strip()
            if key.startswith("{") and key.endswith("}"):
                key = key[1:-1].strip()
            value = parts[1].strip()
            char_data = {"description": value, "image_paths": []}

            # Extract all image tags from the cast description
            image_matches = re.findall(r'\[IMAGE:\s*(.*?)\]', value, re.IGNORECASE)
            if image_matches:
                char_data["image_paths"] = [match.strip().strip('"').strip("'") for match in image_matches]
                # Remove images from description
                value = re.sub(r'\[IMAGE:\s*(.*?)\]', '', value, flags=re.IGNORECASE).strip()
            
            # --- CLEAN DESCRIPTION ---
            # Remove labels like DOCSTRING:, FACIAL:, PROMPTING:, CONSTRAINTS:, ETHNICITY:, 1940s:, MODERN:, ROLE:
            # This makes the final substituted prompt much cleaner.
            labels_to_remove = [
                r'DOCSTRING:', r'FACIAL:', r'PROMPTING:', r'CONSTRAINTS:', r'ETHNICITY:', 
                r'1940s:', r'MODERN:', r'ROLE:', r'CINEMATIC CHARACTER STUDY:', r'DEMEANOR:', r'Physic:'
            ]
            for label in labels_to_remove:
                value = re.sub(label, '', value, flags=re.IGNORECASE).strip()
            
            char_data["description"] = value
            cast[key] = char_data
            if char_data["image_paths"]:
                print(f"  - Found {len(char_data['image_paths'])} character images for {key}")
    return cast

def load_storyboard(filename=STORYBOARD_FILE, characters={}):
    """Reads a storyboard markdown file and parses it into groups of scenes.

    The function processes a markdown file where scenes are listed with a '-' prefix.
    Lines starting with '#' are treated as group separators. It also handles
    in-line image references `[IMAGE: path]` and formats prompts using the
    provided characters dictionary.

    Args:
        filename (str): The path to the storyboard markdown file.
        characters (dict): A dictionary of character descriptions used to format
                           the prompts.

    Returns:
        list[list[dict]]: A list of scene groups. Each group is a list of scene
                          dictionaries.
    """
    print(f"Loading storyboard from {filename}...")
    groups = []
    current_group = []
    
    if not os.path.exists(filename):
        print(f"⚠️  Storyboard file '{filename}' not found. Using empty list.")
        return []

    try:
        lines = _load_text_file_robustly(filename)
    except IOError as e:
        print(f"❌ Error loading storyboard file: {e}")
        return []

    current_cast_file = None
    for line in lines:
        line = line.strip()
        if not line:
            continue

        if line.startswith("#"):
            if current_group:
                groups.append(current_group)
                current_group = []
            current_cast_file = None
        elif line.lower().startswith("negative_prompt:"):
            if current_group:
                current_group[-1]["negative_prompt"] = line.split(":", 1)[1].strip()
        elif line.lower().startswith(("cast_file:", "cast:")):
            current_cast_file = line.split(":", 1)[1].strip()
        else:
            raw_line = line[1:].strip() if line.startswith("-") else line

            # Extract ALL [IMAGE: path] tags from the line (ignoring {PENDING_...} placeholders)
            image_paths = []
            image_matches = re.findall(r'\[IMAGE:\s*(.*?)\]', raw_line, re.IGNORECASE)
            if image_matches:
                for match_text in image_matches:
                    path = match_text.strip().strip('"').strip("'")
                    if path and not (path.startswith("{") and path.endswith("}")) and "PENDING" not in path.upper():
                        image_paths.append(path)
                # Remove ALL image tags from the prompt text
                raw_line = re.sub(r'\[IMAGE:\s*(.*?)\]', '', raw_line, flags=re.IGNORECASE).strip()

            prompt = raw_line
            current_group.append({
                "prompt": prompt,
                "images": image_paths, # Store as a list
                "raw_line": raw_line,
                "negative_prompt": None,
                "cast_file": current_cast_file,
            })
    
    if current_group:
        groups.append(current_group)
    
    return groups

def create_prompt_slug(prompt: str) -> str:
    """Creates a file-safe slug from the first few words of a prompt.

    This is used as a fallback for filename generation if the AI-based
    naming fails. It cleans the prompt, takes the first three words,
    and joins them with underscores.

    Args:
        prompt (str): The full prompt string for a scene.

    Returns:
        str: A short, file-safe slug (e.g., "a_cinematic_shot").
    """
    # Remove placeholders like {CHARACTER_DESC}
    cleaned_prompt = re.sub(r'\{.*?\}', '', prompt)
    # Remove non-alphanumeric characters (except spaces) and collapse whitespace
    cleaned_prompt = re.sub(r'[^a-zA-Z0-9\s]', '', cleaned_prompt).strip()
    cleaned_prompt = re.sub(r'\s+', ' ', cleaned_prompt)
    # Take the first three words, make them lowercase, and join with underscores
    words = cleaned_prompt.lower().split()
    slug = "_".join(words[:3])
    return slug

def _build_character_backref(char_key: str, full_description: str) -> str:
    """Builds a definite anaphoric reference for accidental 2nd+ `{CHARACTER_DESC}` mentions.

    Prevents Veo from instantiating duplicate cloned characters when an upstream LLM emits
    the same `{CHARACTER_DESC}` token multiple times in a single scene prompt.

    Args:
        char_key (str): Character placeholder key (e.g., 'CELIA_DESC').
        full_description (str): Full physical character description from `cast.md`.

    Returns:
        str: Concise definite noun phrase referring back to the already-introduced entity.
    """
    named_match = re.search(
        r"(?:character\s+study\s+of|portrait\s+of)\s+([A-Z][A-Za-z.\s'-]{1,40}?)(?:,|\.|;|\s+in\s+(?:his|her|their)\b)",
        full_description,
    )
    if named_match:
        return named_match.group(1).strip()

    lead_clause = re.split(r"[,.]", full_description, maxsplit=1)[0].strip()
    lead_clause = re.sub(r"^(?:A|An)\s+cinematic\s+character\s+study\s+of\s+", "the same ", lead_clause, flags=re.IGNORECASE)
    lead_clause = re.sub(r"^(?:A|An)\s+", "the same ", lead_clause, flags=re.IGNORECASE)
    if lead_clause:
        return lead_clause
    clean_name = char_key.replace("_DESC", "").replace("_", " ").split("-")[0].strip().title()
    return f"the same {clean_name}"


def expand_character_placeholders_once(prompt: str, cast_descriptions: dict) -> str:
    """Expands the first `{KEY}` occurrence to its full cast study and deduplicates 2nd+ occurrences.

    Also strips any accidental Markdown backticks placed around `{KEY}` by the upstream LLM.

    Args:
        prompt (str): Rewritten prompt containing `{KEY}` placeholders.
        cast_descriptions (dict): Mapping of `char_key -> description_str` (or `char_key -> {'description': ...}`).

    Returns:
        str: Final Veo prompt with zero duplicate indefinite character instantiations.
    """
    expanded = prompt
    for char_key, raw_val in cast_descriptions.items():
        desc = raw_val["description"] if isinstance(raw_val, dict) else str(raw_val)
        placeholder = f"{{{char_key}}}"
        # Strip optional markdown backticks around `{KEY}` (e.g., `` `{LEAH_DESC}` ``)
        expanded = re.sub(rf"`+\s*{re.escape(placeholder)}\s*`+", placeholder, expanded)
        if placeholder in expanded:
            expanded = expanded.replace(placeholder, desc, 1)
            if placeholder in expanded:
                backref = _build_character_backref(char_key, desc)
                expanded = expanded.replace(placeholder, backref)
    return expanded


def _load_external_prompt_template(filename: str, env_var: str) -> str:
    """Loads an external .txt prompt template dynamically at runtime (zero embedded fallbacks).

    Args:
        filename (str): External template filename (e.g., 'gemini_prompt_config.txt').
        env_var (str): Optional environment variable override for custom template paths.

    Returns:
        str: Stripped UTF-8 prompt template string loaded fresh from disk.

    Raises:
        FileNotFoundError: If the external .txt template is missing across all candidate paths.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    env_override = os.environ.get(env_var)
    if env_override:
        candidates.append(env_override)
    candidates.extend(
        [
            os.path.join(os.getcwd(), filename),
            os.path.join(base_dir, filename),
        ]
    )
    for candidate in candidates:
        if os.path.isfile(candidate):
            content = "".join(_load_text_file_robustly(candidate)).strip()
            if content:
                return content
    raise FileNotFoundError(
        f"Required external prompt file '{filename}' not found (checked: {candidates}). "
        f"Embedded prompt fallbacks are disabled."
    )


def improve_prompt_with_gemini(
    prompt: str,
    story_context: str,
    cast_context: dict,
    provider: str = PROMPT_PROVIDER,
    gemini_model: str = GEMINI_MODEL_NAME,
    ollama_url: str = OLLAMA_URL,
    ollama_model: str = OLLAMA_MODEL,
) -> str:
    """Expands a raw storyboard beat into an ungraded 4K 8s raw camera-plate prompt.

    Loads external system ('gemini_prompt_config.txt') and user
    ('gemini_user_prompt_template.txt') prompt templates dynamically on every call
    with zero embedded prompt strings, routing either to Vertex AI Gemini
    (default: 'gemini-4-neon') or a local Ollama endpoint (default: 'gemma4:26b').

    Args:
        prompt (str): Raw storyboard beat containing `{CHARACTER_DESC}` tokens.
        story_context (str): Full storyboard narrative context.
        cast_context (dict): Mapping of character placeholder keys to physical descriptions.
        provider (str): Prompt-steering backend ('gemini' or 'ollama').
        gemini_model (str): Vertex AI Gemini GA model ID.
        ollama_url (str): Base URL for local Ollama server.
        ollama_model (str): Model tag on local Ollama server.

    Returns:
        str: Rewritten Veo raw-plate prompt preserving `{CHARACTER_DESC}` tokens.

    Raises:
        FileNotFoundError: If required external `.txt` prompt templates are missing.
    """
    system_instruction = _load_external_prompt_template(
        "gemini_prompt_config.txt", "VEO_SYSTEM_PROMPT_FILE"
    )
    user_template = _load_external_prompt_template(
        "gemini_user_prompt_template.txt", "VEO_USER_PROMPT_FILE"
    )

    cast_blocks = []
    injected_prompt = prompt
    for char_key, char_description in cast_context.items():
        placeholder = f"{{{char_key}}}"
        cast_blocks.append(f"[CHARACTER: {placeholder} - {char_description}]")
        if placeholder in injected_prompt:
            injected_desc = f"[CHARACTER: {placeholder} - {char_description}]"
            injected_prompt = injected_prompt.replace(placeholder, injected_desc)

    user_message = (
        user_template
        .replace("<<STORY_CONTEXT>>", story_context)
        .replace("<<CAST_CONTEXT>>", "\n".join(cast_blocks))
        .replace("<<SCENE_PROMPT>>", injected_prompt)
    )

    if provider.lower() == "ollama":
        print(f"    - Improving prompt via Local Ollama ('{ollama_model}' @ {ollama_url})...")
        try:
            chat_url = f"{ollama_url.rstrip('/')}/api/chat"
            resp = requests.post(
                chat_url,
                json={
                    "model": ollama_model,
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": user_message},
                    ],
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0.7, "repeat_penalty": 1.15},
                },
                timeout=180,
            )
            resp.raise_for_status()
            improved_prompt = str(resp.json().get("message", {}).get("content", "")).strip()
            improved_prompt = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", improved_prompt).strip().strip('"')
            if improved_prompt:
                print(f"    - ✨ Improved Prompt: {improved_prompt[:100]}...")
                return improved_prompt
        except Exception as e:
            print(f"    - ⚠️ Local Ollama prompt improvement failed: {e}. Falling back to original prompt.")
            return prompt

    print(f"    - Improving prompt with Vertex AI Gemini ('{gemini_model}' @ location='{GEMINI_LOCATION}')...")
    try:
        client = genai.Client(vertexai=True, project=PROJECT_ID, location=GEMINI_LOCATION)
        for attempt in range(4):
            try:
                response = client.models.generate_content(
                    model=gemini_model,
                    contents=user_message,
                    config={
                        "temperature": 0.7,
                        "system_instruction": system_instruction,
                    },
                )
                improved_prompt = str(response.text).strip()
                improved_prompt = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", improved_prompt).strip().strip('"')
                print(f"    - ✨ Improved Prompt: {improved_prompt[:100]}...")
                return improved_prompt
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    print(f"    - ⏳ Gemini rate limit reached (Attempt {attempt+1}/4). Retrying in 10 seconds...")
                    time.sleep(10)
                else:
                    raise e

        print("    - ⚠️ Prompt improvement failed after retries due to rate limits. Falling back to original prompt.")
        return prompt
    except Exception as e:
        print(f"    - ⚠️ Prompt improvement failed: {e}. Falling back to original prompt.")
        return prompt


def generate_scene_filename(
    storyboard_line: str,
    scene_index: int,
    characters: dict,
    prefix: str = FILENAME_PREFIX,
    provider: str = PROMPT_PROVIDER,
    gemini_model: str = GEMINI_MODEL_NAME,
    ollama_url: str = OLLAMA_URL,
    ollama_model: str = OLLAMA_MODEL,
) -> str:
    """Generates a deterministic DaVinci Resolve clip filename via external prompt template.

    Args:
        storyboard_line (str): Raw storyboard line.
        scene_index (int): 1-based scene index.
        characters (dict): Cast dictionary.
        prefix (str): Clip prefix (default 'FMP').
        provider (str): 'gemini' or 'ollama'.
        gemini_model (str): Vertex AI Gemini model ID.
        ollama_url (str): Local Ollama server URL.
        ollama_model (str): Local Ollama model tag.

    Returns:
        str | None: Generated '.mp4' filename or None on API failure.

    Raises:
        FileNotFoundError: If 'gemini_filename_prompt_template.txt' is missing.
    """
    fn_template = _load_external_prompt_template(
        "gemini_filename_prompt_template.txt", "VEO_FILENAME_PROMPT_FILE"
    )
    character_keys_str = ", ".join(characters.keys())
    system_prompt = (
        fn_template
        .replace("<<PREFIX>>", prefix)
        .replace("<<CHARACTER_KEYS>>", character_keys_str)
    )
    scene_num_padded = str(scene_index * 10).zfill(3)
    user_prompt = f"Index: {scene_num_padded} | Line: '{storyboard_line}'"

    print("    - Classifying scene for filename generation...")
    try:
        if provider.lower() == "ollama":
            resp = requests.post(
                f"{ollama_url.rstrip('/')}/api/chat",
                json={
                    "model": ollama_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0.1, "repeat_penalty": 1.15},
                },
                timeout=60,
            )
            resp.raise_for_status()
            raw_text = str(resp.json().get("message", {}).get("content", "")).strip()
        else:
            time.sleep(2)
            client = genai.Client(vertexai=True, project=PROJECT_ID, location=GEMINI_LOCATION)
            response = client.models.generate_content(
                model=gemini_model,
                contents=user_prompt,
                config={"temperature": 0.1, "system_instruction": system_prompt},
            )
            raw_text = str(response.text).strip()

        filename = raw_text.splitlines()[0].strip().strip("`\"'").replace(" ", "_")
        if not filename.lower().endswith(".mp4"):
            filename += ".mp4"

        expected_prefix = f"{prefix}_{scene_num_padded}_"
        if not filename.startswith(expected_prefix):
            if filename.startswith(f"{prefix}_"):
                parts = filename.split("_", 2)
                if len(parts) >= 3:
                    filename = expected_prefix + parts[2]
                else:
                    filename = expected_prefix + filename[len(prefix) + 1:]
            else:
                filename = expected_prefix + filename

        print(f"    - ✅ AI-generated filename: {filename}")
        return filename
    except Exception as e:
        print(f"    - ⚠️ AI filename generation failed: {e}. Falling back to slug.")
        return None

def generate_qr_code(url: str, output_path: str, box_size: int = 10, border: int = 4):
    """Generates a QR code image for a given URL and saves it to a file.

    Args:
        url (str): The URL to encode in the QR code.
        output_path (str): The full path where the QR code image will be saved.
        box_size (int): The size of each box (pixel) in the QR code.
        border (int): The thickness of the border around the QR code.

    Returns:
        None
    """
    qr = qrcode.QRCode(
        version=1, error_correction=qrcode.constants.ERROR_CORRECT_L, box_size=box_size, border=border,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    img.save(output_path)

def get_all_scenes(cast_file, storyboard_file, global_cli_ref_image) -> tuple[list, dict]:
    """Loads and processes cast and storyboard files to return a flat list of scenes.

    This function orchestrates the loading of cast and storyboard data and then
    determines the "effective" reference image for each scene based on a
    hierarchy: an image specified on the scene line itself takes highest
    precedence, followed by the global reference image passed via the command line.

    Args:
        cast_file (str): Path to the cast markdown file.
        storyboard_file (str): Path to the storyboard markdown file.
        global_cli_ref_image (str | None): Path to the global reference image from CLI, if any.

    Returns:
        tuple[list, dict]: A tuple containing:
            - A flattened list of scene dictionaries, ready for generation.
            - The loaded characters dictionary.
    """
    characters = load_cast(cast_file)
    if not characters:
        print("⚠️ No characters loaded. Character placeholders will not be substituted.")

    scene_groups = load_storyboard(storyboard_file, characters)

    all_scenes = []
    counter = 1
    for group in scene_groups:
        for scene_data in group:
            # Extract character images but DO NOT substitute descriptions yet
            # We want to send the clean, short prompt to Gemini so it doesn't get confused
            final_prompt = scene_data["prompt"]

            # Support section-level cast_file override (ported from dev pipeline)
            scene_cast_file = scene_data.get("cast_file")
            if scene_cast_file:
                if not os.path.isabs(scene_cast_file):
                    scene_cast_file = os.path.normpath(
                        os.path.join(os.path.dirname(storyboard_file), scene_cast_file)
                    )
                scene_characters = load_cast(scene_cast_file)
            else:
                scene_characters = characters

            # Map of char_key -> list of its images
            char_images_by_key = {}
            for char_key, char_info in scene_characters.items():
                placeholder = f"{{{char_key}}}"
                if placeholder in final_prompt:
                    if char_info["image_paths"]:
                        char_images_by_key[char_key] = char_info["image_paths"]

            qr_code_image_path = None
            # Look for "qr code for https://..." in the prompt
            qr_match = re.search(r'qr code for (https?://[^\s]+)', final_prompt, re.IGNORECASE)
            if qr_match:
                qr_url = qr_match.group(1)
                qr_code_filename = f"qr_scene_{counter}.png"
                qr_code_output_dir = os.path.join(os.path.dirname(storyboard_file), "qr_codes") # Save QR codes next to storyboard
                os.makedirs(qr_code_output_dir, exist_ok=True)
                qr_code_image_path = os.path.join(qr_code_output_dir, qr_code_filename)
                
                try:
                    generate_qr_code(qr_url, qr_code_image_path)
                    print(f"  - Generated QR code for '{qr_url}' at '{qr_code_image_path}'")
                    final_prompt = final_prompt.replace(qr_match.group(0), "").strip() # Remove QR instruction from prompt
                except Exception as e:
                    print(f"  - ❌ Error generating QR code for '{qr_url}': {e}")
                    qr_code_image_path = None # Don't use if generation failed

            all_scenes.append({
                "id": str(counter), 
                "prompt": final_prompt,
                "storyboard_images": scene_data.get("images", []), # List of images from storyboard line
                "char_images_by_key": char_images_by_key,         # Grouped images for fair selection
                "raw_line": scene_data.get("raw_line", ""),        # Pass raw line for filename generation
                "negative_prompt": scene_data.get("negative_prompt"),
                "resolved_characters": scene_characters,
                "storyboard_dir": os.path.dirname(os.path.abspath(storyboard_file)),
            })
            if qr_code_image_path: all_scenes[-1]["qr_code_image"] = qr_code_image_path # Add QR image to scene data
            counter += 1

    # Determine the list of effective reference images for each scene
    for scene in all_scenes:
        effective_images = []

        # 1. Storyboard line images (highest precedence for explicit scene location/backdrop)
        if scene["storyboard_images"]:
            effective_images.extend(scene["storyboard_images"])

        # 2. QR Code image (if generated)
        if scene.get("qr_code_image"):
            effective_images.append(scene["qr_code_image"])

        # 3. Character images (FAIR SELECTION in storyboard appearance order)
        if scene["char_images_by_key"]:
            char_keys = sorted(
                scene["char_images_by_key"].keys(),
                key=lambda k: scene["prompt"].find(f"{{{k}}}") if f"{{{k}}}" in scene["prompt"] else 999999,
            )

            # First pass: one image from each character in order of appearance
            for key in char_keys:
                if scene["char_images_by_key"][key]:
                    effective_images.append(scene["char_images_by_key"][key][0])

            # Second pass: fill remaining slots (up to Veo 3.1's 3-image limit)
            if len(effective_images) < 3:
                for key in char_keys:
                    for extra_img in scene["char_images_by_key"][key][1:]:
                        if extra_img not in effective_images:
                            effective_images.append(extra_img)
                        if len(effective_images) >= 3:
                            break
                    if len(effective_images) >= 3:
                        break
            
        # 3. Global CLI reference image (lowest precedence)
        if not effective_images and global_cli_ref_image:
            effective_images.append(global_cli_ref_image)

        # Remove duplicates while preserving order
        seen = set()
        unique_images = []
        for img in effective_images:
            if img.lower() not in seen:
                unique_images.append(img)
                seen.add(img.lower())
        
        # Handle explicit 'none'
        if any(img.lower() in ['none', 'clear', 'null'] for img in unique_images):
            unique_images = []
            
        # Limit to 3 images (API limit for Veo 3.1)
        scene["effective_images"] = unique_images[:3]
    
    return all_scenes, characters

def upload_to_gcs_and_get_uri(local_path: str, gcs_bucket_name: str, destination_folder: str = "reference_images", blob_filename: str = None) -> str:
    """Uploads a local file to GCS if it doesn't already exist and returns its GCS URI.

    Args:
        local_path (str): The path to the local file to upload.
        gcs_bucket_name (str): The name of the target GCS bucket.
        destination_folder (str): The subfolder within the bucket to upload to.
        blob_filename (str | None): Optional target filename in GCS (defaults to basename of local_path).

    Returns:
        str: The `gs://` URI of the file in GCS.
    """
    try:
        storage_client = storage.Client(project=PROJECT_ID)
        bucket = storage_client.bucket(gcs_bucket_name)
        
        filename = blob_filename or os.path.basename(local_path)
        destination_blob_name = f"{destination_folder}/{filename}"
        blob = bucket.blob(destination_blob_name)

        if not blob.exists():
            print(f"      - Uploading '{filename}' to GCS bucket '{gcs_bucket_name}'...")
            
            # Explicitly set the content type during upload. The Veo API backend requires
            # this metadata to be set on the GCS object when using a gs:// URI.
            # This directly fixes the 'image mime type is empty' error for local files.
            mime_type, _ = mimetypes.guess_type(local_path)
            if not mime_type:
                mime_type = "image/jpeg" # A safe fallback for image files
                print(f"      - ⚠️  Could not guess mime type for '{filename}'. Using default '{mime_type}'.")

            blob.upload_from_filename(local_path, content_type=mime_type)
            print(f"      - ✅ Upload complete.")
        return f"gs://{gcs_bucket_name}/{destination_blob_name}"
    except Exception as e:
        print(f"      - ❌ Failed to upload '{os.path.basename(local_path)}' to GCS. Hint: Ensure you have 'Storage Object Creator' permissions on the bucket.")
        raise e

def resolve_local_path(path_str: str, base_dir: str = None) -> str:
    """Resolves relative image paths and cross-platform Windows/WSL drive mounts dynamically.

    Args:
        path_str (str): Raw image path from `cast.md` or `storyboard.md`.
        base_dir (str | None): Optional base directory (e.g., storyboard directory) for relative paths.

    Returns:
        str: Normalized local filesystem path.
    """
    if not path_str:
        return path_str
    normalized = path_str.replace("\\", "/")
    if os.name == "nt":
        wsl_match = re.match(r"^/mnt/([a-zA-Z])/(.*)$", normalized)
        if wsl_match:
            drive, rest = wsl_match.group(1).upper(), wsl_match.group(2)
            return os.path.normpath(f"{drive}:/{rest}")
    else:
        win_match = re.match(r"^([a-zA-Z]):/(.*)$", normalized)
        if win_match:
            drive, rest = win_match.group(1).lower(), win_match.group(2)
            wsl_candidate = f"/mnt/{drive}/{rest}"
            if os.path.exists(wsl_candidate):
                return wsl_candidate

    if not os.path.isabs(path_str) and not re.match(r"^[a-zA-Z]:", normalized):
        anchor = base_dir or os.getcwd()
        candidate = os.path.normpath(os.path.join(anchor, path_str))
        if os.path.exists(candidate):
            return candidate
    return os.path.normpath(path_str)


def _prepare_image_for_api(img_path: str, gcs_bucket_name: str) -> types.Image:
    """Prepares a single image (local or URL) for the Veo API.

    This helper function encapsulates the logic for handling different image sources:
    - GCS URLs are converted to gs:// URIs.
    - Google Photos URLs are fetched using an authenticated session.
    - Other public URLs are fetched with a standard request.
    - Local file paths are uploaded to GCS and referenced via gs:// URI.

    Args:
        img_path (str): The path or URL of the image.
        gcs_bucket_name (str): The name of the GCS bucket for uploads.

    Returns:
        types.Image: An Image object configured for the API.
    """
    print(f"    - ✅ Preparing reference image: {os.path.basename(img_path)}...")
    parsed_url = urlparse(img_path)
    is_url = all([parsed_url.scheme, parsed_url.netloc])

    if is_url:
        if "storage.googleapis.com" in parsed_url.netloc:
            gcs_uri = img_path.replace("https://storage.googleapis.com/", "gs://")
            print(f"      - Using direct GCS URI: {gcs_uri}")
            return types.Image(gcs_uri=gcs_uri)
        else:
            # Reverted to a simple, unauthenticated request for all non-GCS URLs.
            print(f"      - Fetching image from public URL: {img_path}")
            response = requests.get(img_path)
            response.raise_for_status()
            content_type = response.headers.get('Content-Type', '').lower()
            if "image" not in content_type:
                raise ValueError(f"URL did not point to a direct image. Content-Type was '{content_type}'. Please use a direct link to a JPG/PNG file.")
            return types.Image(image_bytes=response.content, mime_type=content_type)
    else:
        img_path = resolve_local_path(img_path)
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Reference image not found at: {img_path}")

        print(f"      - Resizing local image '{os.path.basename(img_path)}' to 1280x720...")
        
        # Create a thread-safe unique temporary file path for the resized image while keeping
        # a deterministic GCS destination filename ('{base}_resized_720p.jpg').
        import uuid
        temp_dir = tempfile.gettempdir()
        base, _ = os.path.splitext(os.path.basename(img_path))
        resized_filename = f"{base}_resized_720p.jpg"
        temp_resized_path = os.path.join(temp_dir, f"{base}_{uuid.uuid4().hex[:8]}_resized_720p.jpg")

        with Image.open(img_path) as img:
            # Resize to match the 720p output resolution
            img_resized = img.resize((1280, 720), Image.Resampling.LANCZOS)
            
            # Convert to RGB if it has an alpha channel (e.g. PNG) before saving as JPEG
            if img_resized.mode in ("RGBA", "P"):
                img_resized = img_resized.convert("RGB")
            
            img_resized.save(temp_resized_path, "JPEG", quality=95)

        try:
            # Upload the resized temporary file under deterministic GCS blob name '..._resized_720p.jpg'
            gcs_uri = upload_to_gcs_and_get_uri(
                temp_resized_path, gcs_bucket_name, blob_filename=resized_filename
            )
            
            # The API needs the mime type even with a GCS URI. Since we saved as JPEG, we know the type.
            return types.Image(gcs_uri=gcs_uri, mime_type="image/jpeg")
        finally:
            # Clean up the temporary file
            if os.path.exists(temp_resized_path):
                os.remove(temp_resized_path)

def generate_scene_with_veo(prompt: str, duration_seconds: int = 8, reference_image_paths: list = None, generate_audio: bool = False, negative_prompt: str = None) -> bytes:
    """Generates a single video scene using the Veo model on Vertex AI.

    This function handles the entire lifecycle of a single video generation request:
    1. Initializes the Vertex AI client.
    2. Constructs the API request with prompt, config, and optional reference image.
    3. Includes a retry mechanism for the initial API call to handle transient network issues.
    4. Polls the long-running operation until the video is complete.
    5. Handles API errors, including specific feedback for permission issues.
    6. Downloads the final video from the GCS bucket and returns it as bytes.

    Args:
        prompt (str): The text prompt for the video generation.
        duration_seconds (int): The desired duration of the video in seconds.
        reference_image_paths (list | None): A list of file paths to optional reference images.
        generate_audio (bool): Whether to generate audio for the video.

    Returns:
        bytes: The raw bytes of the generated MP4 video file.
    """
    if not PROJECT_ID or not GCS_BUCKET_URI:
        raise ValueError("Missing configuration. Ensure GOOGLE_CLOUD_PROJECT and GCS_BUCKET_URI are set.")

    print(f"    - Initializing Gemini client for Vertex AI...")
    client = genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location=LOCATION
    )

    generation_kwargs = {
        "model": VEO_MODEL_NAME,
        "prompt": prompt,
    }

    print("    - Configuring video generation request...")
    print(f"      - Duration: {duration_seconds}s")
    
    default_negative_prompt = (
        "montage, split screen, glitch, transition, cuts, internal cuts, cross-fades, dissolves, "
        "morphing, scene changes, fade to black, duplicate people, twins, cloned characters, "
        "oversized ears, giant ears, protruding ears, artifacts on frame edge, border, warping, "
        "low fidelity, blurry, text, watermark, animation, cartoon, drawing, illustration, anime"
    )
    final_negative_prompt = negative_prompt if negative_prompt is not None else default_negative_prompt

    # These are the ONLY supported configuration keys for Veo 3.1 in the current SDK
    config = types.GenerateVideosConfig(
        duration_seconds=duration_seconds,
        aspect_ratio="16:9",
        resolution="720p",
        generate_audio=generate_audio,
        output_gcs_uri=GCS_BUCKET_URI,
        number_of_videos=1,
        # THE 'RESTRICTION' LEVERS:
        person_generation="allow_adult",
        # Strict negative prompt to prevent internal edits and character cloning
        negative_prompt=final_negative_prompt,
    )
    generation_kwargs["config"] = config

    # Handle multiple reference images if provided
    if reference_image_paths:
        # Parse bucket name from URI, removing 'gs://' and any subfolders
        gcs_bucket_name = GCS_BUCKET_URI.replace("gs://", "").split('/')[0]
        ref_images_config = []

        for img_path in reference_image_paths:
            try:
                image_for_api = _prepare_image_for_api(img_path, gcs_bucket_name)
                ref_images_config.append(types.VideoGenerationReferenceImage(image=image_for_api, reference_type="asset"))
            except Exception as e:
                # If any image fails to prepare, print a warning but continue generating without it.
                print(f"      - ⚠️  WARNING: Failed to prepare image '{img_path}': {e}. Generating without this image.")
                
        if ref_images_config:
            config.reference_images = ref_images_config

    print("\n" + "="*80)
    print("🚀 SENDING PROMPT TO VEO API (UNTRUNCATED):")
    print("-" * 80)
    print(prompt)
    print("=" * 80 + "\n")
    
    # 1. Start the operation
    operation = None
    for attempt in range(3):
        try:
            operation = client.models.generate_videos(**generation_kwargs)
            break
        except Exception as e:
            print(f"\n❌ API Call Failed (Attempt {attempt+1}/3): {e}")
            if "403" in str(e):
                 print("\n⚠️  Permission Error: Run 'gcloud auth application-default login' in your terminal.")
                 raise e
            if attempt < 2:
                print("    🔄 Connection issue. Retrying in 5 seconds...")
                time.sleep(5)
            else:
                raise e
    
    print("    - Operation started. Waiting for video generation (this will take ~60-90 seconds)...")

    # 2. Polling loop
    while not operation.done:
        time.sleep(10)
        print("      ...still generating...")
        # Reverting to the simpler polling logic from the reference code to address the silent exit.
        operation = client.operations.get(operation)

    print("    - Video generation call complete.")

    # --- Handle Error as Dictionary or Object ---
    if operation.error:
        print(f"\n❌ VIDEO GENERATION FAILED.")
        
        # Helper to safely get data whether it's a dict or an object
        err = operation.error
        if isinstance(err, dict):
            code = err.get('code', 'Unknown')
            message = err.get('message', 'Unknown')
        else:
            code = getattr(err, 'code', 'Unknown')
            message = getattr(err, 'message', 'Unknown')
            
        print(f"   Error Code: {code}")
        print(f"   Error Message: {message}")
        raise RuntimeError(f"Vertex AI Error: {message}")

    # Retrieve the GCS URI from the result
    if operation.result and hasattr(operation.result, 'generated_videos') and operation.result.generated_videos:
         gcs_uri = operation.result.generated_videos[0].video.uri
    else:
        # If we get here, it's a very strange edge case (no error, but no result)
        print(f"⚠️  No video returned. The prompt likely triggered the 'Dangerous Content' safety filter, which cannot be disabled via the SDK currently.\nDEBUG DUMP: {operation}")
        raise RuntimeError("Video generation completed but returned no content (likely blocked).")

    print(f"    - Video generated at: {gcs_uri}")
    print("    - Downloading video from Cloud Storage via GCS SDK...")

    parsed_gcs = urlparse(gcs_uri)
    if parsed_gcs.scheme == "gs" and parsed_gcs.netloc:
        storage_client = storage.Client(project=PROJECT_ID)
        bucket = storage_client.bucket(parsed_gcs.netloc)
        blob = bucket.blob(parsed_gcs.path.lstrip("/"))
        final_bytes = blob.download_as_bytes()
        return final_bytes

    # Fallback to gcloud CLI only for non-standard URIs
    gcloud_exec = shutil.which("gcloud") or "gcloud"
    import uuid
    local_filename = f"temp_download_{uuid.uuid4().hex}.mp4"
    try:
        subprocess.run(
            [gcloud_exec, "storage", "cp", gcs_uri, local_filename],
            check=True,
            shell=True if os.name == "nt" else False,
        )
        with open(local_filename, "rb") as f:
            return f.read()
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to download file from GCS: {e}")
    finally:
        if os.path.exists(local_filename):
            try:
                os.remove(local_filename)
            except OSError:
                pass

def test_gemini_connection():
    """Tests the connection to the Gemini API and exits on failure."""
    print(f"Testing Gemini API connection ('{GEMINI_MODEL_NAME}' @ location='{GEMINI_LOCATION}')...")
    try:
        client = genai.Client(vertexai=True, project=PROJECT_ID, location=GEMINI_LOCATION)
        response = client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents="test",
            config={'max_output_tokens': 1}
        )
        if response:
            print("✅ Gemini API connection successful.")
    except Exception as e:
        print(f"❌ Gemini connection failure: {e}")
        sys.exit(1)

def main():
    """Main entry point for the script.

    Handles command-line argument parsing, determines which scenes to process
    (all, a single one, or list), and then iterates through the generation
    loop. It manages dynamic reloading of storyboards, robust file existence
    checks, AI-based filename generation, and final summary reporting.

    Args:
        None (Parses command-line arguments from sys.argv).

    Returns:
        None
    """
    # --- 1. Argument Parsing ---
    global VEO_MODEL_NAME, GEMINI_MODEL_NAME, GEMINI_LOCATION
    parser = argparse.ArgumentParser(description="Generate Veo 3.1 video scenes (v4.1 - Causal Lexical Steering).")
    parser.add_argument("--scene-number", type=str, help="The specific scene number to generate (optional).")
    parser.add_argument("--run-all", action="store_true", help="Run all scenes sequentially.")
    parser.add_argument("--list-scenes", action="store_true", help="List all scenes and exit.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing video files.")
    parser.add_argument("--generate-audio", action="store_true", help="Enable audio generation.")
    parser.add_argument("--duration", type=int, default=8, help="Duration of the generated video in seconds.")
    parser.add_argument("--resolution", type=str, default="720p", help="Resolution (ignored, always 720p).")
    parser.add_argument("--reference-image", type=str, help="Path to a reference image to use for the generation.")
    parser.add_argument("--storyboard", type=str, default=STORYBOARD_FILE, help="Path to the storyboard markdown file.")
    parser.add_argument("--cast", type=str, default=CAST_FILE, help="Path to the cast markdown file.")
    parser.add_argument("--output-dir", type=str, default=os.environ.get("OUTPUT_DIR", "rendered_clips"), help="Directory to save the rendered video clips (defaults to OUTPUT_DIR env var or 'rendered_clips').")
    parser.add_argument("--veo-model", type=str, default=VEO_MODEL_NAME, help="Vertex AI Veo 3.1 GA model ID (e.g., veo-3.1-fast-generate-001, veo-3.1-generate-001, veo-3.1-lite-generate-001).")
    parser.add_argument("--gemini-model", type=str, default=GEMINI_MODEL_NAME, help="Vertex AI Gemini GA model ID (default: gemini-4-neon).")
    parser.add_argument("--gemini-location", type=str, default=GEMINI_LOCATION, help="Vertex AI endpoint location for Gemini prompt steering (default: global).")
    parser.add_argument("--prompt-provider", type=str, choices=["gemini", "ollama"], default=PROMPT_PROVIDER, help="Prompt-steering LLM backend ('gemini' or local 'ollama').")
    parser.add_argument("--ollama-url", type=str, default=OLLAMA_URL, help="Local Ollama base URL when --prompt-provider=ollama (default: http://localhost:11434).")
    parser.add_argument("--ollama-model", type=str, default=OLLAMA_MODEL, help="Local Ollama model tag when --prompt-provider=ollama (default: gemma4:26b).")
    parser.add_argument("--filename-prefix", "--prefix", dest="filename_prefix", type=str, default=FILENAME_PREFIX, help="DaVinci Resolve clip filename prefix (default: PROJECT_PREFIX / FILENAME_PREFIX or 'FMP').")
    args = parser.parse_args()

    VEO_MODEL_NAME = args.veo_model
    GEMINI_MODEL_NAME = args.gemini_model
    GEMINI_LOCATION = args.gemini_location

    if not args.list_scenes and args.prompt_provider == "gemini":
        test_gemini_connection()

    # Read the full storyboard context for the Gemini Predictive Model
    full_story_context = ""
    if os.path.exists(args.storyboard):
        try:
            full_story_context = "".join(_load_text_file_robustly(args.storyboard))
        except Exception as e:
            print(f"⚠️ Error reading full story context: {e}")
            
    full_cast_context = ""
    if os.path.exists(args.cast):
        try:
            full_cast_context = "".join(_load_text_file_robustly(args.cast))
        except Exception as e:
            print(f"⚠️ Error reading full cast context: {e}")

    # --- 2. Scene Discovery and Scoping ---
    # Ensure cast and storyboard paths are absolute for robustness in the loop
    args.cast = os.path.abspath(args.cast)
    args.storyboard = os.path.abspath(args.storyboard)
    print(f"    - Using absolute cast path: {args.cast}")
    print(f"    - Using absolute storyboard path: {args.storyboard}")

    # Load cast and scenes ONCE at the start. This prevents redundant file loading in the loop.
    all_scenes, characters = get_all_scenes(args.cast, args.storyboard, args.reference_image)

    # Determine which scenes to run
    # This block handles the different run modes: --list-scenes, --run-all, or --scene-number.
    scenes_to_run = []
    if args.list_scenes: # This path is for listing only, not for actual generation
        print(f"--- Scene List ({len(all_scenes)} total) ---")
        for scene in all_scenes:
            img_info = f" [Refs: {', '.join(scene['effective_images'])}]" if scene['effective_images'] else ""
            print(f"Scene {scene['id']}: {scene['prompt']}{img_info}")
        return
    elif args.run_all:
        scenes_to_run = all_scenes
    elif args.scene_number:
        # Find the specific scene
        found = next((s for s in all_scenes if s["id"] == args.scene_number), None)
        if found:
            scenes_to_run = [found]
        else:
            print(f"❌ Error: Scene number '{args.scene_number}' not found. Valid numbers are 1 to {len(all_scenes)}.")
            return
    else:
        print("❌ Error: You must specify --scene-number <N>, --run-all, or --list-scenes")
        return

    # Use the output directory from arguments and create it if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)

    # --- 3. Main Generation Loop ---
    # We maintain a robust loop that iterates through scene IDs, but we dynamically reload the files 
    # and find the target scene_data inside the loop so live edits to story.md and cast.md take effect immediately.
    
    scene_ids_to_run = [s["id"] for s in scenes_to_run]
    print(f"--- Processing {len(scene_ids_to_run)} scenes ---")
    
    # Initialize lists for tracking the outcome of the run for the final summary.
    successful_scenes = []
    skipped_scenes = []
    failed_file_not_found = []
    failed_safety_filter = []
    failed_other = []

    try:
        for scene_id in scene_ids_to_run:
            print(f"\n--- Processing Scene {scene_id} ---")
            
            # --- DYNAMIC RELOAD ---
            # Reload everything here so live edits are caught!
            live_all_scenes, live_characters = get_all_scenes(args.cast, args.storyboard, args.reference_image)
            
            # Find the specific scene_data for this ID from the newly loaded list
            scene_data_matches = [s for s in live_all_scenes if str(s["id"]) == str(scene_id)]
            
            if not scene_data_matches:
                print(f"⚠️ Scene {scene_id} was removed from the storyboard. Skipping.")
                continue
                
            scene_data = scene_data_matches[0]
            
            # Reload context strings for Gemini
            full_story_context = ""
            if os.path.exists(args.storyboard):
                full_story_context = "".join(_load_text_file_robustly(args.storyboard))
            
            # Use scene-scoped resolved_characters (supports section-level cast_file: overrides)
            scene_characters = scene_data.get("resolved_characters", live_characters)
            cast_context = {k: v["description"] for k, v in scene_characters.items()}

            # --- b. Robust File Existence Check ---
            # Checks for existing files using a pattern to avoid re-rendering if the AI name changes slightly.
            if not args.overwrite:
                scene_num_padded = str(int(scene_id) * 10).zfill(3)
                
                # Check for new AI-named files using a pattern
                ai_pattern = os.path.join(args.output_dir, f"{args.filename_prefix}_{scene_num_padded}_*.mp4")
                existing_ai_files = glob.glob(ai_pattern)

                # Check for old slug-based files
                slug = create_prompt_slug(scene_data["prompt"])
                slug_filename = os.path.join(args.output_dir, f"scene_{scene_id}_{slug}.mp4")
                
                all_existing = existing_ai_files
                if os.path.exists(slug_filename):
                    all_existing.append(slug_filename)

                if all_existing:
                    existing_file_basename = os.path.basename(all_existing[0])
                    print(f"\n✅ File '{existing_file_basename}' already exists for Scene {scene_id}. Skipping generation.")
                    skipped_scenes.append(scene_id)
                    continue
            
            # --- c. Filename Generation (only if not skipping) ---
            # Calls the AI to generate a professional filename, with a fallback to a simple slug.
            prompt = scene_data["prompt"]
            ref_images = scene_data["effective_images"]
            raw_line = scene_data["raw_line"]

            ai_filename = generate_scene_filename(
                raw_line,
                int(scene_id),
                scene_characters,
                prefix=args.filename_prefix,
                provider=args.prompt_provider,
                gemini_model=args.gemini_model,
                ollama_url=args.ollama_url,
                ollama_model=args.ollama_model,
            )
            
            if ai_filename:
                output_filename = os.path.join(args.output_dir, ai_filename)
            else:
                slug = create_prompt_slug(prompt)
                output_filename = os.path.join(args.output_dir, f"scene_{scene_id}_{slug}.mp4")
                print(f"    - Fallback slug filename: {os.path.basename(output_filename)}")
                
            print(f"\n🎬 Generating Scene {scene_id}...")
            print(f"    - Original Prompt: \"{prompt}\"")
            prompt = improve_prompt_with_gemini(
                prompt,
                full_story_context,
                cast_context,
                provider=args.prompt_provider,
                gemini_model=args.gemini_model,
                ollama_url=args.ollama_url,
                ollama_model=args.ollama_model,
            )
            
            # Post-LLM placeholder replacement (single full expansion + definite back-references
            # on any 2nd+ mention so Veo never spawns cloned duplicate characters):
            prompt = expand_character_placeholders_once(prompt, scene_characters)

            if ref_images:
                print(f"    - Reference Images: {', '.join([os.path.basename(img) for img in ref_images])}")
            print(f"    - Output file: {output_filename}")

            # --- d. Video Generation and Error Handling ---
            video_bytes = None
            try:
                video_bytes = generate_scene_with_veo(
                    prompt,
                    duration_seconds=args.duration,
                    reference_image_paths=ref_images,
                    generate_audio=args.generate_audio,
                    negative_prompt=scene_data.get("negative_prompt"),
                )
            except RuntimeError as e:
                # Gracefully handle safety filter blocks without crashing the whole script.
                if "blocked" in str(e).lower() or "dangerous content" in str(e).lower() or "sensitive words" in str(e).lower():
                    print(f"\n⚠️  WARNING: Scene {scene_id} was blocked by safety filters. Skipping.")
                    failed_safety_filter.append(scene_id)
                    continue
                else:
                    # For other runtime errors, exit as before
                    print(f"\n❌ An unrecoverable error occurred during generation for Scene {scene_id}:")
                    print(e)
                    failed_other.append(scene_id)
                    continue  # Continue to the next scene instead of exiting
            # Catch auth errors from googleusercontent.com URLs as well
            except (FileNotFoundError, requests.exceptions.RequestException, google.auth.exceptions.GoogleAuthError, IOError, ValueError) as e:
                print(f"\n⚠️  WARNING: Skipping Scene {scene_id} because a reference image could not be loaded.")
                print(f"   Error: {e}")
                failed_file_not_found.append(scene_id)
                continue
            except Exception as e:
                # For any other unexpected exceptions
                print(f"\n❌ An unexpected error occurred during generation for Scene {scene_id}:")
                print(e)
                sys.exit(1)

            # --- e. Save and Cooldown ---
            print(f"    - Saving video to '{output_filename}'...")
            with open(output_filename, "wb") as f:
                f.write(video_bytes)

            successful_scenes.append(scene_id)
            print(f"✅ Scene {scene_id} generated successfully!")
            
            # Cooldown if there are more scenes to run
            if args.run_all and scene_id != scenes_to_run[-1]["id"]:
                print("    - Cooling down for 30 seconds (Press Ctrl+C to stop)...")
                try:
                    time.sleep(30)
                except KeyboardInterrupt:
                    print("\n\n⚠️  Sleep interrupted by user.")
                    break
    except KeyboardInterrupt:
        print("\n\n⚠️  Script interrupted by user (KeyboardInterrupt). Moving to summary...")
    
    # --- 4. Final Summary ---
    print("\n\n--- Run Summary ---")
    print(f"✅ Successful: {len(successful_scenes)} ({', '.join(successful_scenes)})")
    print(f"⏭️  Skipped (already existed): {len(skipped_scenes)} ({', '.join(skipped_scenes)})")
    print(f"❌ Failed (File Not Found): {len(failed_file_not_found)} ({', '.join(failed_file_not_found)})")
    print(f"❌ Failed (Safety Filter): {len(failed_safety_filter)} ({', '.join(failed_safety_filter)})")
    print(f"❌ Failed (Other Error): {len(failed_other)} ({', '.join(failed_other)})")
    print("---------------------\n")

if __name__ == "__main__":
    main()
