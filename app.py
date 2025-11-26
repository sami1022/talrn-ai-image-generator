# app.py
import os
import traceback
from flask import Flask, render_template, request, jsonify, send_from_directory
from datetime import datetime
from dotenv import load_dotenv
import threading
import time

# lightweight imports only here; heavy model is loaded lazily
load_dotenv()

MODEL_ID = os.environ.get("MODEL_ID", "runwayml/stable-diffusion-v1-5")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "generated")
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = Flask(__name__, static_folder="static", template_folder="templates")

# Lazy-loaded global generator
GEN = None
GEN_LOCK = threading.Lock()
GEN_LOADING = False

# Helper: lazy-initialize generator on demand (thread-safe)
def ensure_generator():
    global GEN, GEN_LOADING
    if GEN is not None:
        return GEN

    with GEN_LOCK:
        if GEN is not None:
            return GEN
        if GEN_LOADING:
            # another thread is loading: wait
            while GEN_LOADING and GEN is None:
                time.sleep(0.2)
            return GEN

        # mark loading
        GEN_LOADING = True
        try:
            print(f"[app] Initializing ImageGenerator with model_id={MODEL_ID} ... (this may take a few minutes)")
            # local import to avoid heavy import at module load
            from generator import ImageGenerator
            GEN = ImageGenerator(model_id=MODEL_ID)
            print("[app] ImageGenerator ready.")
            return GEN
        except Exception as e:
            print("[app] Failed to initialize ImageGenerator:", e)
            traceback.print_exc()
            raise
        finally:
            GEN_LOADING = False


# Basic allowed prompt filter (very simple; extend in utils if you want)
try:
    from utils import add_watermark, save_metadata, is_prompt_allowed, sanitize_filename
except Exception:
    # fallback stubs if utils not available
    def add_watermark(img, text="AI-generated"):
        return img

    def save_metadata(path, meta):
        try:
            import json
            with open(path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
        except Exception:
            pass

    def is_prompt_allowed(prompt: str) -> bool:
        # simple blocklist
        blocked = ["porn", "child", "nsfw", "hate"]
        return not any(b in prompt.lower() for b in blocked)

    def sanitize_filename(s: str) -> str:
        return "".join(c for c in s if c.isalnum() or c in ("-", "_")).rstrip()


@app.route("/")
def index():
    # serve the main UI (templates/index.html must exist)
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate():
    try:
        prompt = request.form.get("prompt", "").strip()
        negative_prompt = request.form.get("negative_prompt", "").strip() or None
        style = request.form.get("style", "").strip()
        num_images = int(request.form.get("num_images", 1))
        guidance_scale = float(request.form.get("guidance_scale", 7.5))
        steps = int(request.form.get("steps", 20))
        seed = request.form.get("seed", "").strip()
        filename_base = request.form.get("filename_base", "").strip()

        if not prompt:
            return jsonify({"error": "Prompt is required."}), 400

        # quick content filtering
        if not is_prompt_allowed(prompt):
            return jsonify({"error": "Prompt contains disallowed content."}), 400

        # build full prompt with optional style
        if style:
            prompt_full = f"{prompt}, {style}, highly detailed, professional"
        else:
            prompt_full = f"{prompt}, highly detailed, professional"

        # ensure generator exists (lazy init)
        try:
            gen = ensure_generator()
        except Exception as e:
            return jsonify({"error": f"Failed to initialize model: {e}"}), 500

        seed_val = int(seed) if seed else None

        # Generate images (generator may raise OOM -> handled by try/except in generator)
        images = gen.generate(
            prompt=prompt_full,
            negative_prompt=negative_prompt,
            num_images=num_images,
            guidance_scale=guidance_scale,
            seed=seed_val,
            num_inference_steps=steps
        )

        response_files = []
        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

        for idx, pil_img in enumerate(images):
            safe_base = sanitize_filename(filename_base) if filename_base else "img"
            filename = f"{safe_base}_{timestamp}_{idx}.png"
            out_path = os.path.join(OUTPUT_DIR, filename)

            try:
                watermarked = add_watermark(pil_img, text="AI-generated")
            except Exception as e:
                print("[app] watermark failed:", e)
                watermarked = pil_img

            watermarked.save(out_path)

            meta = {
                "prompt": prompt_full,
                "negative_prompt": negative_prompt,
                "style": style,
                "guidance_scale": guidance_scale,
                "seed": getattr(gen, "last_seed", None),
                "timestamp": timestamp,
                "filename": out_path,
                "steps": steps
            }
            save_metadata(out_path.replace(".png", ".json"), meta)
            response_files.append(f"/{OUTPUT_DIR}/{filename}")

        return jsonify({"files": response_files})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/generated/<path:filename>")
def serve_generated(filename):
    # serve generated images
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=False)


if __name__ == "__main__":
    print("[app.py] STARTUP — launching Flask (development mode).")
    # debug True for dev only
    app.run(host="0.0.0.0", port=5000, debug=True)
