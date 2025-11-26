
import os
import random
import gc
from typing import List, Optional
from PIL import Image

import torch
from diffusers import StableDiffusionPipeline

class ImageGenerator:
    def __init__(self, model_id: str = "runwayml/stable-diffusion-v1-5"):
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[ImageGenerator] Loading model {model_id} to device={self.device} ...")

        # Use float16 on CUDA for memory savings; float32 on CPU
        torch_dtype = torch.float16 if self.device == "cuda" else torch.float32

        hf_token = os.environ.get("HUGGINGFACE_TOKEN", None)
        use_auth = True if hf_token else None

        # load pipeline (defer heavy ops into try/except)
        try:
            # prefer safe tensors if available
            self.pipe = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                use_safetensors=True,
                use_auth_token=use_auth
            )
        except TypeError:
            # older/newer diffusers may not accept use_auth_token param
            self.pipe = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                use_safetensors=True
            )

        # Move to device (may still keep parts offloaded later)
        try:
            self.pipe = self.pipe.to(self.device)
        except Exception as e:
            print("[ImageGenerator] Warning moving pipeline to device:", e)

        # Memory-saving knobs
        try:
            self.pipe.enable_attention_slicing()
            print("[ImageGenerator] attention slicing enabled.")
        except Exception:
            pass

        try:
            # enable xformers memory-efficient attention if available
            if hasattr(self.pipe, "enable_xformers_memory_efficient_attention"):
                self.pipe.enable_xformers_memory_efficient_attention()
                print("[ImageGenerator] xformers memory-efficient attention enabled.")
        except Exception as e:
            print("[ImageGenerator] xformers enable failed:", e)

        try:
            # CPU offload reduces GPU memory usage substantially (works with newer diffusers)
            if hasattr(self.pipe, "enable_model_cpu_offload"):
                self.pipe.enable_model_cpu_offload()
                print("[ImageGenerator] model CPU offload enabled (reduces GPU memory).")
        except Exception as e:
            print("[ImageGenerator] model CPU offload failed:", e)

        # tuned defaults for speed & low VRAM
        self.default_steps = 10            # <<--- FAST default
        self.default_guidance = 7.0        # slightly lower guidance for speed + stable results
        self.default_height = 512
        self.default_width = 512
        self.max_retries = 2
        self.last_seed = None

    def _make_generator(self, seed: Optional[int]):
        # choose generator device for reproducibility
        try:
            if seed is None:
                seed = random.randint(0, 2**31 - 1)
            gen_device = "cuda" if self.device == "cuda" else "cpu"
            g = torch.Generator(device=gen_device).manual_seed(int(seed))
            self.last_seed = int(seed)
            return g
        except Exception:
            g = torch.Generator().manual_seed(int(seed))
            self.last_seed = int(seed)
            return g

    def generate(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        num_images: int = 1,
        guidance_scale: Optional[float] = None,
        seed: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        height: Optional[int] = None,
        width: Optional[int] = None
    ) -> List[Image.Image]:
        """
        Generate images from prompt. Designed to be safe for low-VRAM GPUs.
        Returns list of PIL images (length == num_images or fewer on failure).
        """
        guidance = guidance_scale if guidance_scale is not None else self.default_guidance
        steps = num_inference_steps if num_inference_steps is not None else self.default_steps
        height = height or self.default_height
        width = width or self.default_width

        results: List[Image.Image] = []

        for i in range(num_images):
            cur_seed = seed if seed is not None else random.randint(0, 2**31 - 1)
            generator = self._make_generator(cur_seed)

            attempt = 0
            while attempt <= self.max_retries:
                try:
                    # free cache before starting
                    if self.device == "cuda":
                        torch.cuda.empty_cache()

                    # Use mixed precision properly: torch.amp.autocast
                    if self.device == "cuda":
                        with torch.amp.autocast(device_type="cuda"):
                            out = self.pipe(
                                prompt=prompt,
                                negative_prompt=negative_prompt,
                                guidance_scale=guidance,
                                num_inference_steps=steps,
                                generator=generator,
                                height=height,
                                width=width
                            )
                    else:
                        out = self.pipe(
                            prompt=prompt,
                            negative_prompt=negative_prompt,
                            guidance_scale=guidance,
                            num_inference_steps=steps,
                            generator=generator,
                            height=height,
                            width=width
                        )

                    pil = out.images[0]
                    results.append(pil)
                    break  # success -> break retry loop

                except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                    # On OOM or large runtime error, try a smaller config and retry
                    attempt += 1
                    print(f"[ImageGenerator] Attempt {attempt} failed with error: {e}")
                    # aggressively reduce steps on retry to save memory/time
                    steps = max(6, int(steps * 0.6))
                    guidance = max(4.5, float(guidance) * 0.95)
                    # free memory and collect
                    try:
                        gc.collect()
                        if self.device == "cuda":
                            torch.cuda.empty_cache()
                    except Exception:
                        pass

                    # on last attempt, try CPU fallback (slow but likely to succeed)
                    if attempt > self.max_retries:
                        if self.device != "cpu":
                            print("[ImageGenerator] Falling back to CPU for final attempt (this will be slow).")
                            try:
                                # move pipeline to CPU
                                self.pipe = self.pipe.to("cpu")
                                out = self.pipe(
                                    prompt=prompt,
                                    negative_prompt=negative_prompt,
                                    guidance_scale=guidance,
                                    num_inference_steps=max(6, steps),
                                    generator=torch.Generator().manual_seed(int(cur_seed)),
                                    height=height,
                                    width=width
                                )
                                results.append(out.images[0])
                                break
                            except Exception as final_e:
                                print("[ImageGenerator] CPU fallback failed:", final_e)
                                raise final_e
                        else:
                            raise e
                    else:
                        print(f"[ImageGenerator] Retrying with steps={steps}, guidance={guidance} ...")
                        continue

                except Exception as e:
                    # unknown exception — bubble up after logging
                    print("[ImageGenerator] Unexpected error during generation:", e)
                    raise

        return results
