"""
Adım 1 — Boş oda + talimat -> döşeli oda (FLUX.1 Kontext [dev]).

Kontext, talimat-tabanlı bir image editing modeli: giriş görselini referans alıp
SADECE istenen değişikliği yapar, oda geometrisini (duvar/pencere/perspektif) büyük
ölçüde korur. Bu yüzden "boş odayı döşe" görevi için doğal bir başlangıç.

Kullanım (kiralık GPU üzerinde):
    python src/furnish_kontext.py --image inputs/room.jpg \
        --prompt "Furnish this empty living room: ..." \
        --out outputs/room_furnished.png

Notlar:
- FLUX.1-Kontext-dev kapılı (gated) bir repo: HuggingFace'te lisansı kabul edip
  `huggingface-cli login` ile giriş yapman gerekir.
- ~24GB VRAM ister. Daha azı için aşağıdaki CPU-offload satırını aç.
"""

import argparse
import torch
from diffusers import FluxKontextPipeline
from diffusers.utils import load_image

MODEL_ID = "black-forest-labs/FLUX.1-Kontext-dev"


def build_pipeline(low_vram: bool = False) -> FluxKontextPipeline:
    pipe = FluxKontextPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    if low_vram:
        # 16GB civarı kartlar için: katmanları gerektikçe GPU'ya taşır (daha yavaş).
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to("cuda")
    return pipe


def furnish(pipe, image_path: str, prompt: str, out_path: str,
            steps: int = 28, guidance: float = 2.5, seed: int = 42) -> str:
    image = load_image(image_path)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    result = pipe(
        image=image,
        prompt=prompt,
        guidance_scale=guidance,   # Kontext'te 2.5-4 arası iyi; yüksek = talimata sadık
        num_inference_steps=steps,
        generator=generator,
    ).images[0]
    result.save(out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Boş oda + talimat -> döşeli oda (FLUX Kontext)")
    ap.add_argument("--image", required=True, help="Boş oda fotoğrafı")
    ap.add_argument("--prompt", required=True, help="İngilizce tasarım talimatı (Kontext İng. ile daha iyi)")
    ap.add_argument("--out", default="outputs/room_furnished.png")
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--low-vram", action="store_true", help="16GB civarı kartlar için CPU offload")
    args = ap.parse_args()

    pipe = build_pipeline(low_vram=args.low_vram)
    path = furnish(pipe, args.image, args.prompt, args.out,
                   steps=args.steps, guidance=args.guidance, seed=args.seed)
    print(f"✓ Kaydedildi: {path}")


if __name__ == "__main__":
    main()
