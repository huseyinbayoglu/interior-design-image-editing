# Kiralık GPU kurulumu (Runpod örneği)

Geliştirme/kodu local yazıyoruz; ağır inference'ı saatlik GPU'da çalıştırıyoruz.

## 1. Pod kirala
- runpod.io → Deploy → **GPU: RTX 4090 (24GB)** veya **A100 40GB**.
  - FLUX Kontext-dev tam hâliyle ~24GB ister; 4090 yeter. Bütçe önemsizse A100 daha rahat.
- Template: **RunPod PyTorch 2.4** (CUDA 12.x).
- Disk: 50GB+ (FLUX ağırlıkları ~24GB iner).

## 2. Bağlan ve hazırla
```bash
# Pod terminalinde:
git clone <senin-repo-url>   # ya da dosyaları scp/rsync ile at
cd "interior design image editing"
pip install -r requirements.txt
```

## 3. HuggingFace giriş (Kontext gated repo)
```bash
huggingface-cli login   # token gir
# https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev sayfasında lisansı KABUL ET
```

## 4. Oda fotoğrafını yükle ve çalıştır
```bash
# inputs/room.jpg koy, sonra:
python src/furnish_kontext.py \
  --image inputs/room.jpg \
  --prompt "Furnish this empty room as a modern Scandinavian living room: \
light oak TV unit on the left wall, cream L-shaped sofa in the center, \
keep the windows and wall layout intact, warm lighting, oak floor, \
photorealistic interior photography, high detail" \
  --out outputs/room_furnished.png
```

## Maliyet hissi
- 4090 ~ $0.4-0.7/saat. İlk model indirme + birkaç deneme = birkaç dolar.
- İşin bitince **pod'u durdur/sil** (storage'a para akmasın).

## İpuçları
- İlk üretim modeli indirdiği için yavaş; sonrakiler hızlı.
- Talimatı İngilizce yaz, "keep the windows/walls intact" gibi koruma ifadeleri ekle.
- `--seed` değiştirerek varyasyon al; iyi seed'leri not et.
