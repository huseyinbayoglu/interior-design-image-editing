# Interior Design AI — Boş Oda → Döşeli Oda

Boş bir oda fotoğrafı + tasarım talimatı verilince, **odanın geometrisini bozmadan**
fotogerçekçi döşeli oda görseli üreten self-hosted sistem.

> Hedef: API wrapper değil — açık ağırlıklı modellerle çalışan, inference'ı ucuz,
> sahibi biz olan bir ürün. Portfolio + gerçek bir mimarlık ofisinin kullanabileceği MVP.

## Tasarım ilkeleri
- **Açık ağırlık (open-weights), self-hosted.** Fatura sürprizi yok; inference = GPU saati.
- **Asıl problem güzel görsel değil, geometriyi koruyarak düzenlemek.**
- Her fazın sonunda **gösterilebilir bir çıktı** olur (demo videosu / önce-sonra).

## Teknik yığın
| Katman | Model / Araç |
|---|---|
| Çekirdek (furnish) | FLUX.1 Kontext [dev] — talimat-tabanlı editing |
| Geometri | Depth Anything V2 + ControlNet-depth (SDXL baseline) |
| Layout planlama | LLM (prompt → JSON bbox) |
| Değerlendirme | Qwen2.5-VL critic |
| Upscale | Real-ESRGAN / 4x-UltraSharp |
| Arayüz | Gradio |

## Yol haritası
- [ ] **Adım 1 (bu hafta):** Kontext ile `oda + talimat → döşeli oda`. CLI script. ← ŞU AN
- [ ] **Adım 2:** Gradio arayüz + birkaç örnek üzerinde önce/sonra galerisi.
- [ ] **Adım 3:** Depth Anything V2 + ControlNet-depth ile geometri-koruma baseline'ı; Kontext ile karşılaştır.
- [ ] **Adım 4:** LLM planner — serbest prompt → yapılandırılmış layout (JSON/bbox) → conditioning.
- [ ] **Adım 5:** Qwen2.5-VL critic döngüsü (kanepe pencereyi kapatmış mı? → yeniden üret).
- [ ] **Adım 6:** Veri toplama (önce/sonra) + LoRA ile ofis tarzı.
- [ ] **Adım 7 (uzun vade):** 3D reconstruction (Depth → Gaussian Splatting → Blender).

## Çalıştırma
Geliştirme local (Mac) yapılır, ağır inference kiralık GPU'da. Bkz. `notes/runpod-setup.md`.

```bash
python src/furnish_kontext.py \
  --image inputs/room.jpg \
  --prompt "Modern Scandinavian living room: light oak TV unit on the left wall, \
cream L-shaped sofa in the center, large windows kept intact, warm lighting, \
oak wood floor, photorealistic interior photography" \
  --out outputs/room_furnished.png
```

## Klasörler
```
src/      kod
inputs/   girdi oda fotoğrafları
outputs/  üretilen görseller
notes/    kurulum / araştırma notları
```
