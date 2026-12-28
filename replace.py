import os
import sys
import cv2
import numpy as np

folder = r"C:\sky replacement 3"
# Photo ka naam: "python replace.py Balcony.jpg" (kuch na likhein to house.jpg)
photo_name = sys.argv[1] if len(sys.argv) > 1 else "house.jpg"
stem = os.path.splitext(photo_name)[0]
mask_name = "mask.png" if stem == "house" else f"mask_{stem}.png"
result_name = "result.jpg" if stem == "house" else f"result_{stem}.jpg"
for f in (photo_name, "sky.jpg", mask_name):
    if not os.path.exists(os.path.join(folder, f)):
        raise SystemExit(f"{f} nahi mili! Pehle 'python mask.py {photo_name}' chalayein ya file folder mein rakhein.")

photo = cv2.imread(os.path.join(folder, photo_name)).astype(np.float32)
sky = cv2.imread(os.path.join(folder, "sky.jpg"))
mask = cv2.imread(os.path.join(folder, mask_name), 0)

h, w = photo.shape[:2]
px = w / 1920.0     # settings 1920 chaurai wali photo par tuned hain; bari photo par itna guna

# ---- Settings (inhein badal kar nateeja tabdeel kar sakti hain) ----
SKY_POSITION = 0.0  # 0 = sky.jpg ka upar wala hissa, 1 = neeche wala hissa
SKY_MATCH = 0.2     # naye aasmaan ko purane aasmaan ke rang/roshni ki taraf kitna le jaana
SKY_ZOOM = 1.3       # aasmaan ko bara karna: bara baadal neeche gharon ke peeche chala jaata hai
SKY_FLIP = True    # sky.jpg ko ulta (mirror) karna: baadal daayein taraf ghar ke peeche chale jaate hain
CLOUD_FADE = 0.28    # horizon se kitni ooncha'i tak baadal mitaane hain (0 = bilkul nahi)
HAZE = 0.45         # horizon ke paas dhundh kitni
GROUND_MATCH = 0.08   # ghar/zameen ko naye aasmaan ke rang ki taraf kitna le jaana

m = mask.astype(np.float32) / 255.0
sky_area = mask > 127
ys = np.where(sky_area)[0]
horizon = int(np.percentile(ys, 99))          # aasmaan ka sab se neecha hissa

# 1) Sky ko bina khinche photo ke size ka banana, aur sahi hissa chunna
if SKY_FLIP:
    sky = cv2.flip(sky, 1)

# Aasmaan mein chiriya jaise chhote kaale dhabbe hatana
gray = cv2.cvtColor(sky, cv2.COLOR_BGR2GRAY).astype(np.int16)
specks = (cv2.medianBlur(gray.astype(np.uint8), 21).astype(np.int16) - gray) > 35
specks = cv2.dilate(specks.astype(np.uint8), np.ones((9, 9), np.uint8))
sky = cv2.inpaint(sky, specks, 7, cv2.INPAINT_TELEA)

sh, sw = sky.shape[:2]
need_h = min(h, horizon + int(40 * px))        # sirf aasmaan wali jagah bharni hai
scale = max(w / sw, need_h / sh) * SKY_ZOOM
sky = cv2.resize(sky, (int(sw * scale) + 1, int(sh * scale) + 1),
                 interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
x0 = (sky.shape[1] - w) // 2
y0 = int((sky.shape[0] - need_h) * SKY_POSITION)
sky = sky[y0:y0 + need_h, x0:x0 + w]
# sky.jpg ko bohat zyada (2 guna se zyada) khinchna pare to us ke JPEG ke dabbe (blocks)
# nazar aate hain; halka narm karke chhupana
#    sky.jpg bohat compress ki hui hai: us ke RANG 16 pixel ke dabbon mein jame hain.
#    Is liye rang (a, b) ko zyada narm karte hain aur roshni (L, baadalon ki shakal) ko halka.
if scale > 2:
    lab_sky = cv2.cvtColor(sky, cv2.COLOR_BGR2LAB)
    L, A, Bc = cv2.split(lab_sky)
    L = cv2.GaussianBlur(L.astype(np.float32), (0, 0), 3 * scale)
    L = np.clip(L + np.random.default_rng(0).normal(0, 0.8, L.shape), 0, 255).astype(np.uint8)  # halka sa daana, taake seedhiyan na banein
    A = cv2.GaussianBlur(A, (0, 0), 8 * scale)
    Bc = cv2.GaussianBlur(Bc, (0, 0), 8 * scale)
    sky = cv2.cvtColor(cv2.merge([L, A, Bc]), cv2.COLOR_LAB2BGR)
    del lab_sky, L, A, Bc
if need_h < h:                                 # neeche ka bacha hissa aakhri line se bharna
    sky = np.vstack([sky, np.repeat(sky[-1:], h - need_h, axis=0)])
sky = sky.astype(np.float32)

# 2) Purane aasmaan ka "roshni ka naqsha" (sooraj kidhar hai, rang kaisa hai)
#    Aasmaan ke rang ko ghar ke peeche bhi phaila dete hain (blur + normalize)
small_w = 240
small_h = h * small_w // w
ps = cv2.resize(photo, (small_w, small_h), interpolation=cv2.INTER_AREA)
ms = cv2.resize((m > 0.95).astype(np.float32), (small_w, small_h), interpolation=cv2.INTER_AREA)
old_sky = None
for s in (81, 27, 9, 3):                       # bari blur se chhoti ki taraf
    num = cv2.GaussianBlur(ps * ms[:, :, None], (0, 0), s)
    den = cv2.GaussianBlur(ms, (0, 0), s)[:, :, None]
    fill = num / np.maximum(den, 1e-4)
    old_sky = fill if old_sky is None else np.where(den > 0.05, fill, old_sky)
# Glow (sooraj ki taraf ki roshni) ke liye bohat narm version: purane chhote baadal
# aur blur ke jor (seams) naye aasmaan mein dhabbon ki shakal mein wapas na aayein
old_sky_soft = cv2.resize(cv2.GaussianBlur(old_sky, (0, 0), 12), (w, h), interpolation=cv2.INTER_CUBIC)
old_sky = cv2.resize(old_sky, (w, h), interpolation=cv2.INTER_CUBIC)

# 3) Naye aasmaan ko purane ke rang aur roshni se milana (LAB mein)
def to_lab(img):
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)

lab_new = to_lab(sky)
lab_old = to_lab(photo)
for c in range(3):
    mu_n, sd_n = lab_new[sky_area, c].mean(), lab_new[sky_area, c].std() + 1e-3
    mu_o, sd_o = lab_old[sky_area, c].mean(), lab_old[sky_area, c].std() + 1e-3
    matched = (lab_new[:, :, c] - mu_n) * (sd_o / sd_n) + mu_o
    lab_new[:, :, c] = lab_new[:, :, c] * (1 - SKY_MATCH) + matched * SKY_MATCH
sky = cv2.cvtColor(np.clip(lab_new, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

# Sooraj wali taraf ki chamak: purane aasmaan ki roshni ka asar
lum_old = cv2.cvtColor(np.clip(old_sky_soft, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
glow = np.clip((lum_old - lum_old[sky_area].mean()) / 60.0, 0, 1)[:, :, None]
sky = sky * (1 - 0.5 * glow) + old_sky_soft * (0.5 * glow)

y = np.arange(h, dtype=np.float32)[:, None, None]

# 4a) Horizon ke paas baadal mitana: door ka aasmaan saaf lagta hai, aur darakhton/gharon
#     ke peeche baadal ki lakeerein ajeeb lagti hain
# (bari blur chhote size par karke wapas bari; 24 megapixel par seedhi blur bohat dheemi hai)
sm = cv2.resize(sky, (480, max(1, h * 480 // w)), interpolation=cv2.INTER_AREA)
sky_smooth = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 60 * 480 / 1920), (w, h), interpolation=cv2.INTER_CUBIC)
del sm
fade_band = int(h * CLOUD_FADE)
fade_w = np.clip((y - (horizon - fade_band)) / max(fade_band * 0.75, 1), 0, 1) ** 1.2
sky = sky * (1 - fade_w) + sky_smooth * fade_w

# 4b) Horizon ke paas dhundh (door ka aasmaan halka aur garam lagta hai)
band = int(h * 0.22)
haze_w = np.clip((y - (horizon - band)) / band, 0, 1) ** 1.6 * HAZE
sky = sky * (1 - haze_w) + old_sky * haze_w

# 5) Kinaron ki safai: purane aasmaan ki safed chamak ko ghar/darakhton se hatana
#    I = F*(1-m) + B*m  =>  F = (I - B*m) / (1-m)
edge = (m > 0.02) & (m < 0.9)
F = photo.copy()
mm = m[:, :, None]
F_est = (photo - old_sky * mm) / np.maximum(1 - mm, 0.1)
F[edge] = np.clip(F_est[edge], 0, 255)
# kinare wale pixel ko paas ke asal rang ki taraf bhi le jaana (ajeeb rang na aayen)
F_blur = cv2.GaussianBlur(F, (0, 0), 2 * px)
F[edge] = 0.5 * F[edge] + 0.5 * F_blur[edge]

# 6) Zameen/ghar ka halka sa color match naye aasmaan ki taraf
lab_f = to_lab(F)
lab_s = to_lab(sky)
fg = m < 0.5
shift = lab_s[sky_area].mean(axis=0) - lab_old[sky_area].mean(axis=0)
lab_f[:, :, 1:] += shift[1:] * GROUND_MATCH
F = cv2.cvtColor(np.clip(lab_f, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

# 7) Blending
m3 = np.clip((m - 0.05) / 0.9, 0, 1)[:, :, None]
output = np.clip(m3 * sky + (1 - m3) * F, 0, 255).astype(np.uint8)

cv2.imwrite(os.path.join(folder, result_name), output, [cv2.IMWRITE_JPEG_QUALITY, 95])
print("Save ho gaya:", os.path.join(folder, result_name))

# Har result ko "results" folder mein alag naam (tareekh + waqt) se bhi save karna,
# taake purane results mitein nahi. Saath mein us waqt ka mask bhi.
from datetime import datetime
results_dir = os.path.join(folder, "results")
os.makedirs(results_dir, exist_ok=True)
stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
cv2.imwrite(os.path.join(results_dir, f"result_{stem}_{stamp}.jpg"), output, [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite(os.path.join(results_dir, f"mask_{stem}_{stamp}.png"), mask)
print("Save ho gaya:", os.path.join(results_dir, f"result_{stem}_{stamp}.jpg"))
small = cv2.resize(output, (w * 800 // h, 800))
cv2.imshow("result", small)
cv2.waitKey(0)
cv2.destroyAllWindows()
print("Result ban gaya!")
