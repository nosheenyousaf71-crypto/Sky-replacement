import os
import sys
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

folder = r"C:\sky replacement 3"
# Photo ka naam: "python mask.py Balcony.jpg" (kuch na likhein to house.jpg)
photo_name = sys.argv[1] if len(sys.argv) > 1 else "house.jpg"
photo_path = os.path.join(folder, photo_name)
stem = os.path.splitext(photo_name)[0]
# house ka mask pehle ki tarah mask.png; baqi photos ka mask_<naam>.png
mask_name = "mask.png" if stem == "house" else f"mask_{stem}.png"
if not os.path.exists(photo_path):
    raise SystemExit(f"{photo_name} nahi mili!")

# Bari photo (jaise 6016x4016) par saara kaam 1920 pixel ke chhote version par hota hai
# (memory aur waqt bachane ke liye); aakhir mein mask asal size par bara kiya jaata hai.
WORK_SIDE = 1920

# 1) AI model se andaza lagana ke aasmaan kahan hai
name = "nvidia/segformer-b2-finetuned-ade-512-512"
processor = SegformerImageProcessor.from_pretrained(name)
model = SegformerForSemanticSegmentation.from_pretrained(name)
model.eval()

image_full = Image.open(photo_path).convert("RGB")
full_w, full_h = image_full.size
scale = min(1.0, WORK_SIDE / max(full_w, full_h))
if scale < 1:
    image = image_full.resize((round(full_w * scale), round(full_h * scale)), Image.LANCZOS)
    print(f"Photo {full_w}x{full_h} hai, kaam {image.size[0]}x{image.size[1]} par ho raha hai")
else:
    image = image_full
width, height = image.size
new_w = 1024
new_h = int(height * new_w / width) // 32 * 32


def sky_prob(img):
    inputs = processor(images=img, size={"height": new_h, "width": new_w}, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    logits = torch.nn.functional.interpolate(logits, size=(height, width), mode="bilinear")
    return torch.softmax(logits, dim=1)[0, 2].numpy().astype(np.float32)  # 2 = sky


# Seedhi aur ulti (mirror) dono photo par chala kar average (zyada pakka nateeja)
prob = sky_prob(image)
prob_flip = sky_prob(image.transpose(Image.FLIP_LEFT_RIGHT))[:, ::-1]
prob = (prob + prob_flip) / 2

# 1b) SAM 3 (Meta): "sky" likh kar aasmaan dhoondna. Is ke liye Hugging Face token
#     aur facebook/sam3 ki ijazat chahiye. Na ho to script Segformer par chalti rahegi.
USE_SAM3 = True
SAM3_MODEL = "facebook/sam3"
if USE_SAM3:
    try:
        from transformers import Sam3Processor, Sam3Model
        sam_proc = Sam3Processor.from_pretrained(SAM3_MODEL)
        sam_model = Sam3Model.from_pretrained(SAM3_MODEL).eval()
        sam_in = sam_proc(images=image, text="sky", return_tensors="pt")
        with torch.no_grad():
            sam_out = sam_model(**sam_in)
        sam_logits = torch.nn.functional.interpolate(
            sam_out.semantic_seg, size=(height, width), mode="bilinear", align_corners=False)
        sam_prob = torch.sigmoid(sam_logits)[0, 0].numpy().astype(np.float32)
        prob = (prob + sam_prob) / 2          # dono models ka average
        print("SAM 3 istemal hua")
    except Exception as e:
        print("SAM 3 nahi chala (token/ijazat?), sirf Segformer se kaam ho raha hai:", type(e).__name__)

# 1c) SAM 2.1 (Meta, khula model): points de kar aasmaan nikalna.
#     "Haan" points pakke aasmaan mein, "nahi" points pakki zameen/gharon par,
#     poori photo mein phaila kar (Segformer ke andaze se chune jaate hain).
USE_SAM2 = True
SAM2_FOLDER = os.path.join(os.path.expanduser("~"), "sam_models", "sam2.1-hiera-base-plus")
if USE_SAM2:
    weights = os.path.join(SAM2_FOLDER, "model.safetensors")
    if os.path.exists(weights) and os.path.getsize(weights) >= 323_000_000:
        # Ye checkpoint SAM 2 ke "video" model ka hai, is liye photo ko ek frame
        # wali video ki tarah dete hain (photo wale Sam2Model se kharab nateeja aata hai)
        from transformers import Sam2VideoProcessor, Sam2VideoModel
        sam2_proc = Sam2VideoProcessor.from_pretrained(SAM2_FOLDER)
        sam2_model = Sam2VideoModel.from_pretrained(SAM2_FOLDER).eval()

        def grid_points(region, n_cols, n_rows):
            pts = []
            for gy in range(n_rows):
                for gx in range(n_cols):
                    y0, y1 = gy * height // n_rows, (gy + 1) * height // n_rows
                    x0, x1 = gx * width // n_cols, (gx + 1) * width // n_cols
                    ys_, xs_ = np.nonzero(region[y0:y1, x0:x1])
                    if len(xs_):
                        k = len(xs_) // 2
                        pts.append([int(xs_[k] + x0), int(ys_[k] + y0)])
            return pts

        k15 = np.ones((31, 31), np.uint8)
        # Dhyan: 10 se zyada points par SAM 2 (is library mein) kharab, jaali wala mask deta hai,
        # is liye kam points: aasmaan mein 4, zameen/gharon par 6
        pos = grid_points(cv2.erode((prob > 0.95).astype(np.uint8), k15), 4, 1)
        neg = grid_points(cv2.erode((prob < 0.05).astype(np.uint8), k15), 3, 2)
        pts = pos + neg
        lbl = [1] * len(pos) + [0] * len(neg)
        session = sam2_proc.init_video_session(video=[np.array(image)], inference_device="cpu")
        sam2_proc.add_inputs_to_inference_session(
            inference_session=session, frame_idx=0, obj_ids=1,
            input_points=[[pts]], input_labels=[[lbl]])
        with torch.no_grad():
            sam2_out = sam2_model(inference_session=session, frame_idx=0)
        sam2_logits = sam2_proc.post_process_masks(
            [sam2_out.pred_masks], original_sizes=[[height, width]], binarize=False)[0]
        sam2_prob = torch.sigmoid(sam2_logits).numpy().reshape(-1, height, width)[0].astype(np.float32)
        sam2_prob = cv2.GaussianBlur(sam2_prob, (0, 0), 3)   # halki jaali (grid) jaisi banawat hatana
        os.makedirs(os.path.join(folder, "results"), exist_ok=True)
        cv2.imwrite(os.path.join(folder, "results", f"sam2_raw_{stem}.png"), (sam2_prob * 255).astype(np.uint8))
        prob = (prob + sam2_prob) / 2
        print(f"SAM 2 istemal hua ({len(pos)} aasmaan points, {len(neg)} zameen points)")
    else:
        print("SAM 2 model abhi poora download nahi hua (" + SAM2_FOLDER + "), us ke baghair chal rahe hain.")

photo_full = cv2.imread(photo_path)
photo = cv2.resize(photo_full, (width, height), interpolation=cv2.INTER_AREA) if scale < 1 else photo_full

# 2) Trimap: pakka aasmaan, pakki zameen, aur beech ka shak wala hissa
k = np.ones((15, 15), np.uint8)
sure_sky = cv2.erode((prob > 0.9).astype(np.uint8), k)
sure_fg = cv2.erode((prob < 0.1).astype(np.uint8), k)

gc = np.full((height, width), cv2.GC_PR_FGD, np.uint8)
gc[prob > 0.5] = cv2.GC_PR_BGD
gc[sure_sky == 1] = cv2.GC_BGD   # GrabCut mein "background" = aasmaan
gc[sure_fg == 1] = cv2.GC_FGD

# 3) GrabCut: rangon ki madad se kinare theek karna (darakht, chhat)
bgd = np.zeros((1, 65), np.float64)
fgd = np.zeros((1, 65), np.float64)
cv2.grabCut(photo, gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
hard = np.isin(gc, (cv2.GC_BGD, cv2.GC_PR_BGD)).astype(np.uint8)

# Neeche zameen par galti se bane chhote "aasmaan" tukre hatana
n, labels, stats, _ = cv2.connectedComponentsWithStats(hard, 8)
for i in range(1, n):
    top = stats[i, cv2.CC_STAT_TOP]
    area = stats[i, cv2.CC_STAT_AREA]
    touches_main_sky = sure_sky[labels == i].any()
    if not touches_main_sky and (area < 400 or top > height * 0.55):
        hard[labels == i] = 0

# Aasmaan ke beech akele "zameen" ke tukre (jaise baadal ke kinare) jo kisi asli
# imarat/darakht (pakki zameen) se nahi jurte, unhein aasmaan banana
n, labels, stats, _ = cv2.connectedComponentsWithStats(1 - hard, 8)
for i in range(1, n):
    if not sure_fg[labels == i].any():
        hard[labels == i] = 1

# 4) Guided filter: kinaron ko narm aur patton ki detail ke saath
guide = photo.astype(np.float32) / 255.0
soft = cv2.ximgproc.guidedFilter(guide, hard.astype(np.float32), 6, 1e-4)
soft = np.clip(soft, 0, 1)

# 5) Kinaron ki safed patti hatana (darakhton ke charon taraf purana chamakta aasmaan)
#    Har kinare wale pixel ka rang: paas ke darakht/ghar ka rang (F) aur paas ke aasmaan
#    ka rang (B) ke beech kahan hai, us se andaza ke wo kitna aasmaan hai.
def local_color(region, sigmas=(4, 12, 36, 108)):
    out = None
    for s in reversed(sigmas):              # bari blur se chhoti ki taraf
        num = cv2.GaussianBlur(guide * region[:, :, None], (0, 0), s)
        den = cv2.GaussianBlur(region, (0, 0), s)[:, :, None]
        fill = num / np.maximum(den, 1e-5)
        out = fill if out is None else np.where(den > 0.05, fill, out)
    return out

core = np.ones((3, 3), np.uint8)
fg_core = cv2.erode(1 - hard, core, iterations=8).astype(np.float32)
sky_core = cv2.erode(hard, core, iterations=8).astype(np.float32)
F = local_color(fg_core)
B = local_color(sky_core)

d = B - F
alpha = ((guide - F) * d).sum(2) / np.maximum((d * d).sum(2), 0.01)
alpha = np.clip(alpha, 0, 1)
fit = np.linalg.norm(guide - (F + alpha[:, :, None] * d), axis=2)   # rang is line par hai ya nahi

dist_out = cv2.distanceTransform(hard, cv2.DIST_L2, 5)        # aasmaan ke andar kinare se doori
dist_in = cv2.distanceTransform(1 - hard, cv2.DIST_L2, 5)     # zameen ke andar kinare se doori
band = (dist_out < 6) | (dist_in < 14)
ok = band & (fit < 0.10) & (np.linalg.norm(d, axis=2) > 0.15)
soft[ok] = alpha[ok]

# Roshni ke hisaab se bhi: kinare par jo pixel aasmaan jitna chamakdar aur usi rang ka hai,
# wo aasmaan hi hai (darakhton ke patton ke beech ki safedi)
lab = cv2.cvtColor(photo, cv2.COLOR_BGR2LAB).astype(np.float32)
lab_B = cv2.cvtColor((np.clip(B, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
lab_F = cv2.cvtColor((np.clip(F, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
same_color = np.linalg.norm(lab[:, :, 1:] - lab_B[:, :, 1:], axis=2) < 10   # cream/lakri wale hisse bach jaate hain
gap = lab_B[:, :, 0] - lab_F[:, :, 0]
alpha_l = np.clip((lab[:, :, 0] - lab_F[:, :, 0]) / np.maximum(gap, 1), 0, 1)
alpha_l = np.clip((alpha_l - 0.35) / 0.5, 0, 1)
# paas ka hissa hara ya gehra (darakht) ho; chamakti chhat/bhoori deewar par nahi
near_trees = (lab_F[:, :, 1] < 128) | (lab_F[:, :, 0] < 100)
use_l = band & same_color & (gap > 40) & near_trees
soft[use_l] = np.maximum(soft[use_l], alpha_l[use_l])

# Chhat/deewar jaisi pakki cheezon mein aasmaan ghusne na dena: aasmaan sirf pakke
# aasmaan ke kinare se 4 pixel aage tak (darakhton ke patton ke beech zyada)
allowed = cv2.dilate(hard, np.ones((9, 9), np.uint8)).astype(bool) | (band & near_trees)
soft[~allowed] = 0
soft = cv2.GaussianBlur(soft, (3, 3), 0)

soft[sure_fg == 1] = 0
soft[sure_sky == 1] = 1
deep_sky = dist_out > 10            # aasmaan ke kinare se 10 pixel se zyada andar: poora aasmaan
soft[deep_sky] = 1

# 6) ZIM (NAVER ka matting model): darakhton aur chhat ke kinaron ka bareek matte
#    Photo ko horizon ke paas tukron (tiles) mein chalate hain, taake har tukra
#    ZIM ko bara karke mile aur patton ki detail na khoye.
USE_ZIM = True
if USE_ZIM:
    from zim_anything import zim_model_registry, ZimPredictor
    import os

    # Models yahan download kiye gaye hain. ViT-L (bara, behtar) poora ho to wo, warna ViT-B.
    ZIM_FOLDER = os.path.join(os.path.expanduser("~"), "zim_models")
    choices = [("zim_vit_l_2092", 1235_000_000), ("zim_vit_b_2043", 360_000_000)]
    zim_dir = None
    for sub, full_size in choices:
        enc = os.path.join(ZIM_FOLDER, sub, "encoder.onnx")
        if os.path.exists(enc) and os.path.getsize(enc) >= full_size:
            zim_dir = os.path.join(ZIM_FOLDER, sub)
            break
    if zim_dir is None:
        print("ZIM model abhi poora download nahi hua (" + ZIM_FOLDER + "), us ke baghair chal rahe hain.")
        USE_ZIM = False

if USE_ZIM:
    print("ZIM model:", os.path.basename(zim_dir))
    predictor = ZimPredictor(zim_model_registry["vit_l"](checkpoint=zim_dir))
    rgb = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)

    # Kinare wali patti (jahan ZIM ka faisla chahiye)
    edge_band = (cv2.distanceTransform(hard, cv2.DIST_L2, 5) < 25) & \
                (cv2.distanceTransform(1 - hard, cv2.DIST_L2, 5) < 25)
    rows = np.where(edge_band.any(1))[0]
    y_top, y_bot = rows.min(), rows.max()

    TILE = 640
    step = TILE * 2 // 3
    zim_sum = np.zeros((height, width), np.float32)
    zim_wt = np.zeros((height, width), np.float32)
    ramp = np.minimum(np.arange(TILE) + 1, TILE - np.arange(TILE)).astype(np.float32)
    feather = np.minimum(ramp[:, None], ramp[None, :]) / (TILE / 4)
    feather = np.clip(feather, 0.02, 1)
    rng = np.random.default_rng(0)

    ys0 = list(range(max(0, y_top - TILE // 3), max(1, y_bot - TILE // 3 * 2) + 1, step)) or [0]
    xs0 = list(range(0, width - TILE + 1, step))
    if xs0[-1] != width - TILE:
        xs0.append(width - TILE)
    tiles = [(x, min(y, height - TILE)) for y in ys0 for x in xs0]
    tiles = [(x, y) for x, y in tiles if edge_band[y:y + TILE, x:x + TILE].any()]

    for i, (x, y) in enumerate(tiles):
        print(f"ZIM tile {i + 1}/{len(tiles)}")
        sky_t = sure_sky[y:y + TILE, x:x + TILE]
        fg_t = sure_fg[y:y + TILE, x:x + TILE]
        if sky_t.sum() < 50 or fg_t.sum() < 50:
            continue                                  # is tukre mein kinara hi nahi
        # Points: aasmaan mein "haan" (1), darakht/ghar par "nahi" (0)
        sy, sx = np.nonzero(sky_t)
        fy, fx = np.nonzero(fg_t)
        si = rng.choice(len(sx), min(6, len(sx)), replace=False)
        fi = rng.choice(len(fx), min(6, len(fx)), replace=False)
        pts = np.concatenate([np.stack([sx[si], sy[si]], 1), np.stack([fx[fi], fy[fi]], 1)]).astype(np.float32)
        lbl = np.array([1] * len(si) + [0] * len(fi), np.float32)

        predictor.set_image(rgb[y:y + TILE, x:x + TILE])
        masks, _, _ = predictor.predict(point_coords=pts, point_labels=lbl, multimask_output=True)
        # Teen mein se wo matte chuno jo hamare mask se sab se zyada milta hai
        ref = soft[y:y + TILE, x:x + TILE]
        best = min(masks, key=lambda mk: np.abs(mk - ref).mean())
        zim_sum[y:y + TILE, x:x + TILE] += best * feather
        zim_wt[y:y + TILE, x:x + TILE] += feather

    covered = zim_wt > 0.05
    zim_alpha = np.where(covered, zim_sum / np.maximum(zim_wt, 1e-6), soft)
    # Sirf kinare wali patti mein ZIM ka matte lagana; baqi jagah pakka faisla wahi rahe
    blend = cv2.GaussianBlur((edge_band & covered).astype(np.float32), (0, 0), 6)
    soft = soft * (1 - blend) + zim_alpha * blend
    soft[sure_fg == 1] = 0
    soft[sure_sky == 1] = 1
    soft[deep_sky] = 1

# 7) Bari photo ho to mask ko asal size par bara karna, aur asal photo ki madad se
#    (guided filter) kinare dobara tez karna
if scale < 1:
    soft = cv2.resize(soft, (full_w, full_h), interpolation=cv2.INTER_LINEAR)
    gray_full = cv2.cvtColor(photo_full, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    soft = np.clip(cv2.ximgproc.guidedFilter(gray_full, soft, 8, 1e-4), 0, 1)
    del gray_full
    big = lambda a: cv2.resize(a, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
    soft[big(sure_fg) == 1] = 0
    soft[big(sure_sky) == 1] = 1
    soft[big(deep_sky.astype(np.uint8)) == 1] = 1

mask = (soft * 255).astype(np.uint8)

# 8) Sirf woh safed hissa rakho jo upar ke bare aasmaan se juda hua hai.
#    Ghar/ped ke andar ke alag chhote safed dhabbe kaale kar do.
def keep_top_sky(mk):
    b = (mk > 25).astype(np.uint8)
    n, lb = cv2.connectedComponents(b, connectivity=8)
    top = np.unique(lb[0])
    top = top[top > 0]
    if len(top) == 0:                       # upar koi aasmaan na ho to sab se bara tukra rakho
        areas = np.bincount(lb.ravel())[1:]
        top = [1 + int(np.argmax(areas))] if len(areas) else []
    keep = np.isin(lb, top).astype(np.uint8)
    keep = cv2.dilate(keep, np.ones((5, 5), np.uint8))   # narm kinare bache rahein
    removed = n - 1 - len(top)
    return (mk * keep).astype(np.uint8), removed

mask, removed = keep_top_sky(mask)
print("Alag safed dhabbe hataye:", removed)
cv2.imwrite(os.path.join(folder, mask_name), mask)
print("Save ho gaya:", os.path.join(folder, mask_name))

small = cv2.resize(mask, (mask.shape[1] * 800 // mask.shape[0], 800))
cv2.imshow("mask", small)
cv2.waitKey(0)
cv2.destroyAllWindows()
print("Mask ban gaya!")
