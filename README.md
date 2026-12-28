# Sky Replacement

Two Python scripts. The first builds a clean sky mask for a photo. The second replaces the sky with a new one.

## Files

| Script | What it does | Output |
|---|---|---|
| `mask.py` | Builds the sky mask. It uses SegFormer (ADE20K, sky class, with flip averaging), then optionally SAM 3 or SAM 2. A GrabCut trimap, removal of small islands, a guided filter, colour-based edge alpha and luminance keying near trees refine it. ZIM refines the horizon edges. Finally, white specks that are not connected to the main sky at the top are removed. Large photos are processed at 1920 px and the mask is scaled back up to full size. | `mask_<photo>.png` (`mask.png` for `house.jpg`) |
| `replace.py` | Replaces the sky using that mask. It flips, zooms and positions the new sky, removes small specks, matches LAB colours, fades clouds and adds haze, decontaminates edges, and blends the ground colour. | `result_<photo>.jpg`, plus a timestamped copy in `results/` |

## How to run

Put your photo and a new sky image (`sky.jpg`) in the same folder, then run:

```bash
python mask.py house.jpg       # sky mask    -> mask.png
python replace.py house.jpg    # replacement -> result.jpg

python mask.py Balcony.jpg     # any other photo -> mask_Balcony.png
python replace.py Balcony.jpg  #                  -> result_Balcony.jpg
```

Both scripts have a **Settings** block at the top, for example `SKY_POSITION`, `SKY_MATCH`, `SKY_ZOOM`, `CLOUD_FADE`, `HAZE` and `GROUND_MATCH`. Change those values to adjust the look.

Note: both scripts set their working folder in the `folder = ...` line near the top. Change that path to your own folder.

## Requirements

- Python 3, `opencv-contrib-python` (needed for `cv2.ximgproc`), `numpy`, `torch`, `transformers`, `pillow`
- Optional: `onnxruntime` and `zim_anything` for ZIM edge refinement. The ZIM models go in `~/zim_models`.
- Optional: SAM 2.1 (`facebook/sam2.1-hiera-base-plus`) in `~/sam_models`. SAM 3 is a gated model on Hugging Face and needs approved access.

If the optional models are missing, the script skips them and still makes a mask.
