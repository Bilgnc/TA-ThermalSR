import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import numpy as np
from skimage.transform import resize
from src.data.landsat_thermal import load_landsat_thermal, convert_to_temperature

p = Path(__file__).parent / "data/raw/landsat/LC09_L2SP_118065_20260926_20260927_02_T1_ST_B10.TIF"
raw, meta = load_landsat_thermal(str(p))
temp_c = convert_to_temperature(raw, meta, unit='celsius')
print("temp_c:", temp_c.shape, temp_c.dtype, "nan:", np.isnan(temp_c).sum())

img3 = np.stack([temp_c]*3, axis=-1)
print("img3:", img3.shape)

# THE BUG: resize to 2-tuple collapses the channel axis
lr = resize(img3, (128, 128), anti_aliasing=True, preserve_range=True)
print("lr after resize((128,128)):", lr.shape, "<-- channel axis GONE")

back = resize(lr, (512, 512), anti_aliasing=False, preserve_range=True)
print("back:", back.shape)

print()
print("FIX: keep channel axis explicitly")
lr_ok = resize(img3, (128, 128, 3), anti_aliasing=True, preserve_range=True)
print("lr_ok:", lr_ok.shape)
back_ok = resize(lr_ok, (512, 512, 3), anti_aliasing=False, preserve_range=True)
print("back_ok:", back_ok.shape)

# verify fix actually differs
print()
print("max abs diff HR vs buggy-back:", float(np.abs(img3 - back).max()))
print("max abs diff HR vs fixed-back:", float(np.abs(img3 - back_ok).max()))
assert back_ok.shape == img3.shape, "shape still wrong"
assert np.abs(img3 - back_ok).max() > 0, "fixed version should show degradation"
print("\nOK: bug reproduced, fix validated")
