"""Build /content/cubital512 from CUBITAL final_dataset (1920x1080) exactly like the local package:
images -> grayscale L + PIL BILINEAR 512x512, masks -> PIL NEAREST 512x512 (same as the training scripts)."""
import os, sys, shutil
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from PIL import Image
SRC = Path(sys.argv[1]); DST = Path(sys.argv[2]); S = 512
def job(name):
    for sub in ['preprocessed_images', 'nir_images', 'masks']:
        o = DST / sub / name
        if o.exists():
            continue
        with Image.open(SRC / sub / name) as im:
            if sub != 'masks':
                r = im.convert('L').resize((S, S), Image.Resampling.BILINEAR)
            else:
                a = np.asarray(im); a = a[..., 0] if a.ndim == 3 else a
                r = Image.fromarray(a.astype(np.uint8)).resize((S, S), Image.Resampling.NEAREST)
        r.save(o)
if __name__ == '__main__':
    for s in ['preprocessed_images', 'nir_images', 'masks']:
        (DST / s).mkdir(parents=True, exist_ok=True)
    names = sorted(os.listdir(SRC / 'masks'))
    with Pool(os.cpu_count()) as p:
        list(p.imap_unordered(job, names, chunksize=16))
    shutil.copy(SRC / 'dataset.csv', DST / 'dataset.csv')
    print('done', len(names))
