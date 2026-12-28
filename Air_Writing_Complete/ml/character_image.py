"""Browser-compatible upright dark-ink RGBA crop/area resize/mass centering."""
import math
import numpy as np
from PIL import Image


def preprocess(image):
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    rgba = np.asarray(image.convert('RGBA'), dtype=np.float64)
    ink = (1 - (rgba[:, :, :3] @ np.array([.299, .587, .114])) / 255) * rgba[:, :, 3] / 255
    ys, xs = np.where(ink > .08)
    if not len(xs):
        return None
    left, right, top, bottom = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    cw, ch = right-left+1, bottom-top+1
    scale = 20/max(cw, ch)
    rw, rh = max(1, math.floor(cw*scale+.5)), max(1, math.floor(ch*scale+.5))
    small = np.zeros((rh, rw), dtype=np.float32)
    for y in range(rh):
        for x in range(rw):
            x0, x1 = left+x*cw/rw, left+(x+1)*cw/rw
            y0, y1 = top+y*ch/rh, top+(y+1)*ch/rh
            total = 0
            for sy in range(math.floor(y0), math.ceil(y1)):
                for sx in range(math.floor(x0), math.ceil(x1)):
                    overlap = max(0, min(sx+1, x1)-max(sx, x0))*max(0, min(sy+1, y1)-max(sy, y0))
                    total += ink[sy, sx]*overlap
            small[y, x] = total/((x1-x0)*(y1-y0))
    mass = float(small.sum())
    if mass < .01:
        return None
    yy, xx = np.indices(small.shape)
    dx = max(0, min(28-rw, math.floor(13.5-float((small*xx).sum())/mass+.5)))
    dy = max(0, min(28-rh, math.floor(13.5-float((small*yy).sum())/mass+.5)))
    result = np.zeros((28, 28), dtype=np.float32)
    result[dy:dy+rh, dx:dx+rw] = small
    return result