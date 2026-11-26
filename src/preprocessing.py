from pathlib import Path
import numpy as np
from PIL import Image
def aligned(im):
    a = 1 - np.asarray(im, dtype=np.float32) / 255
    yy, xx = np.where(a > 0.12)
    if len(xx) == 0:
        return (im.copy(), (0, 0, im.width, im.height))
    side = int(np.ceil(1.12 * max(int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1))))
    cx = (int(xx.min()) + int(xx.max()) + 1) / 2
    cy = (int(yy.min()) + int(yy.max()) + 1) / 2
    left = int(np.floor(cx - side / 2))
    top = int(np.floor(cy - side / 2))
    box = (left, top, left + side, top + side)
    canvas = Image.new('L', (side, side), 255)
    canvas.paste(im, (-left, -top))
    return (canvas, box)

def transformed(im, param):
    angle, scale, tx, ty = param
    z = im.rotate(float(angle), resample=Image.Resampling.BICUBIC, expand=False, fillcolor=255)
    cx = z.width / 2
    cy = z.height / 2
    coeff = (1 / scale, 0, cx - (cx + tx * z.width) / scale, 0, 1 / scale, cy - (cy + ty * z.height) / scale)
    return z.transform(z.size, Image.Transform.AFFINE, coeff, resample=Image.Resampling.BICUBIC, fillcolor=255)
def crop_aspect(im, h, w):
    """Fixed center crop to h:w aspect, with no content-dependent translation."""
    target = h / w
    iw, ih = im.size
    current = ih / iw
    if current > target:
        ch = max(1, int(round(iw * target)))
        top = (ih - ch) // 2
        box = (0, top, iw, top + ch)
    else:
        cw = max(1, int(round(ih / target)))
        left = (iw - cw) // 2
        box = (left, 0, left + cw, ih)
    return (im.crop(box), box)