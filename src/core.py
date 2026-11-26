from pathlib import Path
import numpy as np
import openpyxl
ROOT=Path(__file__).resolve().parents[1]
def device_tables():
    trials = np.empty((3, 16, 10, 5), dtype=float)
    info = {}
    for ti, theta in enumerate([200, 300, 400]):
        files = list((ROOT / 'data/device').glob(f'{theta}ms*.xlsx'))
        if len(files) != 1:
            raise ValueError('Expected one device file per theta')
        wb = openpyxl.load_workbook(files[0], read_only=True, data_only=True)
        if set(wb.sheetnames) != {f'{i:04b}' for i in range(16)}:
            raise ValueError('Incomplete device words')
        for wi in range(16):
            rows = list(wb[f'{wi:04b}'].values)
            a = np.asarray([r[1:11] for r in rows[1:6]], dtype=float).T
            if a.shape != (10, 5) or not np.isfinite(a).all():
                raise ValueError('Invalid device trajectory')
            trials[ti, wi] = a
        baseline = trials[ti, :, :, 0].mean(1) * 1000000000.0
        info[str(theta)] = {'t0_min_nA': float(baseline.min()), 't0_max_nA': float(baseline.max()), 't0_0000_nA': float(baseline[0]), 't0_1111_nA': float(baseline[15])}
    return (trials[:, :, :, 4].mean(2), trials, info)
def mapping(w, levels):
    a = float(np.abs(w[:-1]).max())
    gmin = float(levels.min())
    span = float(np.ptp(levels))
    targetp = gmin + span * np.maximum(w[:-1], 0) / a
    targetm = gmin + span * np.maximum(-w[:-1], 0) / a
    pi = np.abs(targetp[..., None] - levels).argmin(-1)
    mi = np.abs(targetm[..., None] - levels).argmin(-1)
    wm = w.copy()
    wm[:-1] = (levels[pi] - levels[mi]) * a / span
    return (wm, pi, mi, a, span)
LUT,TRIALS,_=device_tables()
PR=TRIALS[:,:,:,4]
wb=openpyxl.load_workbook(next((ROOT/"data/device").glob("NVM*.xlsx")),read_only=True,data_only=True)
LEVELS=np.asarray(list(wb.worksheets[0].values),float)[:,1]
CYCLES=np.asarray(list(wb.worksheets[1].values),float)[:,:160]
wb.close()
np.testing.assert_allclose(LEVELS,CYCLES.mean(1),rtol=0,atol=1e-14)
def rwords(bits):
    k, n, h, w = bits.shape
    a = bits.reshape(k, n, h, w // 4, 4)
    b = bits.reshape(k, n, h // 4, 4, w).transpose(0, 1, 2, 4, 3)
    return np.concatenate([(a * [8, 4, 2, 1]).sum(-1).reshape(k, n, -1), (b * [8, 4, 2, 1]).sum(-1).reshape(k, n, -1)], axis=-1).astype(np.uint8)

def hwords(x, q):
    out = []
    for rate in [1, 4, 8]:
        phases = []
        for phase in range(rate):
            a = x[:, phase::rate, :]
            b = a.transpose(0, 2, 1)[:, :, None, :] > q[None, :, :, None]
            phases.append(b.reshape(len(x), 12, -1))
        b = np.concatenate(phases, axis=-1)
        out.append((b.reshape(len(x), 12, 32, 4) * [8, 4, 2, 1]).sum(-1))
    return np.stack(out, axis=2).astype(np.uint8)

def hfeatures(name, x, q, words=None):
    if name == 'HAR_RAW_INPUT':
        return x.transpose(0, 2, 1).reshape(len(x), -1)[None]
    w = hwords(x, q) if words is None else words
    if name == 'HAR_WITHOUT_RESERVOIR':
        return (w / 15.0).mean(-1).reshape(len(x), 36)[None]
    return np.concatenate([LUT[t][w].mean(-1).reshape(len(x), 36) for t in [0, 1]], axis=1)[None]

def rfeatures(name, bits, words=None):
    return LUT[0][rwords(bits) if words is None else words] if name == 'RPS_RC' else bits.reshape(bits.shape[0], bits.shape[1], -1).astype(float)

def metric(y, p):
    c = int(y.max()) + 1
    cm = np.bincount(y * c + p, minlength=c * c).reshape(c, c)
    den = cm.sum(0) + cm.sum(1)
    tp = np.diag(cm)
    return dict(accuracy=100 * float(np.mean(y == p)), macro_f1=100 * float(np.divide(2 * tp, den, out=np.zeros(c), where=den > 0).mean()), confusion=cm.tolist())

def normalized(z, m):
    return np.column_stack([((z - m['mean']) / m['scale']).astype(np.float32), np.ones(len(z), np.float32)])

def train(z, y, ids, lam, seed, name):
    c = 3 if name.startswith('RPS') else 6
    batch = 256 if c == 3 else 512
    mean = z[0, ids].mean(0)
    scale = z[0, ids].std(0)
    scale = np.where((scale > 1e-15) & (np.ptp(z[0, ids], axis=0) > 0), scale, 1.0)
    x = np.concatenate([((z[:, ids] - mean) / scale).astype(np.float32), np.ones((len(z), len(ids), 1), np.float32)], axis=-1)
    yy = y[ids]
    target = np.eye(c, dtype=np.float32)[yy]
    sw = (len(yy) / (c * np.bincount(yy, minlength=c)[yy])).astype(np.float32)
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.001, (x.shape[-1], c)).astype(np.float32)
    w[-1] = 0
    mm = np.zeros_like(w)
    vv = np.zeros_like(w)
    step = 0
    schedule = np.random.default_rng(seed + 900000).integers(0, len(z), size=(100, len(ids)), dtype=np.uint8) if c == 3 else None
    for epoch in range(100):
        order = rng.permutation(len(ids))
        for st in range(0, len(order), batch):
            ix = order[st:st + batch]
            bx = x[schedule[epoch, ix], ix] if c == 3 else x[0, ix]
            log = bx @ w
            log -= log.max(1, keepdims=True)
            prob = np.exp(log)
            prob /= prob.sum(1, keepdims=True)
            grad = bx.T @ ((prob - target[ix]) * sw[ix, None]) / len(ix)
            grad[:-1] += lam * w[:-1]
            step += 1
            mm = 0.9 * mm + 0.1 * grad
            vv = 0.999 * vv + 0.001 * grad * grad
            w -= 0.01 * (mm / (1 - 0.9 ** step)) / (np.sqrt(vv / (1 - 0.999 ** step)) + 1e-08)
    mapped, pi, mi, amp, span = mapping(w, LEVELS)
    return dict(weights=w, mapped_weights=mapped, mean=mean, scale=scale, positive_indices=pi, negative_indices=mi, amplitude=np.array(amp), span=np.array(span))