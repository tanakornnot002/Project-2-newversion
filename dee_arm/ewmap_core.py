"""ตัวจำลอง EWMA-p ร่วม: n = 100, λ = 0.1, สองด้าน, ขีดจำกัดแปรตาม t, Z0 = p0, นับหลุดตั้งแต่ t = 1
(คัดจาก p2-dee-arm-ewmap-2026-12-20-v1.py ไม่แก้ตรรกะ)"""
import math

import numpy as np

N = 100
LAM = 0.1
CAP = 50_000


def simulate(p0, L, draw, R, seed, cap=CAP):
    """RL (กลุ่ม) และด้านที่หลุด; สุ่มเฉพาะแถวที่ยังไม่หลุด"""
    rng = np.random.default_rng(seed)
    sig = math.sqrt(p0 * (1 - p0) / N)
    z = np.full(R, p0)
    rl = np.full(R, cap, dtype=np.int64)
    hit = np.zeros(R, dtype=np.int8)
    alive = np.arange(R)
    for t in range(1, cap + 1):
        z[alive] = LAM * draw(rng, alive.size) + (1 - LAM) * z[alive]
        h = L * sig * math.sqrt(LAM / (2 - LAM) * (1 - (1 - LAM) ** (2 * t)))
        za = z[alive]
        up, lo = za - p0 > h, p0 - za > h
        out = up | lo
        rl[alive[out]] = t
        hit[alive[up]] = 1
        hit[alive[lo & ~up]] = -1
        alive = alive[~out]
        if alive.size == 0:
            break
    return rl, hit


def summarize(rl, hit):
    R = len(rl)
    return {"R": R, "ARL": rl.mean(), "SE": rl.std(ddof=1) / math.sqrt(R), "SDRL": rl.std(ddof=1),
            "Q10": np.quantile(rl, 0.10), "MRL": np.median(rl), "Q90": np.quantile(rl, 0.90),
            "lower_share": (hit == -1).mean(), "capped": int((hit == 0).sum())}
