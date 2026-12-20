"""ขั้น 3: ARL0/ARL1 ของสองแขนบนสเปกและภาพชุดเดียวกับน็อต

สเปกอ่านจาก ewma_params.npz ของน็อต (P0, L) ไม่จูน L ใหม่; λ = 0.1, n = 100, สองด้าน ขีดแปรตาม t, Z0 = P0
p1 = 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20
แขน
  not      : 0/1 = pred_label ของน็อต; กลุ่ม 100 ภาพ แต่ละภาพเป็นภาพตำหนิด้วยความน่าจะเป็น p (P0 ตอนปกติ, p1 ตอนเลื่อน)
             แล้วหยิบ 0/1 จาก pool ภาพ test ตามป้ายจริง (เท่ากับวิธีในไฟล์ 2 และ 4 ของน็อต)
  dee_same : 0/1 = คะแนนของดีเกิน T; สุ่มแบบเดียวกับ not ทุกขั้น
  dee_d0   : 0/1 = คะแนนของดีเกิน T; ตอนปกติไม่มีภาพตำหนิ, ตอนเลื่อน d = (p1 - P0)/(TPR - P0)
  T = สถิติอันดับ k = ceil((1 - P0)(N + 1)) ของคะแนน calib (ภาพปกติในชุดตั้ง T เกิน T สัดส่วนราว P0)
ตรวจ: ทุกแถวเทียบกับลูกโซ่มาร์คอฟที่ p ที่เกิดจริง (คอลัมน์ ARL_markov_at_p_eff)
หน่วย ARL = กลุ่ม (กลุ่มละ 100 ภาพ) ผลเป็นผลจำลองที่สุ่มภาพแบบอิสระ

ใช้: python 3_two_arms.py --scores scores/p2-notset-scores-2026-12-20-v1.csv
                          --not-csv resnet18_output/csv/tsfabrics_resnet18_01.csv
                          --not-npz resnet18_output/ewma_params.npz --out results
เร็วขึ้นตอนทดลอง: --quick (รอบน้อยลง ใช้ดูว่ารันผ่าน ไม่ใช้รายงาน)
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ewmap_core import LAM, N, simulate, summarize
from markov import arl_chain

P1S = [0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
SEED = 20261222


def make_draw(nrm, dfx, d):
    Nn, Nd = len(nrm), len(dfx)

    def draw(rng, m):
        mask = rng.random((m, N)) < d
        x = nrm[rng.integers(0, Nn, (m, N))]
        x[mask] = dfx[rng.integers(0, Nd, (m, N))[mask]]
        return x.mean(axis=1)
    return draw


def main():
    ap = argparse.ArgumentParser()
    for k in ("scores", "not-csv", "not-npz"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    R0, R1, RADV = (2_000, 500, 100) if a.quick else (100_000, 20_000, 1_000)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    z = np.load(a.not_npz)
    P0, L = float(z["P0"]), float(z["L"])
    nc = pd.read_csv(a.not_csv)
    sc = pd.read_csv(a.scores)
    calib = np.sort(sc.loc[sc.role == "calib", "score"].to_numpy())
    te = sc[sc.role == "test"]
    chk = te.merge(nc[["sequence", "image_name", "true_label"]], on=["sequence", "image_name"], suffixes=("", "_n"))
    assert len(chk) == len(nc) == len(te) and (chk.true_label == chk.true_label_n).all(), "ภาพ test ของสองแขนไม่ตรงกัน"
    k = math.ceil((1 - P0) * (len(calib) + 1))
    T = calib[k - 1]

    pn = nc.loc[nc.true_label == 0, "pred_label"].to_numpy(np.int8)
    pdf = nc.loc[nc.true_label == 1, "pred_label"].to_numpy(np.int8)
    xh = (te.loc[te.true_label == 0, "score"].to_numpy() > T).astype(np.int8)
    xd = (te.loc[te.true_label == 1, "score"].to_numpy() > T).astype(np.int8)
    arms = {"not": (pn, pdf, P0), "dee_same": (xh, xd, P0), "dee_d0": (xh, xd, 0.0)}

    rows, meta_arms = [], {}
    for ai, (name, (nrm, dfx, d0)) in enumerate(arms.items()):
        FPR, TPR = nrm.mean(), dfx.mean()
        meta_arms[name] = {"FPR": float(FPR), "TPR": float(TPR), "d0": d0, "p_in": float((1 - d0) * FPR + d0 * TPR)}
        cases = [("ARL0", None, d0)] + [("ARL1", p1, (p1 - P0) / (TPR - P0) if name == "dee_d0" else p1) for p1 in P1S]
        for ci, (kind, p1, d) in enumerate(cases):
            peff = (1 - d) * FPR + d * TPR
            for R in ((R0 if kind == "ARL0" else R1), RADV):
                s = summarize(*simulate(P0, L, make_draw(nrm, dfx, d), R, SEED + 1000 * ai + 10 * ci + (R == RADV)))
                ch = arl_chain(P0, peff, LAM, L, "two", 4001) if R != RADV else np.nan
                rows.append({"arm": name, "kind": kind, "p1_nominal": p1, "d_defect_share": d, "p_eff": peff, **s,
                             "ARL_markov_at_p_eff": ch})
            r = rows[-2]
            print(f"{name} {kind} p1={p1} p_eff={peff:.5f} ARL={r['ARL']:.3f}±{r['SE']:.3f} markov={r['ARL_markov_at_p_eff']:.3f} ({time.time()-t0:.0f}s)", flush=True)

    per_seq = {q: {"n": int(len(g)), "defect": int(g.true_label.sum()),
                   "normal_exceed": float((g.score[g.true_label == 0] > T).mean()),
                   "defect_exceed": float((g.score[g.true_label == 1] > T).mean()) if g.true_label.sum() else None}
               for q, g in te.groupby("sequence")}
    pd.DataFrame(rows).to_csv(out / "two_arms_arl.csv", index=False)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    meta = {"P0": P0, "L": L, "lam": LAM, "n": N, "p1": P1S, "T": float(T), "k": k,
            "calib_exceed": float((calib > T).mean()), "R": [R0, R1, RADV], "seed_base": SEED, "quick": a.quick,
            "arms": meta_arms, "per_sequence_dee": per_seq,
            "sha256": {"scores": sha(a.scores), "not_csv": sha(a.not_csv), "not_npz": sha(a.not_npz)},
            "numpy": np.__version__, "seconds": round(time.time() - t0)}
    (out / "two_arms_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print("บันทึก", out / "two_arms_arl.csv", "และ", out / "two_arms_meta.json")


if __name__ == "__main__":
    main()
