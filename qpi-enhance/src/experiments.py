"""Held-out synthetic comparison and ablation: python -m src.experiments"""
import json, numpy as np
from src.pipeline import CFG, ROOT, run, synth
from src.enhance import MODEL

def main(n=20):
    rows = {}
    for seed in range(2000, 2000+n):
        stack, z, phi = synth(seed)
        r = run(stack, z, ref=phi, model=MODEL if MODEL.exists() else None)
        cases = dict(r["metrics"])
        cases["TIE with registration"] = run(stack, z, {**CFG, "register": True}, phi)["metrics"]["TIE"]
        for k, v in cases.items(): rows.setdefault(k, []).append(v)
    out = {k: {m: [float(np.mean([x[m] for x in v])), float(np.std([x[m] for x in v]))] for m in v[0]} for k, v in rows.items()}
    (ROOT/"results").mkdir(exist_ok=True)
    (ROOT/"results/synthetic_experiments.json").write_text(json.dumps({"config": CFG, "test_seeds": [2000, 2000+n-1], "mean_std": out}, indent=2))
    for k, v in out.items(): print(f"{k:24s} RMSE {v['rmse_rad'][0]:.4f}±{v['rmse_rad'][1]:.4f} SSIM {v['ssim'][0]:.3f} PSNR {v['psnr_db'][0]:.1f}")

if __name__ == "__main__": main()
