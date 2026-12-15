"""ANALYSIS ONLY — effective donor pool size of the qdm draws: per target year, N_eff = 1 / sum p^2 over pool rows
(training (scenario, year) donors), and the actual number of distinct donor rows among the R = 243 draws."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
import run_roggi as R
import full_loso as FL
from climx import sampler as S
import run_tformer as T
P = R.prepare(Path("data/lite"))
for fold in ("ssp126", "ssp370", "ssp585"):
    train = [s for s in ("ssp126", "ssp370", "ssp585") if s != fold]
    ctx, _ = R.fold_context(P, fold, train, T.TAUS)
    pool = S.build_pool(ctx, P["so2"])
    cfg = dict(T.PANGOLIN, n=243)
    p, _ = __import__("run_roggi").arm_probs(cfg, ctx, pool, P) if hasattr(R, "arm_probs") else FL.RS.arm_probs(cfg, ctx, pool, P)
    neff = 1.0 / (p ** 2).sum(1)
    draws = S.draw(p, 243, 0)
    distinct = np.array([len(np.unique(d)) for d in draws]) if draws.ndim == 2 and draws.shape[0] == 86 else \
        np.array([len(np.unique(draws[:, y])) for y in range(86)])
    print(f"{fold}: pool rows {p.shape[1]}; N_eff per year median {np.median(neff):.1f} (min {neff.min():.1f}, max {neff.max():.1f}); "
          f"distinct donors in 243 draws median {np.median(distinct):.0f} (min {distinct.min()})", flush=True)
