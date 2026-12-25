"""涨跌概率该用哪种算法（2026-12-25）。候选、参数和上线规则都在跑之前写死，跑完不改。

用法：python forecast/research/updown_study.py --data <FRED 和 French 原始文件目录>

口径：每周最后一个交易日出一次预测，只用当天以前已经结束的窗口；期限 5、20、65、250 个交易日。
标的：纳指 100（FRED，1986 起，不含股息）；美股全市场（French 日度因子，1926 起，含股息）。

上涨概率的候选
- base ：到当时为止的历史频率（对照）
- fhs  ：预测引擎同一套波动预测 + 过去标准化收益的经验分布（和引擎的收益区间同源）
- cond ：引擎 v1.0 正在记录的做法，波动三分位 × 200 日线上下的历史频率
- trend：10 个月均线（210 日）上下的历史频率，按有效样本 n/(n+20) 向 base 收缩
- logit：逻辑回归，特征为离 200 日线、12-1 个月动量、波动、离一年高点、5 日涨跌（纳指另加 10 年减 3 个月利差、
         Baa 利差减 12 个月均值）；系数先验 N(0, 0.15²)，重叠窗口按 5/h 降权，每 26 周重估
- avg  ：fhs、trend、logit、base 的平均
大跌、大涨（5 日 ±3%，20 日 ±5%，65 日 ±10%，250 日 ±20%）只比 fhs 和 base。

上线规则（每个期限分别判断）
1. 在两个标的、两个年代（1995–2009、2010–2026）共四格里，Brier 技巧分都 > 0 的算法，取四格平均最高的；
2. 没有的话用 fhs，前提是四格都不比 base 差 1% 以上（它和大跌、大涨的概率出自同一个分布，几个数能对上）；
3. 再不行就用 base。

第二批：五个文献里有名的方向信号，看完第一批结果之后加的，所以门槛更严——四格都 > 0，并且两个标的 1995–2026 全期 t 都 ≥ 2。
每个只放一个特征，用同一套带先验的逻辑回归：vrp（VIX² 减过去 22 日实际方差）、vixp（VIX 在过去 5 年里的分位）、
tom（窗口里月末最后一天和月初前三天的占比）、winter（窗口里 11 月到 4 月的占比）、pres3（窗口里总统任期第三年的占比）。

修订（同日，上线以后）：QQQ 自己的历史从 1999 年开始，fhs 给出的 3 个月上涨概率（76%）明显高于长历史的纳指（68%）。
原因是早年的扩展均值太低，等于把漂移算了两遍。于是加 fhsc：标准化时一律用发布日的均值；再加两个实盘口径的样本
（纳指从 1999-03 起、全市场从 1993-02 起，对应 QQQ 和 SPY 的起点）。上线规则第 2 条改为在实盘口径上判断。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from forecast import models as M                                      # noqa: E402
from signals.research.signal_study import fred, french_daily          # noqa: E402

H = (5, 20, 65, 250)
TAIL = {5: 0.03, 20: 0.05, 65: 0.10, 250: 0.20}
ERAS = {"1995-2009": ("1995-01-01", "2009-12-31"), "2010-2026": ("2010-01-01", "2026-12-31")}
PRIOR_SD, REFIT, SHRINK = 0.15, 26, 20
SECOND = ("vrp", "vixp", "tom", "winter", "pres3")


def logit_fit(X, y, w):
    b = np.zeros(X.shape[1])
    pen = np.r_[1e-6, np.full(X.shape[1] - 1, 1 / PRIOR_SD ** 2)]
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        g = X.T @ (w * (p - y)) + pen * b
        step = np.linalg.solve((X * (w * p * (1 - p))[:, None]).T @ X + np.diag(pen), g)
        b -= step
        if np.abs(step).max() < 1e-8:
            break
    return b


def features(r: pd.Series, extra: dict) -> np.ndarray:
    lp = r.cumsum()
    f = {"d200": lp - np.log(np.exp(lp).rolling(200).mean()), "mom": lp.shift(21) - lp.shift(252),
         "lvol": 0.5 * np.log(pd.Series(M.ewma_var(r.to_numpy()), r.index)), "dd": lp - lp.rolling(252).max(), "rev": lp - lp.shift(5)}
    for k, s in extra.items():
        f[k] = s.reindex(r.index, method="ffill", limit=10)
    return pd.DataFrame(f).to_numpy()


def second_batch(r: pd.Series, vix: pd.Series, h: int) -> dict:
    d, v = r.index, vix.reindex(r.index).ffill(limit=3)
    ym = d.year * 12 + d.month
    first3 = pd.Series(1, d).groupby(ym).cumsum().to_numpy() <= 3
    last = np.r_[ym[1:] != ym[:-1], False]
    ahead = lambda flag: M.fwd_sum(np.asarray(flag, float), h) / h      # noqa: E731  日历事先就知道，不算偷看
    return {"vrp": (v ** 2 - (r ** 2).rolling(22).mean() * 252e4).to_numpy(), "vixp": v.rolling(1260, min_periods=500).rank(pct=True).to_numpy(),
            "tom": ahead(first3 | last), "winter": ahead((d.month >= 11) | (d.month <= 4)), "pres3": ahead(d.year % 4 == 3)}


def run(r: pd.Series, iv: pd.Series | None, extra: dict, vix: pd.Series) -> pd.DataFrame:
    rr, dates = r.to_numpy(), r.index
    n, wk = len(rr), M.weekly_positions(dates)
    P, mu = np.exp(np.cumsum(rr)), np.cumsum(rr) / np.arange(1, n + 1)
    ivv = iv.reindex(dates).ffill(limit=3).to_numpy(float) if iv is not None else None
    F = M.variance_models(rr, ivv, H)
    ma200 = pd.Series(P).rolling(200).mean().to_numpy()
    ma210 = pd.Series(P).rolling(210).mean().to_numpy()
    X = features(r, extra)[wk]
    out = []
    for h in H:
        R = M.fwd_sum(rr, h)[wk]
        f = F[h]["combo"][wk]
        z = (R - mu[wk] * h) / np.sqrt(f)
        up = np.where(np.isnan(R), np.nan, (R > 0).astype(float))
        x = TAIL[h]
        ev = {"up": up, "dn": np.where(np.isnan(R), np.nan, (R <= math.log(1 - x)).astype(float)),
              "bg": np.where(np.isnan(R), np.nan, (R >= math.log(1 + x)).astype(float))}
        abv200, abv210 = P[wk] > ma200[wk], P[wk] > ma210[wk]
        ok210, ok200, okX = ~np.isnan(ma210[wk]), ~np.isnan(ma200[wk]), ~np.isnan(X).any(axis=1)
        beta, last = None, -10 ** 9
        B2, fit = second_batch(r, vix, h), {}
        for i, t in enumerate(wk):
            past = np.where(wk + h <= t)[0]
            pz = past[~np.isnan(z[past])]
            if len(pz) < M.MIN_PAST or np.isnan(f[i]) or not ok210[i] or not okX[i]:
                continue
            row = {"date": dates[t], "h": h, "y_up": up[i], "y_dn": ev["dn"][i], "y_bg": ev["bg"][i]}
            for k in ev:
                row[f"base_{k}"] = ev[k][past].mean()
            s = math.sqrt(f[i])
            zp = z[pz]
            zc = (R[pz] - mu[t] * h) / np.sqrt(f[pz])
            row["fhsc_up"] = (zc > (0 - mu[t] * h) / s).mean()
            row["fhsc_dn"] = (zc <= (math.log(1 - x) - mu[t] * h) / s).mean()
            row["fhsc_bg"] = (zc >= (math.log(1 + x) - mu[t] * h) / s).mean()
            row["R"] = R[i]
            for k, v in (("fhs", zp), ("fhsc", zc)):
                row[f"{k}_q10"], row[f"{k}_q50"], row[f"{k}_q90"] = mu[t] * h + s * np.quantile(v, M.TAUS)
            row["base_q10"], row["base_q50"], row["base_q90"] = np.quantile(R[pz], M.TAUS)
            row["fhs_up"] = (zp > (0 - mu[t] * h) / s).mean()
            row["fhs_dn"] = (zp <= (math.log(1 - x) - mu[t] * h) / s).mean()
            row["fhs_bg"] = (zp >= (math.log(1 + x) - mu[t] * h) / s).mean()
            edges = np.quantile(f[pz], [1 / 3, 2 / 3])
            cell = (np.searchsorted(edges, f[pz]) == np.searchsorted(edges, f[i])) & (abv200[pz] == abv200[i]) & ok200[pz]
            row["cond_up"] = up[pz][cell].mean() if cell.sum() >= M.MIN_CELL else row["base_up"]
            same = past[ok210[past] & (abv210[past] == abv210[i])]
            ne = len(same) * 5 / h
            row["trend_up"] = (ne * up[same].mean() + SHRINK * row["base_up"]) / (ne + SHRINK) if len(same) else row["base_up"]
            tr = past[okX[past]]
            if len(tr) >= 200 and i - last >= REFIT:
                m, sd = X[tr].mean(0), X[tr].std(0)
                beta, last = logit_fit(np.c_[np.ones(len(tr)), (X[tr] - m) / sd], up[tr], np.full(len(tr), 5 / h)), i
            if beta is not None:
                row["logit_up"] = 1 / (1 + math.exp(-float(np.r_[1, np.clip((X[i] - m) / sd, -4, 4)] @ beta)))
                row["avg_up"] = np.mean([row[f"{k}_up"] for k in ("base", "fhs", "trend", "logit")])
            for k, a in B2.items():
                x1 = a[wk]
                tr = past[~np.isnan(x1[past])]
                if np.isnan(x1[i]) or len(tr) < 200:
                    continue
                if k not in fit or i - fit[k][0] >= REFIT:
                    m1, s1 = x1[tr].mean(), max(x1[tr].std(), 1e-9)
                    fit[k] = (i, m1, s1, logit_fit(np.c_[np.ones(len(tr)), (x1[tr] - m1) / s1], up[tr], np.full(len(tr), 5 / h)))
                _, m1, s1, b1 = fit[k]
                row[f"{k}_up"] = 1 / (1 + math.exp(-(b1[0] + b1[1] * min(max((x1[i] - m1) / s1, -4), 4))))
            out.append(row)
    return pd.DataFrame(out)


def hac_t(d: np.ndarray, lag: int) -> float:
    e, n = d - d.mean(), len(d)
    v = e @ e / n + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, min(lag, n - 1) + 1))
    return float(d.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def score(T: pd.DataFrame, name: str) -> list[dict]:
    rows = []
    for era, (a, b) in {"1950-1994": ("1950-01-01", "1994-12-31"), **ERAS, "1995-2026": ("1995-01-01", "2026-12-31")}.items():
        for h in H:
            d = T[(T.h == h) & (T.date >= a) & (T.date <= b)]
            for ev, ms in (("up", ("fhs", "fhsc", "cond", "trend", "logit", "avg", *SECOND)), ("dn", ("fhs", "fhsc")), ("bg", ("fhs", "fhsc"))):
                for m in ms:
                    g = d.dropna(subset=[f"y_{ev}", f"{m}_{ev}"])
                    if len(g) < 250:
                        continue
                    y, p, q = (g[c].to_numpy() for c in (f"y_{ev}", f"{m}_{ev}", f"base_{ev}"))
                    l0, l1 = (q - y) ** 2, (p - y) ** 2
                    rows.append({"asset": name, "era": era, "h": h, "event": ev, "model": m, "n": len(g), "freq": y.mean(),
                                 "skill": 1 - l1.mean() / l0.mean(), "t": hac_t(l0 - l1, math.ceil(2 * h / 5))})
            for m in ("fhs", "fhsc"):                                      # 收益区间：pinball 技巧分和 80% 区间的覆盖率
                g = d.dropna(subset=["R", f"{m}_q10"])
                if len(g) < 250:
                    continue
                L = {k: np.mean([(tau - (g.R < g[f"{k}_{q}"])) * (g.R - g[f"{k}_{q}"]) for q, tau in (("q10", .1), ("q50", .5), ("q90", .9))], axis=0)
                     for k in (m, "base")}
                rows.append({"asset": name, "era": era, "h": h, "event": "range", "model": m, "n": len(g),
                             "freq": ((g.R >= g[f"{m}_q10"]) & (g.R <= g[f"{m}_q90"])).mean(),
                             "skill": 1 - L[m].mean() / L["base"].mean(), "t": hac_t(L["base"] - L[m], math.ceil(2 * h / 5))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    raw = Path(a.data)
    ndx = fred(raw, "NASDAQ100").dropna()
    baa = fred(raw, "BAA10Y").dropna()
    fr = french_daily(raw)
    mkt = np.log1p(fr["mkt"] if "mkt" in fr else fr.iloc[:, 0])
    vxn, vix = fred(raw, "VXNCLS").dropna(), fred(raw, "VIXCLS").dropna()
    extra = {"term": fred(raw, "T10Y3M").dropna(), "cred": baa - baa.rolling(252).mean()}
    rn, rm, iv = np.log(ndx).diff().dropna(), mkt.dropna(), vxn.combine_first(vix)
    T = {"NDX": run(rn, iv, extra, vix), "US": run(rm, vix, {}, vix),
         "NDX99": run(rn["1999-03-10":], iv, extra, vix), "US93": run(rm["1993-01-29":], vix, {}, vix)}
    S = pd.DataFrame(sum((score(t, k) for k, t in T.items()), []))
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        for k, t in T.items():
            t.to_pickle(Path(a.out) / f"{k}.pkl")
        S.round(4).to_csv(Path(a.out) / "scores.csv", index=False)
    pd.set_option("display.width", 200)
    print({k: (str(t.date.min())[:10], str(t.date.max())[:10], len(t)) for k, t in T.items()})
    for ev in ("up", "dn", "bg", "range"):
        q = S[S.event == ev].assign(cell=lambda d: (d.skill * 100).map("{:+.1f}%".format) + " (" + d.t.map("{:+.1f}".format) + ")")
        print("\n", ev, "技巧分 (t)"); print(q.pivot_table(index=["h", "model"], columns=["asset", "era"], values="cell", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
