"""出大事以后撤退，有没有用（2026-12-25）。规则写死再跑，不调参。

用法：python signals/research/exit_study.py --data <FRED 原始文件目录>

标的：纳指 100（不含股息），1990-06 起（VIX 从 1990 年开始）。当天收盘看到警报，下一个交易日收盘卖出；解除后同样隔一天买回。
空仓期间拿 3 个月国库券利率，每次买或卖扣 0.1%。
警报：单日 ≤ −4%；5 日 ≤ −7%；VIX 收盘 ≥ 30；以上任意一条（= 现在的“大事提醒”）；跌破 200 日线；
      模型报的“一个月后跌超 5%”概率 ≥ 25%（平时约 14%）。
解除：前四种看 VIX 回到 20 以下；200 日线看站回线上；模型看概率回到 15% 以下。另外都试一种“固定空仓 20 个交易日”。
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from forecast import models as M                                      # noqa: E402
from signals.research.signal_study import COST, SINCE, fred           # noqa: E402


def model_prob(r: pd.Series, iv: pd.Series, h: int = 20, x: float = -0.05) -> pd.Series:
    """每天收盘后的“h 日后跌超 x”概率，和实盘 fhs_c 同一算法。"""
    rr, d, n = r.to_numpy(), r.index, len(r)
    f = M.variance_models(rr, iv.reindex(d).ffill(limit=3).to_numpy(float), (h,))[h]["combo"]
    mu, wk = np.cumsum(rr) / np.arange(1, n + 1), M.weekly_positions(d)
    R, fw, out = M.fwd_sum(rr, h)[wk], f[wk], np.full(n, np.nan)
    ok = ~np.isnan(fw) & ~np.isnan(R)
    for t in range(n):
        j = ok & (wk + h <= t)
        if j.sum() >= M.MIN_PAST and np.isfinite(f[t]):
            z = (R[j] - mu[t] * h) / np.sqrt(fw[j])
            out[t] = np.mean(mu[t] * h + math.sqrt(f[t]) * z <= math.log1p(x))
    return pd.Series(out, d)


def path(alarm: np.ndarray, clear: np.ndarray | None, hold: int | None) -> np.ndarray:
    """每天收盘后要不要持有（True = 持有）。hold = 固定空仓天数；否则等解除。"""
    inv, left, out = True, 0, np.ones(len(alarm), bool)
    for t in range(len(alarm)):
        if inv and alarm[t]:
            inv, left = False, hold or 0
        elif not inv:
            left -= 1
            if alarm[t] and hold:
                left = hold
            elif (hold and left <= 0) or (not hold and clear[t]):
                inv = True
        out[t] = inv
    return out


def perf(eq: pd.Series) -> tuple[float, float]:
    return float((eq.iloc[-1] / eq.iloc[0]) ** (252 / (len(eq) - 1)) - 1), float((eq / eq.cummax() - 1).min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    raw = Path(ap.parse_args().data)
    c = fred(raw, "NASDAQ100").dropna()
    r = c.pct_change().dropna()
    vix = fred(raw, "VIXCLS").reindex(c.index).ffill(limit=3)
    iv = fred(raw, "VXNCLS").dropna().combine_first(fred(raw, "VIXCLS").dropna())
    prob = model_prob(np.log1p(r), iv).reindex(c.index)
    ma = c.rolling(200).mean()
    d1, d5 = c.pct_change(), c.pct_change(5)
    big = (d1 <= -0.04) | (d5 <= -0.07) | (vix >= 30)
    A = {"单日 ≤ −4%": (d1 <= -0.04, vix < 20), "5 日 ≤ −7%": (d5 <= -0.07, vix < 20), "VIX ≥ 30": (vix >= 30, vix < 20),
         "任意一条": (big, vix < 20), "跌破 200 日线": (c < ma, c > ma), "模型概率 ≥ 25%": (prob >= 0.25, prob <= 0.15)}
    rf = (fred(raw, "DTB3") / 100 / 252).reindex(c.index).ffill().fillna(0)
    w = c.index >= SINCE
    rows = []
    for name, (al, cl) in A.items():
        for how, hold in (("等解除", None), ("空仓 20 天", 20)):
            pos = pd.Series(path(al.to_numpy()[w], cl.to_numpy()[w], hold), c.index[w])
            held = pos.shift(2, fill_value=True)                       # t 收盘看到，t+1 收盘成交，t+2 起生效
            ret = np.where(held, d1[w], rf[w]) - COST * (held != held.shift(1, fill_value=True))
            eq = pd.Series(np.cumprod(1 + np.nan_to_num(ret)), pos.index)
            p, ex = c[w], []
            h = held.to_numpy()
            out_at = np.where(~h & np.r_[True, h[:-1]])[0] - 1
            for s in out_at:
                e = next((k for k in range(s + 1, len(h)) if h[k]), len(h))
                e = min(e - 1, len(h) - 1)
                ex.append((p.index[s], p.index[e], p.iloc[e] / p.iloc[s] - 1))
            x = np.array([k[2] for k in ex])
            row = {"警报": name, "解除": how, "次数": len(x), "买回更便宜": (x < 0).mean(), "中位": np.median(x), "空仓天数占比": 1 - h.mean()}
            for lab, a, b in (("全期", "1990", "2026"), ("1990-2009", "1990", "2009"), ("2010-2026", "2010", "2026")):
                g, b0 = eq[a:b], p[a:b]
                (k1, m1), (k0, m0) = perf(g), perf(b0)
                row.update({f"{lab} 年化": k1, f"{lab} 持有": k0, f"{lab} 回撤": m1, f"{lab} 持有回撤": m0})
            rows.append(row)
    T = pd.DataFrame(rows)
    T.round(6).to_csv(Path(__file__).with_name("exit_rules.csv"), index=False)
    pd.set_option("display.width", 260, "display.max_columns", 40)
    f = {k: "{:.0%}".format for k in T.columns if k not in ("警报", "解除", "次数")} | {k: "{:.1%}".format for k in T.columns if "年化" in k or k.endswith("持有")}
    print(T.to_string(index=False, formatters=f))

    # 每次大跌（从高点算 ≥ 20%）：警报响的时候已经跌了多少，之后还跌多少
    p, res = c[w], []
    peak, i = 0, 0
    P = p.to_numpy()
    while i < len(P):
        if P[i] >= P[peak]:
            peak = i
        elif P[i] <= 0.8 * P[peak]:
            nxt = next((k for k in range(i, len(P)) if P[k] >= P[peak]), len(P))
            # 一轮大跌：到收复高点为止
            tr = peak + int(np.argmin(P[peak:nxt]))
            rec = {"高点": p.index[peak].date(), "低点": p.index[tr].date(), "最大跌幅": P[tr] / P[peak] - 1, "交易日": tr - peak}
            for nm in ("任意一条", "跌破 200 日线", "模型概率 ≥ 25%"):
                a = A[nm][0][w].to_numpy()
                k = next((k for k in range(peak + 1, tr + 1) if a[k]), None)
                if k is not None:
                    s = min(k + 1, len(P) - 1)
                    rec[nm] = f"{p.index[k].date()} 已跌 {P[s] / P[peak] - 1:.0%}，之后还跌 {P[tr] / P[s] - 1 if tr > s else 0:.0%}"
            rec["高点当周模型概率"] = prob[w].iloc[peak]
            res.append(rec)
            peak = i = nxt if nxt < len(P) else len(P)
            continue
        i += 1
    print(pd.DataFrame(res).to_string(index=False))
    # 最好和最差的单日挨得多近
    x = d1[w].dropna()
    best, worst = x.nlargest(20).index, x.nsmallest(20).index
    pos_ = {d: i for i, d in enumerate(x.index)}
    near = sum(any(abs(pos_[b] - pos_[q]) <= 20 for q in worst) for b in best)
    print("最好的 20 个单日里，前后 20 个交易日内出现过最差 20 日之一的：", near, "| 最好 20 日时 VIX 中位", vix[best].median())
    y = big[w] & ~big[w].shift(1, fill_value=False)
    fw = c.shift(-20) / c.shift(-1) - 1
    f3 = c.shift(-65) / c.shift(-1) - 1
    ev = [d for d in y[y].index]
    keep, last = [], None
    for d in ev:
        if last is None or pos_[d] - last > 20:
            keep.append(d)
            last = pos_[d]
    g, g3 = fw[keep].dropna(), f3[keep].dropna()
    allw, all3 = fw[w].dropna(), f3[w].dropna()
    print(f"“大事”警报 {len(keep)} 次（间隔 >20 天）：之后 1 个月上涨 {(g > 0).mean():.0%}（平时 {(allw > 0).mean():.0%}），跌超 5% {(g <= -.05).mean():.0%}（{(allw <= -.05).mean():.0%}），涨超 5% {(g >= .05).mean():.0%}（{(allw >= .05).mean():.0%}），中位 {g.median():+.1%}（{allw.median():+.1%}）")
    print(f"3 个月上涨 {(g3 > 0).mean():.0%}（{(all3 > 0).mean():.0%}），跌超 10% {(g3 <= -.10).mean():.0%}（{(all3 <= -.10).mean():.0%}）")
    print("模型概率（一个月后跌超 5%）：", {str(d)[:10]: round(float(prob.asof(pd.Timestamp(d))), 2) for d in ("2008-08-29", "2008-09-15", "2008-10-10", "2020-02-19", "2020-02-24", "2020-02-28", "2020-03-12", "2022-01-03", "2022-05-09", "2025-02-19", "2025-04-03", "2025-04-04", "2026-10-06", "2026-10-20", "2026-11-20", "2026-12-24")})


if __name__ == "__main__":
    main()
