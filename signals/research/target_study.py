"""年化 16%–17% 又稳健，历史上有没有（2026-12-25）。策略和参数写死再跑，不调参。

用法：python signals/research/target_study.py --data <FRED 和 French 原始文件目录>

1990-06 起，纳指 100 不含股息，美股大盘含股息。看到信号后隔一天按收盘价成交，每次买卖按成交额扣 0.1%。
空仓部分拿 3 个月国库券；借钱的部分付国库券利率 + 1.5%。
波动目标：每周最后一个交易日看预测引擎的 20 日波动，仓位 = 目标波动 ÷ 预测波动，不超过上限，和现有仓位差 10 个百分点以上才动。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from forecast import models as M                                      # noqa: E402
from signals.research.signal_study import COST, fred, french_daily, keys, load   # noqa: E402

START, SPREAD = "1990-06-01", 0.015 / 252


def vol_target(sig: pd.Series, target: float, cap: float) -> pd.Series:
    wk = np.zeros(len(sig), bool)
    wk[M.weekly_positions(sig.index)] = True
    w, out = 1.0, []
    for s, k in zip(sig.to_numpy(), wk):
        if k and np.isfinite(s):
            x = min(cap, target / s)
            w = x if abs(x - w) > 0.10 else w
        out.append(w)
    return pd.Series(out, sig.index)


def simulate(r: pd.Series, w: pd.Series, rf: pd.Series) -> pd.Series:
    w = w.reindex(r.index).ffill().shift(2).fillna(1.0)
    return w * r + (1 - w).clip(lower=0) * rf - (w - 1).clip(lower=0) * (rf + SPREAD) - w.diff().abs().fillna(0) * COST


def stats(x: pd.Series) -> dict:
    eq = (1 + x).cumprod()
    m = eq.resample("ME").last()
    r10 = (m / m.shift(120)) ** 0.1 - 1
    r5 = (m / m.shift(60)) ** 0.2 - 1
    under = eq < eq.cummax()
    run = under.groupby((~under).cumsum()).sum().max() / 252
    cg = lambda a, b: (1 + x[a:b]).prod() ** (252 / len(x[a:b])) - 1    # noqa: E731
    dd = lambda a, b: (lambda e: (e / e.cummax() - 1).min())((1 + x[a:b]).cumprod())   # noqa: E731
    return {"年化": cg("1990", "2026"), "最大回撤": dd("1990", "2026"), "90-09 年化": cg("1990", "2009"), "10-26 年化": cg("2010", "2026"), "10-26 回撤": dd("2010", "2026"),
            "2000-26 年化": cg("2000", "2026"), "最差 5 年": r5.min(), "最差 10 年": r10.min(), "10 年 ≥16%": (r10.dropna() >= 0.16).mean(), "最长没回本（年）": run}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    raw = Path(ap.parse_args().data)
    D = load(raw)
    ret, rf, c = D["ret"].loc[START:], D["rf"].loc[START:], D["ndx"]
    nl = np.log(c).diff().dropna()
    iv = fred(raw, "VXNCLS").combine_first(fred(raw, "VIXCLS"))
    f = M.variance_models(nl.to_numpy(), iv.reindex(nl.index).ffill(limit=3).to_numpy(float), (20,))[20]
    var = np.where(np.isnan(f["combo"]), f["ewma"], f["combo"])
    vol = pd.Series(np.sqrt(var * 252 / 20), nl.index)
    on = keys(D, 0.25)[2]
    ma = c > c.rolling(200).mean()
    one = pd.Series(1.0, c.index)
    N, C, U = ret["NDX"], ret["CORE"], ret["US"]
    S = {"纳指 100%": (N, one), "大盘 100%": (U, one), "65/35（现在的核心仓）": (C, one),
         "65/35 + 两把钥匙卖一半": (C, 1 - 0.5 * on.astype(float)), "65/35 八成仓 + 两成国债": (C, one * 0.8),
         "纳指 + 两把钥匙卖一半": (N, 1 - 0.5 * on.astype(float)), "纳指 + 两把钥匙全卖": (N, 1 - on.astype(float)),
         "纳指 + 跌破 200 日线全卖": (N, ma.astype(float)),
         "纳指 波动目标 20%，不加杠杆": (N, vol_target(vol, 0.20, 1.0)), "纳指 波动目标 25%，最多 1.5 倍": (N, vol_target(vol, 0.25, 1.5)),
         "纳指 固定 1.25 倍": (N, one * 1.25), "纳指 200 日线上 1.5 倍、线下国债": (N, ma.astype(float) * 1.5)}
    T = pd.DataFrame({k: stats(simulate(r, w, rf)) for k, (r, w) in S.items()}).T
    T.round(6).to_csv(Path(__file__).with_name("target_rules.csv"))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(T.to_string(formatters={k: ("{:.1f}".format if "没回本" in k else "{:.1%}".format) for k in T}))
    p = N
    for a in ("1990", "1995", "2000", "2005", "2010", "2015", "2020"):
        x = p[a:]
        print("纳指从", x.index[0].date(), "起持有到现在：", f"{(1 + x).prod() ** (252 / len(x)) - 1:.1%}")
    m = (1 + p).cumprod().resample("ME").last()
    r10 = ((m / m.shift(120)) ** 0.1 - 1).dropna()
    print("纳指任意 10 年：中位", f"{r10.median():.1%}", "≥15%", f"{(r10 >= .15).mean():.0%}", "≥16%", f"{(r10 >= .16).mean():.0%}", "亏钱", f"{(r10 < 0).mean():.0%}")
    # 红队：只有“波动目标 + 杠杆”到了 16%，换参数、加成本、换市场再试
    R = []
    for tg in (0.20, 0.25, 0.30):
        for cap in (1.0, 1.25, 1.5, 2.0):
            x = stats(simulate(N, vol_target(vol, tg, cap), rf))
            R.append({"目标波动": tg, "上限": cap} | {k: x[k] for k in ("年化", "最大回撤", "90-09 年化", "10-26 年化", "10-26 回撤")})
    R = pd.DataFrame(R)
    R.round(6).to_csv(Path(__file__).with_name("target_robust.csv"), index=False)
    print(R.to_string(index=False, formatters={k: "{:.1%}".format for k in R if k not in ("目标波动", "上限")}))
    w0 = vol_target(vol, 0.25, 1.5)
    slow = w0.reindex(N.index).ffill().shift(7).fillna(1.0)
    y = slow * N + (1 - slow).clip(lower=0) * rf - (slow - 1).clip(lower=0) * (rf + 2 * SPREAD) - slow.diff().abs().fillna(0) * 3 * COST
    print("晚一周成交、借钱成本 +3%、交易成本 3 倍：", {k: f"{v:.1%}" for k, v in stats(y).items() if k in ("年化", "最大回撤", "10-26 年化")})
    wn = w0.reindex(N.index)
    print("平均仓位", f"{wn.mean():.2f}", "超过 1 倍的时间", f"{(wn > 1.01).mean():.0%}", "每年调仓", round((wn.diff().abs() > 0).sum() / (len(wn) / 252), 1), "现在", round(float(w0.iloc[-1]), 2), "预测波动", f"{vol.iloc[-1]:.1%}")
    us = np.log1p(french_daily(raw)["mkt"]).dropna()
    fu = M.variance_models(us.to_numpy(), None, (20,))[20]
    vu = pd.Series(np.sqrt(np.where(np.isnan(fu["combo"]), fu["ewma"], fu["combo"]) * 252 / 20), us.index)
    ru, rfu = np.expm1(us), french_daily(raw)["rf"].reindex(us.index)
    for a, b in (("1931", "1949"), ("1950", "1969"), ("1970", "1989"), ("1990", "2009"), ("2010", "2026")):
        q = [simulate(ru[a:b], w, rfu[a:b]) for w in (pd.Series(1.0, us.index), vol_target(vu, 0.175, 1.5), vol_target(vu, 0.175, 1.0))]
        g = [((1 + x).prod() ** (252 / len(x)) - 1, (lambda e: (e / e.cummax() - 1).min())((1 + x).cumprod())) for x in q]
        print(f"美股大盘 {a}-{b}：持有 {g[0][0]:.1%} / {g[0][1]:.0%}；波动目标 1.5 倍 {g[1][0]:.1%} / {g[1][1]:.0%}；不加杠杆 {g[2][0]:.1%} / {g[2][1]:.0%}")
    fv = lambda r, n: ((1 + r) ** n - 1) / r                            # noqa: E731
    print("每年投 1 份，10 年后：", {r: round(fv(r, 10), 1) for r in (0.12, 0.135, 0.15, 0.165)}, "16.5% 对 13.5%", round(fv(.165, 10) / fv(.135, 10) - 1, 3), "5 年", round(fv(.165, 5) / fv(.135, 5) - 1, 3))


if __name__ == "__main__":
    main()
