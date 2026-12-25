"""“两把钥匙卖一半”是不是过拟合？逐条检验外部盲审提出的质疑（2026-12-25）。规则写死再跑。

用法：python signals/research/review_study.py --data <FRED 和 French 原始文件目录>

1. 换参数：均线 8/10/12 个月 × 信用阈值 0.15/0.25/0.35/0.50；去掉就业（Sahm）；去掉信用；只看均线。
2. 样本外：同一条规则搬到 1927–1986 年的美股大盘。那时没有 10 年国债利差，用穆迪 Baa − Aaa，
   阈值取“1987 年以来超过它的月份比例，和现行阈值一样”的那个数，不看 1986 年以前的结果。
3. 对一直在加钱的人：起步资金 = 1 年的新增投入，每月投 1/12，看 3、5、10 年后的总额是投入本金的几倍。
4. 一次性投入，持有 3、5、10 年亏钱的比例和最差结果。
5. 掺两成 10 年期美债（收益率来自 T10Y3M + 3 个月国库券，1982 年起）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from signals.research.signal_study import COST, french_daily, fred, load, month_key   # noqa: E402


def two_keys(trend: pd.Series, macro: pd.Series) -> pd.Series:
    on, act = [], False
    for t, m in zip(trend.to_numpy(), macro.reindex(trend.index).fillna(False).to_numpy()):
        act = True if (t and m) else (False if act and not t else act)
        on.append(act)
    return pd.Series(on, trend.index)


def run(ret: pd.Series, rf: pd.Series, on: pd.Series, frac: float) -> pd.Series:
    w = on.reindex(ret.index).ffill().shift(2).fillna(False).astype(float)
    return (1 - frac * w) * ret + frac * w * rf - frac * w.diff().abs().fillna(0) * COST


def cd(x: pd.Series) -> tuple[float, float]:
    e = (1 + x).cumprod()
    return float(e.iloc[-1] ** (252 / len(x)) - 1), float((e / e.cummax() - 1).min())


def fmt(x):
    return "{:5.1%} / {:4.0%}".format(*cd(x))


def dca(x: pd.Series, new: pd.Series, years: int) -> pd.Series:
    """new = 触发期间新钱买的东西（现行规则：只买大盘），用同一条净值近似成跟着组合走。"""
    m = (1 + x).cumprod().resample("ME").last().to_numpy()
    d = (1 + x).cumprod().resample("ME").last().index
    n, out = 12 * years, {}
    for s in range(len(m) - n):
        g = m[s + n] / m[s:s + n]
        out[d[s]] = (g[0] + g.sum() / 12) / (1 + years)
    return pd.Series(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    raw = Path(ap.parse_args().data)
    D = load(raw)
    ret, rf, c = D["ret"].loc["1987":], D["rf"].loc["1987":], D["ndx"]
    core, gap, sahm = ret["CORE"], D["baa_gap"].reindex(c.index), D["sahm"].reindex(c.index)
    P = (("1987-2026", "1987", "2026"), ("1987-2009", "1987", "2009"), ("2010-2026", "2010", "2026"))
    show = lambda name, x: print(f"{name:26s}" + "  ".join(f"{fmt(x[a:b])}" for _, a, b in P))     # noqa: E731
    print("年化 / 最大回撤".ljust(24), "  ".join(p[0].ljust(13) for p in P))
    show("65/35 一直持有", core)
    base = two_keys(month_key(c), (gap >= 0.25) | (sahm >= 0.5))
    show("现行两把钥匙，卖一半", run(core, rf, base, 0.5))
    grid = []
    for n in (8, 10, 12):
        for th in (0.15, 0.25, 0.35, 0.50):
            x = run(core, rf, two_keys(month_key(c, n), (gap >= th) | (sahm >= 0.5)), 0.5)
            grid.append({"均线月数": n, "信用阈值": th} | {f"{k} {q}": v for k, a, b in P for q, v in zip(("年化", "回撤"), cd(x[a:b]))})
    G = pd.DataFrame(grid)
    G.round(6).to_csv(Path(__file__).with_name("review_grid.csv"), index=False)
    print("12 组参数：全期年化 {:.1%}–{:.1%}，回撤 {:.0%} 到 {:.0%}；2010 年后年化 {:.1%}–{:.1%}".format(
        G["1987-2026 年化"].min(), G["1987-2026 年化"].max(), G["1987-2026 回撤"].max(), G["1987-2026 回撤"].min(), G["2010-2026 年化"].min(), G["2010-2026 年化"].max()))
    show("去掉就业，只看均线+信用", run(core, rf, two_keys(month_key(c), gap >= 0.25), 0.5))
    show("去掉信用，只看均线+就业", run(core, rf, two_keys(month_key(c), sahm >= 0.5), 0.5))
    show("只看均线，卖一半", run(core, rf, month_key(c), 0.5))

    # 样本外：1927–1986 美股大盘
    ff = french_daily(raw)
    mkt, rfl = ff["mkt"], ff["rf"]
    idx = (1 + mkt).cumprod()
    q = fred(raw, "BAA") - fred(raw, "AAA")
    g2 = (q - q.rolling(12).mean()).dropna()
    m1 = gap.resample("ME").last().loc["1987":].dropna()
    share = float((m1 >= 0.25).mean())
    th2 = float(g2.loc["1987":].quantile(1 - share))
    mac = g2.copy()
    mac.index = mac.index + pd.DateOffset(months=1)                       # 月均值下个月才知道
    mac = (mac.reindex(idx.index.union(mac.index)).ffill().reindex(idx.index) >= th2)
    print(f"\n样本外（美股大盘，Baa−Aaa 阈值 {th2:.2f}，1987 年后超过它的月份 {share:.0%}）")
    on2 = two_keys(month_key(idx), mac)
    for a, b in (("1927-06", "1945"), ("1946", "1965"), ("1966", "1986"), ("1927-06", "1986"), ("1987", "2026")):
        x, w = mkt[a:b], on2[a:b].astype(int)
        print(f"  {a[:4]}–{b}：持有 {fmt(x)}；卖一半 {fmt(run(mkt, rfl, on2, .5)[a:b])}；全卖 {fmt(run(mkt, rfl, on2, 1.)[a:b])}；只看均线卖一半 {fmt(run(mkt, rfl, month_key(idx), .5)[a:b])}；触发 {int((w.diff() == 1).sum())} 次")

    half = run(core, rf, base, 0.5)
    print("\n一直加钱（起步 1 年 + 每月 1/12），期末 ÷ 投入本金")
    for y in (3, 5, 10):
        A, B = dca(core, core, y), dca(half, half, y)
        for nm, s in (("持有", A), ("卖一半", B)):
            print(f"  {y:2d} 年 {nm:4s} 最差 {s.min():.2f}  最差一成 {s.quantile(.1):.2f}  中位 {s.median():.2f}  最好一成 {s.quantile(.9):.2f}  亏钱 {(s < 1).mean():.0%}")
        print(f"        卖一半更多的窗口 {(B > A).mean():.0%}，2005 年后开始的 {(B > A)['2005':].mean():.0%}")
    print("\n一次性投入")
    for y in (3, 5, 10):
        for nm, s in (("持有", core), ("卖一半", half)):
            e = (1 + s).cumprod().resample("ME").last()
            z = (e.shift(-12 * y) / e).dropna()
            print(f"  {y:2d} 年 {nm:4s} 亏钱 {(z < 1).mean():.0%}  最差 {z.min() - 1:.0%}  中位 {z.median() ** (1 / y) - 1:.1%}/年")

    y10 = (fred(raw, "T10Y3M") + fred(raw, "DGS3MO")).dropna() / 100
    dur = (1 - (1 + y10 / 2) ** -20) / y10
    bond = (y10.shift(1) / 252 - dur.shift(1) * y10.diff() + 0.5 * 75 * y10.diff() ** 2).reindex(core.index).fillna(0)
    print("\n10 年美债 2022 年：", f"{(1 + bond['2022']).prod() - 1:.1%}（NYU Stern 表里是 −17.8%）")
    show("10 年美债", bond)
    for k in (0.2, 0.4):
        show(f"{1 - k:.0%} 核心 + {k:.0%} 10 年美债", (1 - k) * core + k * bond)
        show(f"  同上，触发时核心卖一半", (1 - k) * half + k * bond)
    n0 = c.loc["2000-03-27"]
    print("\n纳指 2000-03-27 买入到", c.index[-1].date(), f"年化 {(c.iloc[-1] / n0) ** (365.25 / (c.index[-1] - pd.Timestamp('2000-03-27')).days) - 1:.1%}；近 10 年 {(c.iloc[-1] / c.asof(c.index[-1] - pd.DateOffset(years=10))) ** 0.1 - 1:.1%}")


if __name__ == "__main__":
    main()
