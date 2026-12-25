"""买卖信号的历史检验：现行规则原样回放，不调参，不挑选阈值。

用法：python signals/research/signal_study.py --data <原始数据目录> [--out signals/playbook.json]

原始数据（都是公开下载，不放进仓库）：
- FRED fredgraph.csv：NASDAQ100、VIXCLS、VXVCLS、BAA10Y、SAHMREALTIME、ICSA、DTB3、SP500
- Ken French：F-F_Research_Data_Factors_daily_CSV.zip（美股市值加权全收益）

输出 signals/playbook.json：signals/build.py 写消息时引用的历史统计。数字只由这个脚本产生，不手填。

口径（全部在看结果之前定好，和 config/ips.yaml 一致；有替代的地方写明）：
- 纳指 100 用价格指数，不含股息（每年约少 0.6–0.9 个百分点）。
- 高收益债利差在 FRED 只剩约 3 年，这里用 Baa 减 10 年国债代替：
  卖出条件“高于 12 个月均值 1.0 个百分点”换成 0.25 个百分点；买入条件“比本轮最高低 0.30”换成 0.075
  （两者都按约 1/4 换算；0.25 和 0.50 两个版本都报告）。
- VIX3M 从 2007-12 才有，之前用 VIX 的 63 日均值代替。
- Sahm 用实时值，按“次月 8 日才知道”处理；利差、VIX 滞后一个交易日。
- 信号当天收盘后得出，下一个交易日收盘成交；单边成本 0.1%。
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

H = {"1m": 21, "3m": 63, "12m": 252}
SINCE = pd.Timestamp("1990-06-01")          # VIX 从 1990 年开始，留出几个月形成一轮
CORE = {"NDX": 0.65, "US": 0.35}
COST = 0.001


# ---------------------------------------------------------------- 数据
def fred(raw: Path, sid: str) -> pd.Series:
    d = pd.read_csv(raw / f"{sid}.csv")
    d.columns = ["date", "v"]
    return pd.Series(pd.to_numeric(d["v"], errors="coerce").values, index=pd.to_datetime(d["date"])).dropna().sort_index()


def french_daily(raw: Path) -> pd.DataFrame:
    with zipfile.ZipFile(raw / "F-F_Research_Data_Factors_daily_CSV.zip") as z:
        lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    start = next(i for i, ln in enumerate(lines) if "Mkt-RF" in ln)
    rows = []
    for ln in lines[start + 1:]:
        p = [x.strip() for x in ln.split(",")]
        if len(p) < 5 or not p[0].isdigit() or len(p[0]) != 8:
            if rows:
                break
            continue
        rows.append((pd.Timestamp(p[0]), (float(p[1]) + float(p[4])) / 100, float(p[4]) / 100))
    return pd.DataFrame(rows, columns=["d", "mkt", "rf"]).set_index("d")


def load(raw: Path) -> dict:
    ndx = fred(raw, "NASDAQ100")
    ff = french_daily(raw)
    sp = fred(raw, "SP500").pct_change().dropna()
    us = pd.concat([ff["mkt"], sp[sp.index > ff.index[-1]]])        # Ken French 之后的几周用标普 500 价格收益接上
    tb = fred(raw, "DTB3") / 100 / 252
    rf = pd.concat([ff["rf"], tb[tb.index > ff.index[-1]]])
    r = ndx.pct_change().dropna()
    idx = r.index.intersection(us.index)
    ret = pd.DataFrame({"NDX": r.reindex(idx), "US": us.reindex(idx)})
    ret["CORE"] = sum(w * ret[k] for k, w in CORE.items())
    d = ndx.index
    lag = lambda s: s.reindex(d).ffill(limit=5).shift(1)            # noqa: E731
    vix = fred(raw, "VIXCLS")
    sahm = fred(raw, "SAHMREALTIME")
    sahm.index = sahm.index + pd.DateOffset(months=1) + pd.Timedelta(days=7)
    ic4 = fred(raw, "ICSA").rolling(4).mean()
    yoy = ic4 / ic4.shift(52) - 1
    yoy.index = yoy.index + pd.Timedelta(days=5)
    asof = lambda s: s.reindex(d.union(s.index)).ffill().reindex(d)  # noqa: E731
    baa = fred(raw, "BAA10Y").reindex(d).ffill()
    return {"ndx": ndx, "ret": ret, "rf": rf.reindex(idx).ffill().fillna(0.0),
            "vix": lag(vix), "vix3m": lag(fred(raw, "VXVCLS")).where(lambda s: s.notna(), lag(vix.rolling(63).mean())),
            "baa": baa.shift(1), "baa_gap": (baa - baa.rolling(252, min_periods=200).mean()).shift(1),
            "sahm": asof(sahm), "icsa_yoy": asof(yoy)}


# ---------------------------------------------------------------- 小工具
def fwd(p: np.ndarray, i: int, h: int) -> float:
    return p[i + 1 + h] / p[i + 1] - 1 if i + 1 + h < len(p) else np.nan


def summary(p: np.ndarray, ev: list[int]) -> dict:
    out = {"n": len(ev)}
    for k, h in H.items():
        x = np.array([fwd(p, i, h) for i in ev])
        x = x[~np.isnan(x)]
        if len(x):
            out[k] = {"n": int(len(x)), "mean": x.mean(), "median": np.median(x), "up": (x > 0).mean(), "min": x.min()}
            if k == "1m":
                out[k] |= {"dn5": (x <= -0.05).mean(), "gain5": (x >= 0.05).mean()}
    return out


def first_in(mask: np.ndarray, gap: int) -> list[int]:
    ev, last = [], -10 ** 9
    for i, m in enumerate(mask):
        if m:
            if i - last > gap:
                ev.append(i)
            last = i
    return ev


def beats_random(p: np.ndarray, lo: int, ev: list[int], h: int, draws: int = 20000, seed: int = 1) -> float:
    """把样本期等分成 n 段，每段随机挑一天买入，重复多次：平均收益不低于实际的比例。"""
    r = np.array([fwd(p, i, h) for i in range(lo, len(p) - 1 - h)])
    obs = np.array([fwd(p, i, h) for i in ev])
    obs = obs[~np.isnan(obs)]
    e = np.linspace(0, len(r), len(obs) + 1).astype(int)
    rng = np.random.default_rng(seed)
    j = np.column_stack([rng.integers(e[q], e[q + 1], draws) for q in range(len(obs))])
    return float((r[j].mean(axis=1) >= obs.mean()).mean())


# ---------------------------------------------------------------- 买入：抄底框架的 4 个数据维度
def framework(D: dict, credit_drop: float = 0.075) -> pd.DataFrame:
    c = D["ndx"]
    p, n = c.to_numpy(), len(c)
    top = c.rolling(252, min_periods=1).max().to_numpy()
    V, V3, B, S, Y = (D[k].reindex(c.index).to_numpy() for k in ("vix", "vix3m", "baa", "sahm", "icsa_yoy"))
    s = lo = 0
    vm = bm = -np.inf
    rows = []
    for t in range(n):
        if p[t] >= top[t]:                       # 52 周收盘新高：新一轮开始
            s = lo = t
            vm = bm = -np.inf
        if p[t] < p[lo]:
            lo = t
        vm = max(vm, V[t]) if V[t] == V[t] else vm
        bm = max(bm, B[t]) if B[t] == B[t] else bm
        rows.append((s, lo,
                     int(t - lo >= 20 and p[t] / p[lo] - 1 >= 0.05),
                     int(vm >= 30 and V[t] < V3[t]),
                     int(bm - B[t] >= credit_drop),
                     int(S[t] < 0.5 and Y[t] <= 0)))
    return pd.DataFrame(rows, index=c.index, columns=["start", "low", "price", "panic", "credit", "macro"])


def buy_study(D: dict) -> tuple[dict, pd.DataFrame]:
    """和 2026-12-21 触发时相同的组合：价格满足，另外三项至少两项满足；这一轮跌幅 ≥ 10%；每轮只算第一次。"""
    c = D["ndx"]
    p, top = c.to_numpy(), c.rolling(252, min_periods=1).max().to_numpy()
    F = framework(D)
    score = F[["price", "panic", "credit", "macro"]].sum(axis=1).to_numpy()
    st, lo, pr = F["start"].to_numpy(), F["low"].to_numpy(), F["price"].to_numpy()
    seen, ev = set(), []
    for t in range(len(p)):
        if c.index[t] < SINCE or st[t] in seen:
            continue
        if pr[t] == 1 and score[t] >= 3 and p[lo[t]] / p[st[t]] - 1 <= -0.10:
            seen.add(st[t])
            ev.append(t)
    rows = []
    for i in ev:
        broke = None                              # 创 52 周新高之前，有没有再跌破这一轮的低点
        for j in range(i, len(p)):
            if p[j] < p[lo[i]]:
                broke = True
                break
            if j > i and p[j] >= top[j]:
                broke = False
                break
        w = p[i + 1:i + 254]
        rows.append({"trigger": c.index[i].date(), "peak": c.index[st[i]].date(), "drop": p[lo[i]] / p[st[i]] - 1,
                     **{k: fwd(p, i, h) for k, h in H.items()}, "new_low_first": broke,
                     "worst_in_12m": w.min() / w[0] - 1 if len(w) == 253 else np.nan})
    E = pd.DataFrame(rows)
    # 各期限只用已经走完的事件：3 个月的样本比 12 个月多，最近一次失败（2026-08-27）也算进去
    done = [i for i in ev if i + 1 + H["3m"] < len(p)]
    x = E["worst_in_12m"].dropna()
    lo0 = int(np.searchsorted(c.index, SINCE))
    out = summary(p, done)
    out |= {"since": "1990-06", "new_low_share": float(E.loc[E["worst_in_12m"].notna(), "new_low_first"].astype(bool).mean()),
            "loss5_12m": float((x <= -0.05).mean()), "loss10_12m": float((x <= -0.10).mean()), "worst_12m": float(x.min()),
            "p_random_3m": beats_random(p, lo0, done, H["3m"]), "p_random_12m": beats_random(p, lo0, done, H["12m"])}
    return out, E


# ---------------------------------------------------------------- 卖出：两把钥匙
def month_key(c: pd.Series, n: int = 10) -> pd.Series:
    m = c.resample("ME").last()
    ma = m.rolling(n).mean()
    k = pd.Series(np.where(ma.notna(), m < ma, False), index=m.index.to_period("M"))
    return pd.Series(k.reindex(c.index.to_period("M") - 1).fillna(False).astype(bool).to_numpy(), index=c.index)


def keys(D: dict, thr: float) -> tuple[pd.Series, pd.Series, pd.Series]:
    c = D["ndx"]
    trend = month_key(c)
    macro = (D["baa_gap"].reindex(c.index) >= thr) | (D["sahm"].reindex(c.index) >= 0.5)
    on, act = [], False
    for t, m in zip(trend.to_numpy(), macro.to_numpy()):
        if t and m:
            act = True
        elif act and not t:
            act = False
        on.append(act)
    return trend, macro, pd.Series(on, index=c.index)


def perf(x: pd.Series) -> dict:
    eq = (1 + x).cumprod()
    return {"cagr": float(eq.iloc[-1] ** (252 / len(x)) - 1), "max_drawdown": float((eq / eq.cummax() - 1).min())}


def accumulate(D: dict, on: pd.Series, k: float, frac: float, years: int = 10) -> pd.Series:
    """起步资金 = k 年的新增投入，之后每月投 1/12；触发期间新钱买美股大盘，核心仓卖出 frac，解除后买回。"""
    d = D["ret"].loc["1987":].index
    a = on.reindex(D["ret"].index).shift(2).fillna(False).astype(bool).reindex(d).to_numpy()
    rc, ru, rr = (D["ret"].loc[d, "CORE"].to_numpy(), D["ret"].loc[d, "US"].to_numpy(), D["rf"].loc[d].to_numpy())
    per = d.to_period("M")
    first = np.r_[True, per[1:] != per[:-1]]
    starts, span, out = np.where(first)[0], 252 * years, {}
    for s in starts:
        if s + span >= len(d):
            break
        core, us, cash, prev = float(k), 0.0, 0.0, False
        for t in range(s, s + span):
            if a[t] != prev:
                if a[t]:
                    cash += frac * core * (1 - COST)
                    core *= 1 - frac
                else:
                    core += cash * (1 - COST)
                    cash = 0.0
                prev = a[t]
            if first[t]:
                if a[t]:
                    us += 1 / 12
                else:
                    core += 1 / 12
            core *= 1 + rc[t]
            us *= 1 + ru[t]
            cash *= 1 + rr[t]
        out[d[s]] = core + us + cash
    return pd.Series(out)


def sell_study(D: dict) -> tuple[dict, pd.DataFrame]:
    ret, rf = D["ret"].loc["1987":, "CORE"], D["rf"].loc["1987":]
    out, table = {}, None
    for name, thr in (("main", 0.25), ("strict", 0.50)):
        _, _, on = keys(D, thr)
        w = on.reindex(D["ret"].index).shift(2).fillna(False).astype(bool).loc["1987":]
        ev, v, i = [], w.to_numpy(), 0
        while i < len(v):
            if v[i]:
                j = i
                while j + 1 < len(v) and v[j + 1]:
                    j += 1
                mkt, cash = (1 + ret.iloc[i:j + 1]).prod() - 1, (1 + rf.iloc[i:j + 1]).prod() - 1
                ev.append({"sell": w.index[i].date(), "buy_back": w.index[j].date(), "days": j - i + 1,
                           "core_return": mkt, "saved": cash - mkt})
                i = j
            i += 1
        E = pd.DataFrame(ev)
        flips = w.astype(float).diff().abs().fillna(0)
        res = {"n": len(E), "right": int((E["saved"] > 0).sum()), "median_saved": float(E["saved"].median()),
               "best_saved": float(E["saved"].max()), "worst_saved": float(E["saved"].min()), "active_share": float(w.mean()),
               "n_2010": int((pd.to_datetime(E["sell"]) >= "2010").sum()),
               "right_2010": int(((pd.to_datetime(E["sell"]) >= "2010") & (E["saved"] > 0)).sum()), "perf": {}}
        for per, a, b in (("1987-2026", "1987", "2026"), ("1987-2009", "1987", "2009"), ("2010-2026", "2010", "2026")):
            res["perf"][per] = {"hold": perf(ret.loc[a:b])}
            for f, lab in ((0.5, "sell_half"), (1.0, "sell_all")):
                x = (1 - f * w) * ret + f * w * rf - f * flips * COST
                res["perf"][per][lab] = perf(x.loc[a:b])
        if name == "main":
            table = E
            res["accumulate_10y"] = {}
            for k in (0, 1, 3, 10):
                h, s5 = accumulate(D, on, k, 0.0), accumulate(D, on, k, 0.5)
                q = s5 / h
                res["accumulate_10y"][f"start_{k}y"] = {
                    "windows": len(q), "win": float((q > 1).mean()), "median": float(q.median() - 1),
                    "p90": float(q.quantile(0.9) - 1), "p10": float(q.quantile(0.1) - 1),
                    "win_start_before_2005": float((q.loc[:"2004-12-31"] > 1).mean()),
                    "win_start_2005": float((q.loc["2005":] > 1).mean())}
        out[name] = res
    return out, table


# ---------------------------------------------------------------- 状态、阶梯、突发事件、涨多了
def state_study(D: dict) -> dict:
    c = D["ndx"]
    p = c.to_numpy()
    trend, macro, _ = keys(D, 0.25)
    nxt = trend.shift(-1)                                            # 月末收盘得出的钥匙，下一个交易日起生效
    me = [i for i in range(len(c) - 1) if c.index[i].month != c.index[i + 1].month and c.index[i] >= pd.Timestamp("1987-01-01")]
    grp = {"none": [], "trend_only": [], "macro_only": [], "both": []}
    for i in me:
        t, m = bool(nxt.iloc[i]), bool(macro.iloc[i])
        grp["both" if t and m else "trend_only" if t else "macro_only" if m else "none"].append(i)
    return {k: summary(p, v) for k, v in grp.items()}


def ladder_study(D: dict) -> dict:
    c = D["ndx"]
    p, top = c.to_numpy(), c.rolling(252, min_periods=100).max().to_numpy()
    ev, s, done = {10: [], 20: [], 30: []}, 0, set()
    for i in range(len(p)):
        if top[i] == top[i] and p[i] >= top[i]:
            s, done = i, set()
        for q in ev:
            if q not in done and p[i] / p[s] - 1 <= -q / 100:
                done.add(q)
                if c.index[i] >= pd.Timestamp("1990-01-01"):
                    ev[q].append(i)
    out = {str(q): summary(p, v) for q, v in ev.items()}
    out["share_10_to_20"] = len(ev[20]) / len(ev[10])
    out["share_10_to_30"] = len(ev[30]) / len(ev[10])
    return out


def shock_study(D: dict) -> dict:
    c = D["ndx"]
    p, r, r5 = c.to_numpy(), c.pct_change(), c.pct_change(5)
    vix = D["vix"].shift(-1)                                        # 还原成当天收盘值
    ok = c.index >= pd.Timestamp("1990-01-01")
    masks = {"day_down_3": ((r <= -0.03), 20), "day_up_3": ((r >= 0.03), 20), "week_down_7": ((r5 <= -0.07), 20),
             "week_up_7": ((r5 >= 0.07), 20), "vix_30": ((vix >= 30), 60)}
    out = {}
    for k, (m, gap) in masks.items():
        ev = first_in((m & ok).to_numpy(), gap)
        out[k] = summary(p, ev) | {"per_year_2010": sum(c.index[i] >= pd.Timestamp("2010") for i in ev) / 17}
    return out


def stretch_study(D: dict) -> dict:
    c = D["ndx"]
    p, ex = c.to_numpy(), (c / c.rolling(200).mean() - 1).to_numpy()
    out = {}
    for lab, a, b in (("above_20_30", 0.20, 0.30), ("above_30", 0.30, 9), ("above_0_20", 0.0, 0.20)):
        ev = [i for i in range(len(p)) if a < ex[i] <= b and c.index[i] >= pd.Timestamp("1987-01-01")]
        out[lab] = summary(p, ev) | {"unit": "days"}
    return out


def touch_study(D: dict, horizon: int = 65) -> dict:
    """任意一天起算，之后 65 个交易日内有没有任何一天收盘跌掉 x 以上（1990-06 起）。"""
    c = D["ndx"].loc[SINCE:]
    worst = c[::-1].rolling(horizon).min()[::-1].shift(-1) / c - 1
    worst = worst.iloc[:len(c) - horizon].dropna()
    return {f"{x:.3f}": float((worst <= -x).mean()) for x in (0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40)}


def _round(o):
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else round(float(o), 4)
    return int(o) if isinstance(o, np.integer) else o


def study(raw: Path) -> tuple[dict, dict]:
    D = load(raw)
    p = D["ndx"].to_numpy()
    lo = int(np.searchsorted(D["ndx"].index, SINCE))
    buy, buy_ev = buy_study(D)
    sell, sell_ev = sell_study(D)
    book = {
        "note": "由 signals/research/signal_study.py 生成，不手改。标的是纳指 100 价格指数；卖出部分是 65% 纳指 100 + 35% 美股大盘。",
        "data_end": D["ndx"].index[-1].date().isoformat(),
        "baseline": summary(p, list(range(lo, len(p)))) | {"unit": "days", "since": "1990-06"},
        "buy_trigger": buy, "ladder": ladder_study(D), "state": state_study(D), "shock": shock_study(D),
        "stretch": stretch_study(D), "touch_65": touch_study(D), "sell": sell,
    }
    return _round(book), {"buy_events": buy_ev, "sell_events": sell_ev}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "playbook.json"))
    a = ap.parse_args()
    book, ev = study(Path(a.data))
    Path(a.out).write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    here = Path(__file__).resolve().parent
    for k, t in ev.items():
        t.round(4).to_csv(here / f"{k}.csv", index=False)
    print(json.dumps(book, ensure_ascii=False, indent=1))
    for k, t in ev.items():
        print(k)
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
