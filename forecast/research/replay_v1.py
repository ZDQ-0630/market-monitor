"""历史回放：严格按 forecast/forecast_spec.yaml v1.0 执行，不调参。

用法：python -I replay.py  （数据在 ./data_raw 和 ./ifind）
输出：results/*.csv 和终端摘要。
"""
from __future__ import annotations

import io
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data_raw"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

H_ALL = [1, 5, 20, 65]
LAMBDA = 0.94
REFIT_EVERY = 21
MIN_OBS = 1000
VRP_WIN = 1260
MIN_CELL = 30
TAUS = (0.1, 0.5, 0.9)


# ---------------------------------------------------------------- data
def _french_csv(zname: str) -> str:
    with zipfile.ZipFile(RAW / zname) as z:
        return z.read(z.namelist()[0]).decode("latin-1")


def load_french_market() -> pd.Series:
    txt = _french_csv("F-F_Research_Data_Factors_daily_CSV.zip")
    lines = txt.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith(",Mkt-RF") or "Mkt-RF" in l)
    rows = []
    for l in lines[start + 1:]:
        p = [x.strip() for x in l.split(",")]
        if len(p) < 5 or not p[0].isdigit() or len(p[0]) != 8:
            if rows:
                break
            continue
        rows.append((p[0], float(p[1]) + float(p[4])))
    s = pd.Series({pd.Timestamp(d): v / 100 for d, v in rows}).sort_index()
    return np.log1p(s).rename("US_market")


def load_french_industries() -> dict[str, pd.Series]:
    txt = _french_csv("12_Industry_Portfolios_daily_CSV.zip")
    lines = txt.splitlines()
    i0 = next(i for i, l in enumerate(lines) if "Value Weighted" in l)
    header = [h.strip() for h in lines[i0 + 1].split(",")]
    data = {}
    for l in lines[i0 + 2:]:
        p = [x.strip() for x in l.split(",")]
        if len(p) < 2 or not p[0].isdigit() or len(p[0]) != 8:
            break
        data[pd.Timestamp(p[0])] = [float(x) for x in p[1:]]
    df = pd.DataFrame.from_dict(data, orient="index", columns=header[1:]).sort_index()
    df = df.where(df > -99)
    return {f"IND_{c}": np.log1p(df[c].dropna() / 100).rename(f"IND_{c}") for c in df.columns}


def load_fred(sid: str) -> pd.Series:
    df = pd.read_csv(RAW / f"{sid}.csv")
    df.columns = ["date", "v"]
    s = pd.Series(pd.to_numeric(df["v"], errors="coerce").values, index=pd.to_datetime(df["date"]))
    return s.dropna().sort_index()


def price_to_logret(p: pd.Series, name: str) -> pd.Series:
    p = p.dropna().sort_index()
    p = p[p > 0]
    return np.log(p / p.shift(1)).dropna().rename(name)


def load_ifind() -> dict[str, pd.Series]:
    df = pd.read_excel(ROOT / "ifind" / "ifind_us_hy_oas_csi300_hsi_20261209.xlsx", header=None)
    body = df.iloc[6:].copy()
    body = body[pd.to_datetime(body[0], errors="coerce").notna()]
    idx = pd.to_datetime(body[0])
    out = {}
    for col, name in ((1, "HY_OAS"), (2, "CSI300"), (3, "HSI")):
        s = pd.Series(pd.to_numeric(body[col], errors="coerce").values, index=idx).dropna().sort_index()
        out[name] = s
    # 恒指早期是月度数据：从最后一个间隔 > 10 天之后开始用
    hsi = out["HSI"]
    gaps = hsi.index.to_series().diff().dt.days
    big = gaps[gaps > 10]
    if len(big):
        hsi = hsi[hsi.index >= big.index[-1]]
    out["HSI"] = hsi
    return out


# ---------------------------------------------------------------- models
def ewma_var(r: np.ndarray) -> np.ndarray:
    v = np.empty_like(r)
    v[0] = np.mean(r[:20] ** 2)
    for t in range(1, len(r)):
        v[t] = LAMBDA * v[t - 1] + (1 - LAMBDA) * r[t] ** 2
    return v


def fwd_sum(x: np.ndarray, h: int) -> np.ndarray:
    """out[t] = x[t+1] + ... + x[t+h]; NaN where not available."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    n = len(x)
    out = np.full(n, np.nan)
    idx = np.arange(n - h)
    out[idx] = c[idx + h + 1] - c[idx + 1]
    return out


def fwd_min(p: np.ndarray, h: int) -> np.ndarray:
    s = pd.Series(p[::-1]).rolling(h, min_periods=h).min().to_numpy()[::-1]
    out = np.full(len(p), np.nan)
    out[:-1] = s[1:]
    out[len(p) - h:] = np.nan
    return out


def har_forecasts(r2: np.ndarray, ew: np.ndarray, h: int) -> np.ndarray:
    """每日的 HAR 方差和预测 F(t,h)；扩展窗口 OLS，每 21 天重估，只用 t'+h <= t_k 的行。"""
    n = len(r2)
    s = pd.Series(r2 * 1e4)  # 放大数值，便于求解
    m1 = s.to_numpy()
    m5 = s.rolling(5).mean().to_numpy()
    m22 = s.rolling(22).mean().to_numpy()
    X = np.column_stack([np.ones(n), m1, m5, m22])
    y = fwd_sum(r2 * 1e4, h) / h
    valid = ~np.isnan(m22) & ~np.isnan(y)
    Xv = np.where(valid[:, None], X, 0.0)
    yv = np.where(valid, y, 0.0)
    cxx = np.cumsum(Xv[:, :, None] * Xv[:, None, :], axis=0)
    cxy = np.cumsum(Xv * yv[:, None], axis=0)
    cn = np.cumsum(valid)
    out = np.full(n, np.nan)
    beta = None
    for t in range(n):
        if t % REFIT_EVERY == 0:
            k = t - h  # 最后一行目标已知的位置
            if k >= 0 and cn[k] >= MIN_OBS:
                try:
                    beta = np.linalg.solve(cxx[k], cxy[k])
                except np.linalg.LinAlgError:
                    pass
        if beta is not None and not np.isnan(m22[t]):
            daily = float(X[t] @ beta) / 1e4
            out[t] = h * max(daily, 0.1 * ew[t])
    return out


def implied_forecasts(iv: np.ndarray, r2: np.ndarray, h: int) -> np.ndarray:
    n = len(iv)
    raw20 = (iv / 100) ** 2 * 20 / 252
    rv20 = fwd_sum(r2, 20)
    ratio = rv20 / raw20
    out = np.full(n, np.nan)
    rs = pd.Series(ratio)
    # 在 t 时可用的比值：窗口 t' 满足 t'+20 <= t，即 ratio 序列滞后 20 天
    lagged = rs.shift(20)
    med = lagged.rolling(VRP_WIN, min_periods=250).median().to_numpy()
    raw = (iv / 100) ** 2 * h / 252
    ok = ~np.isnan(med) & ~np.isnan(raw)
    out[ok] = raw[ok] * med[ok]
    return out


def first_passage(a: float, mu: np.ndarray, sig2_daily: np.ndarray, T: int) -> np.ndarray:
    sig = np.sqrt(sig2_daily)
    st = sig * math.sqrt(T)
    p = norm.cdf((-a - mu * T) / st) + np.exp(np.clip(-2 * mu * a / sig2_daily, -50, 50)) * norm.cdf((-a + mu * T) / st)
    return np.clip(p, 0.0, 1.0)


# ---------------------------------------------------------------- scoring helpers
def qlike(rv, f):
    m = (rv > 0) & (f > 0) & ~np.isnan(rv) & ~np.isnan(f)
    x = rv[m] / f[m]
    return x - np.log(x) - 1, m


def brier(p, y):
    return (p - y) ** 2


def logloss(p, y):
    p = np.clip(p, 0.001, 0.999)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def pinball(q, R, tau):
    return (tau - (R < q)) * (R - q)


def tstat(d: np.ndarray) -> float:
    d = d[~np.isnan(d)]
    if len(d) < 10 or d.std(ddof=1) == 0:
        return float("nan")
    return float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d))))


# ---------------------------------------------------------------- one series
def run_series(name: str, r: pd.Series, iv: pd.Series | None = None) -> pd.DataFrame:
    r = r.dropna().sort_index()
    dates = r.index
    rr = r.to_numpy()
    r2 = rr ** 2
    n = len(rr)
    P = np.exp(np.cumsum(rr))
    ew = ewma_var(rr)
    mu = np.cumsum(rr) / np.arange(1, n + 1)
    ma200 = pd.Series(P).rolling(200).mean().to_numpy()
    above = P > ma200
    ivv = iv.reindex(dates).ffill(limit=3).to_numpy() if iv is not None else None

    F = {}
    for h in H_ALL:
        f_ew = h * ew
        f_har = har_forecasts(r2, ew, h)
        models = {"ewma": f_ew, "har": f_har}
        if ivv is not None:
            models["implied"] = implied_forecasts(ivv, r2, h)
        stack = np.vstack([models["ewma"], models["har"]] + ([models["implied"]] if "implied" in models else []))
        # combo：只在所有可用模型都有值时才算（避免早期只有 ewma 的混合）
        combo = np.nanmean(stack, axis=0)
        combo[np.isnan(stack).any(axis=0)] = np.nan
        if "implied" in models:
            # implied 只在有隐含波动的时期存在；之前的 combo 用 ewma+har
            c2 = np.nanmean(np.vstack([models["ewma"], models["har"]]), axis=0)
            c2[np.isnan(models["har"])] = np.nan
            combo = np.where(np.isnan(models["implied"]), c2, combo)
        models["combo"] = combo
        F[h] = models

    RV = {h: fwd_sum(r2, h) for h in H_ALL}
    RET = {h: fwd_sum(rr, h) for h in H_ALL}
    FMIN = {h: fwd_min(P, h) for h in (20, 65)}

    rows = []
    # ---- vol_1d：日频
    h = 1
    for m, f in F[h].items():
        L, mask = qlike(RV[h], f)
        rows.append(dict(series=name, target="vol_1d", model=m, idx=np.where(mask)[0], loss=L))

    # ---- 周频发布日：每周最后一个交易日
    wk = pd.Series(np.arange(n), index=dates).groupby(dates.to_period("W-FRI")).last().to_numpy()

    for h, tid in ((5, "vol_5d"), (20, "vol_20d")):
        for m, f in F[h].items():
            L, mask = qlike(RV[h][wk], f[wk])
            rows.append(dict(series=name, target=tid, model=m, idx=wk[mask], loss=L))

    # ---- 概率与分位数：扩展窗口、只用已结束的过去周
    def prob_targets(h, tid, event, fvar):
        """event: np.ndarray 0/1/NaN（按日），返回各模型逐周的 p。"""
        ev = event[wk]
        fv = fvar[wk]
        res = {"uncond": np.full(len(wk), np.nan), "cond_base_rate": np.full(len(wk), np.nan)}
        if tid.startswith("dd"):
            res["first_passage"] = np.full(len(wk), np.nan)
        for i, t in enumerate(wk):
            past_all = np.where((wk + h <= t) & ~np.isnan(ev))[0]
            if len(past_all) < 100 or np.isnan(fv[i]):
                continue
            base = ev[past_all].mean()
            res["uncond"][i] = base
            past = past_all[~np.isnan(fv[past_all])]
            pv = fv[past]
            if len(past) < 100:  # 有波动预测的历史太短：条件基准率退回无条件
                res["cond_base_rate"][i] = base
                if tid.startswith("dd"):
                    x = 0.05 if tid.startswith("dd5") else 0.10
                    res["first_passage"][i] = first_passage(-math.log(1 - x), np.array([mu[t]]),
                                                            np.array([fv[i] / h]), h)[0]
                continue
            if tid.startswith("dd"):
                edges = np.quantile(pv, np.linspace(0.1, 0.9, 9))
                b = np.searchsorted(edges, fv[i])
                inb = np.searchsorted(edges, pv) == b
                res["cond_base_rate"][i] = ev[past][inb].mean() if inb.sum() >= MIN_CELL else base
                x = 0.05 if tid.startswith("dd5") else 0.10
                a = -math.log(1 - x)
                res["first_passage"][i] = first_passage(a, np.array([mu[t]]), np.array([fv[i] / h]), h)[0]
            else:  # up：波动三分位 × 200 日线上/下
                if np.isnan(ma200[t]):
                    res["cond_base_rate"][i] = base
                    continue
                edges = np.quantile(pv, [1 / 3, 2 / 3])
                b = np.searchsorted(edges, fv[i])
                cell = (np.searchsorted(edges, pv) == b) & (above[wk[past]] == above[t]) & ~np.isnan(ma200[wk[past]])
                res["cond_base_rate"][i] = ev[past][cell].mean() if cell.sum() >= MIN_CELL else base
        return ev, res

    dd_events = {}
    for h, x in ((20, 0.05), (20, 0.10), (65, 0.10)):
        e = np.where(np.isnan(FMIN[h]), np.nan, (FMIN[h] <= P * (1 - x)).astype(float))
        dd_events[(h, x)] = e
    specs = [(20, "dd5_20d", dd_events[(20, 0.05)]), (20, "dd10_20d", dd_events[(20, 0.10)]),
             (65, "dd10_65d", dd_events[(65, 0.10)])]
    for h in (5, 20):
        e = np.where(np.isnan(RET[h]), np.nan, (RET[h] > 0).astype(float))
        specs.append((h, f"up_{h}d", e))
    for h, tid, e in specs:
        ev, res = prob_targets(h, tid, e, F[h]["combo"])
        for m, p in res.items():
            ok = ~np.isnan(p) & ~np.isnan(ev)
            rows.append(dict(series=name, target=tid, model=m, idx=wk[ok], loss=brier(p[ok], ev[ok]),
                             loss2=logloss(p[ok], ev[ok]), p=p[ok], y=ev[ok]))

    # ---- 分位数（过滤历史模拟）vs 无条件历史分位数
    for h, tid in ((20, "q_20d"), (65, "q_65d")):
        R = RET[h][wk]
        fv = F[h]["combo"][wk]
        z = (R - mu[wk] * h) / np.sqrt(fv)
        qm = np.full((len(wk), 3), np.nan)
        qu = np.full((len(wk), 3), np.nan)
        for i, t in enumerate(wk):
            past = np.where((wk + h <= t) & ~np.isnan(z) & ~np.isnan(R))[0]
            if len(past) < 100 or np.isnan(fv[i]):
                continue
            qz = np.quantile(z[past], TAUS)
            qm[i] = mu[t] * h + np.sqrt(fv[i]) * qz
            qu[i] = np.quantile(R[past], TAUS)
        for m, q in (("fhs", qm), ("uncond", qu)):
            ok = ~np.isnan(q).any(axis=1) & ~np.isnan(R)
            L = np.mean([pinball(q[ok, k], R[ok], tau) for k, tau in enumerate(TAUS)], axis=0)
            cov = ((R[ok] >= q[ok, 0]) & (R[ok] <= q[ok, 2])).astype(float)
            rows.append(dict(series=name, target=tid, model=m, idx=wk[ok], loss=L, cover=cov))

    for rw in rows:
        rw["dates"] = dates[rw.pop("idx")]
    return rows


# ---------------------------------------------------------------- summarise
ERAS = {"1950-1989": ("1950-01-01", "1989-12-31"), "1990-2009": ("1990-01-01", "2009-12-31"),
        "2010-2026": ("2010-01-01", "2026-12-31")}
BASE = {"vol_1d": "ewma", "vol_5d": "ewma", "vol_20d": "ewma", "q_20d": "uncond", "q_65d": "uncond",
        "dd5_20d": "uncond", "dd10_20d": "uncond", "dd10_65d": "uncond", "up_5d": "uncond", "up_20d": "uncond"}
STEP = {"vol_1d": 1, "vol_5d": 1, "vol_20d": 4, "q_20d": 4, "q_65d": 13, "dd5_20d": 4, "dd10_20d": 4,
        "dd10_65d": 13, "up_5d": 1, "up_20d": 4}  # 不重叠抽样：每隔几个发布日取一个


def summarise(rows: list[dict]) -> pd.DataFrame:
    out = []
    by = {}
    for rw in rows:
        by.setdefault((rw["series"], rw["target"]), {})[rw["model"]] = rw
    for (series, target), models in by.items():
        base = models.get(BASE[target])
        if base is None:
            continue
        bs = pd.Series(base["loss"], index=base["dates"])
        for era, (a, b) in ERAS.items():
            for m, rw in models.items():
                s = pd.Series(rw["loss"], index=rw["dates"])
                common = s.index.intersection(bs.index)
                common = common[(common >= a) & (common <= b)]
                if len(common) < 20:
                    continue
                common = common[::STEP[target]]
                lm, lb = s.loc[common].to_numpy(), bs.loc[common].to_numpy()
                rec = dict(series=series, target=target, era=era, model=m, n=len(common),
                           loss=lm.mean(), base_loss=lb.mean(), skill=1 - lm.mean() / lb.mean(),
                           t_vs_base=tstat(lb - lm))
                if "cover" in rw:
                    cv = pd.Series(rw["cover"], index=rw["dates"]).loc[common]
                    rec["cover_10_90"] = cv.mean()
                if "p" in rw:
                    p = pd.Series(rw["p"], index=rw["dates"]).loc[common]
                    y = pd.Series(rw["y"], index=rw["dates"]).loc[common]
                    rec["mean_p"], rec["freq"] = p.mean(), y.mean()
                    l2 = pd.Series(rw["loss2"], index=rw["dates"]).loc[common]
                    l2b = pd.Series(base["loss2"], index=base["dates"]).loc[common]
                    rec["log_skill"] = 1 - l2.mean() / l2b.mean()
                out.append(rec)
    return pd.DataFrame(out)


def main():
    series = {}
    series["US_market"] = (load_french_market(), "VIXCLS")
    for k, v in load_french_industries().items():
        series[k] = (v, None)
    series["NASDAQ100"] = (price_to_logret(load_fred("NASDAQ100"), "NASDAQ100"), "VXNCLS")
    ifd = load_ifind()
    series["CSI300"] = (price_to_logret(ifd["CSI300"], "CSI300"), None)
    series["HSI"] = (price_to_logret(ifd["HSI"], "HSI"), None)
    only = sys.argv[1:] or list(series)
    all_rows = []
    for name in only:
        r, ivid = series[name]
        iv = load_fred(ivid) if ivid else None
        print(f"{name}: {r.index[0].date()} – {r.index[-1].date()}  n={len(r)}", flush=True)
        all_rows += run_series(name, r, iv)
    summ = summarise(all_rows)
    summ.to_csv(OUT / "summary.csv", index=False)
    print(f"wrote {OUT / 'summary.csv'} rows={len(summ)}")


if __name__ == "__main__":
    main()
