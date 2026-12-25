"""每日运行：抓数据 → 发布到期的预测 → 结算已到期的预测 → 打分 → 写报告。

用法：python -m forecast.run [--skip-if-done]

- 账本只追加；同一 (发布日, 标的, 目标) 只发布一次，重复运行不会重复写。
- 截止时间是发布日之后下一个交易日的美东 09:30（见 forecast/calendar.py）。过了截止时间不补发。
- 与 monitor/ 完全独立：工作流里是单独一步，失败不影响规则监控结果的提交。
- 价格只用 yfinance 复权收盘价；备用源 Stooq 没有复权，不用于预测。
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path as FsPath

import numpy as np
import pandas as pd
import yaml

from . import calendar as cal
from . import engine as E
from . import models as M
from . import score as S

ROOT = FsPath(__file__).resolve().parents[1]
SPEC = "forecast/forecast_spec_v1_2.yaml"
LEDGER = "data/forecast_ledger.csv"
OUTCOMES = "data/forecast_outcomes.csv"
LATEST_JSON = "reports/forecast_latest.json"
LATEST_MD = "reports/forecast_latest.md"
LEDGER_COLS = ["issued_at_utc", "data_date", "spec_version", "ticker", "target", "horizon", "model", "field", "value"]
OUTCOME_COLS = ["data_date", "ticker", "target", "horizon", "resolved_date", "field", "outcome"]
IMPLIED = {"SPY": ("VIXCLS", "^VIX", "VIX"), "QQQ": ("VXNCLS", "^VXN", "VXN")}  # 规格：SPY 用 VIX，QQQ 用 VXN
MIN_RETURNS = 300


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- 数据
def default_fetcher(tickers: list[str], implied: dict, need: dt.date):
    """返回 (prices, ivs, sources, issues)。隐含波动按来源依次尝试，取第一个已更新到 need 的；都没更新就用最新的那个。"""
    from monitor import fetch

    prices, ivs, sources, issues = {}, {}, {}, []
    for t in tickers:
        s, src, errs = fetch._run_chain(t, [("yfinance", fetch.fetch_price_yf)])
        if s is None:
            issues.append(f"{t} 价格缺失：{'; '.join(errs)[:200]}")
        else:
            prices[t], sources[t] = s, src
    for t, (sid, ysym, cname) in implied.items():
        chain = [(f"Yahoo {ysym}", lambda _s, y=ysym: fetch.fetch_price_yf(y)),
                 ("FRED API", fetch.src_fred_api),
                 ("Cboe", lambda _s, n=cname: fetch.parse_cboe(fetch._get(fetch.CBOE_URL.format(name=n)))),
                 ("FRED 网页", fetch.src_fred_web)]
        best, best_src, errs = None, None, []
        for label, fn in chain:
            try:
                s = fn(sid)
                if s is None or s.dropna().empty:
                    raise RuntimeError("no data")
            except Exception as e:  # noqa: BLE001
                errs.append(f"{label}: {str(e)[:120]}")
                continue
            s = s.dropna().sort_index()
            if best is None or s.index[-1] > best.index[-1]:
                best, best_src = s, label
            if best.index[-1].date() >= need:
                break
        if best is None:
            issues.append(f"{t} 的隐含波动 {sid} 全部来源失败：{'; '.join(errs)[:200]}")
        else:
            ivs[t], sources[f"{t}_iv"] = best, best_src
            log(f"[ok]   {t} 隐含波动 via {best_src}  last={best.index[-1].date()}")
    return prices, ivs, sources, issues


def _closed(s: pd.Series, last: dt.date) -> pd.Series:
    """只保留已收盘的交易日（日期 <= 最近一个已收盘交易日），去掉盘中未完成的日线。"""
    s = s.dropna().sort_index()
    idx = pd.to_datetime(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    s = s[~s.index.duplicated(keep="last")]
    return s[s.index <= pd.Timestamp(last)]


# ---------------------------------------------------------------- 账本
def _read(path: FsPath, cols: list[str]) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path, dtype={"data_date": str, "ticker": str, "target": str, "model": str, "field": str,
                                  "resolved_date": str, "spec_version": str})
    return df


def _append(path: FsPath, cols: list[str], rows: list[list]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(cols)
        w.writerows(rows)


def _num(v: float) -> str:
    return f"{v:.10g}"


# ---------------------------------------------------------------- 主流程
def run(root: FsPath = ROOT, fetcher=None, now: dt.datetime | None = None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    spec = yaml.safe_load((root / SPEC).read_text(encoding="utf-8"))
    if str(spec["spec_version"]) != M.SPEC_VERSION:
        raise SystemExit(f"规格版本 {spec['spec_version']} 与代码 {M.SPEC_VERSION} 不一致，停止运行")
    panel = [t for grp in spec["panel"]["live"].values() for t in grp]
    expected = cal.last_closed_session(now)
    implied = {t: IMPLIED[t] for t in panel if t in IMPLIED}
    prices, ivs, sources, issues = (fetcher or default_fetcher)(panel, implied, expected)

    ledger = _read(root / LEDGER, LEDGER_COLS)
    outcomes = _read(root / OUTCOMES, OUTCOME_COLS)
    issued = set(zip(ledger["data_date"], ledger["ticker"], ledger["target"]))
    issued_m = set(zip(ledger["data_date"], ledger["ticker"], ledger["target"], ledger["model"]))
    weekly_done = {(tk, cal.friday_of(dt.date.fromisoformat(d))) for d, tk, tg in issued if tg in E.WEEKLY_TARGETS}
    resolved = set(zip(outcomes["data_date"], outcomes["ticker"], outcomes["target"]))
    issued_at = now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    new_rows, new_out, late, errors = [], [], [], []
    data_dates, ctx_all, iv_as_of, now_all = {}, {}, {}, {}
    for tk in panel:
        if tk not in prices:
            continue
        try:
            r = E.log_returns(_closed(prices[tk], expected))
            if len(r) < MIN_RETURNS:
                errors.append(f"{tk} 历史太短（{len(r)} 个收益），不发布")
                continue
            t = r.index[-1].date()
            ds = t.isoformat()
            data_dates[tk] = ds
            iv = None
            if tk in implied:
                if tk in ivs:
                    iv = _closed(ivs[tk], expected)
                    iv_as_of[tk] = iv.index[-1].date().isoformat() if len(iv) else None
                    if len(iv) and iv.index[-1].date() < t:
                        issues.append(f"{tk} 的隐含波动只更新到 {iv.index[-1].date()}（数据日 {ds}），"
                                      f"按规格向前补最多 3 个交易日")
                else:
                    issues.append(f"{tk} 本次没有隐含波动，implied 模型不发布，组合只用 ewma 和 har")
            due = []
            if (ds, tk, "vol_1d") not in issued:
                due.append("daily")
            if cal.is_week_end_session(t) and (tk, cal.friday_of(t)) not in weekly_done:
                due.append("weekly")
            on_time = now < cal.issue_deadline(t)
            if on_time and "weekly" not in due and (ds, tk, "up_20d") in issued and (ds, tk, "up_20d", "fhs_c") not in issued_m:
                due.append("weekly")                          # 这一周是旧版本发的：截止前补上新版本增加的目标
            if due and not on_time:
                late.append(f"{tk} {ds}（{'、'.join('日度' if d == 'daily' else '周度' for d in due)}）")
            if due and on_time:
                prep = E.Prepared(r, iv)
                rows, ctx = E.forecasts_at_end(prep, weekly="weekly" in due)
                for tg, h, m, fld, v in rows:
                    if (ds, tk, tg, m) not in issued_m:
                        new_rows.append([issued_at, ds, M.SPEC_VERSION, tk, tg, h, m, fld, _num(v)])
                if ctx:
                    ctx_all[tk] = ctx
            if tk in implied:                                 # QQQ 和 SPY：每天更新 1 周、1 个月的涨跌概率
                now_all[tk] = E.nowcast(r, iv)
            path = E.Path(r)
            pend = sorted({(d, tg) for d, k, tg in issued if k == tk and (d, tk, tg) not in resolved})
            for d, tg in pend:
                res = E.outcome(path, pd.Timestamp(d), tg)
                if res:
                    new_out.append([d, tk, tg, E.HORIZON[tg], res[0].date().isoformat(), res[1], _num(res[2])])
        except Exception as e:  # noqa: BLE001  单个标的失败不影响其他标的
            errors.append(f"{tk} 计算失败：{type(e).__name__}: {str(e)[:200]}")

    _append(root / LEDGER, LEDGER_COLS, new_rows)
    _append(root / OUTCOMES, OUTCOME_COLS, new_out)
    log(f"发布 {len(new_rows)} 行，结算 {len(new_out)} 行，迟到未发布 {len(late)}，错误 {len(errors)}")

    ledger = _read(root / LEDGER, LEDGER_COLS)
    outcomes = _read(root / OUTCOMES, OUTCOME_COLS)
    prev = _load_json(root / LATEST_JSON)
    complete = (not errors) and len(data_dates) == len(panel) and all(d == expected.isoformat()
                                                                      for d in data_dates.values())
    latest = {
        "spec_version": M.SPEC_VERSION,
        "generated_at_utc": issued_at,
        "data_date": max(data_dates.values()) if data_dates else (prev or {}).get("data_date"),
        "expected_data_date": expected.isoformat(),
        "complete": complete,
        "issued_rows_this_run": len(new_rows),
        "resolved_rows_this_run": len(new_out),
        "late_not_issued": late,
        "data_issues": issues + errors,
        "sources": sources,
        "implied_vol_as_of": iv_as_of,
        "daily": _daily_block(ledger),
        "weekly": _weekly_block(ledger, ctx_all, prev),
        "nowcast": now_all or (prev or {}).get("nowcast") or {},
        "scoreboard": S.scoreboard(_num_df(ledger), _num_df(outcomes, "outcome")),
        "counts": {"ledger_rows": int(len(ledger)), "outcome_rows": int(len(outcomes))},
    }
    latest = _clean(latest)
    if _changed(prev, latest):
        (root / "reports").mkdir(exist_ok=True)
        (root / LATEST_JSON).write_text(json.dumps(latest, ensure_ascii=False, indent=2), encoding="utf-8")
        (root / LATEST_MD).write_text(render_md(latest), encoding="utf-8")
    return latest


def _num_df(df: pd.DataFrame, col: str = "value") -> pd.DataFrame:
    df = df.copy()
    if col in df:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _ann(var: float, h: int) -> float:
    return math.sqrt(max(var, 0.0) * 252 / h) * 100


def _pct(logret: float) -> float:
    return (math.exp(logret) - 1) * 100


def _daily_block(ledger: pd.DataFrame) -> dict:
    d = _num_df(ledger[(ledger["target"] == "vol_1d") & (ledger["field"] == "var")])
    out = {}
    for tk, g in d.groupby("ticker", sort=False):
        last = g["data_date"].max()
        g = g[g["data_date"] == last]
        out[tk] = {"data_date": last, "vol_1d_ann_pct": {m: round(_ann(v, 1), 2) for m, v in zip(g["model"], g["value"])}}
    return out


def _weekly_block(ledger: pd.DataFrame, ctx_now: dict, prev: dict | None) -> dict:
    d = _num_df(ledger[ledger["target"].isin(E.WEEKLY_TARGETS)])
    prev_w = (prev or {}).get("weekly") or {}
    out = {}
    for tk, g in d.groupby("ticker", sort=False):
        last = g["data_date"].max()
        g = g[g["data_date"] == last]
        rec: dict = {"data_date": last}
        for tid, h in E.WEEKLY_VOL.items():
            x = g[(g["target"] == tid) & (g["field"] == "var")]
            rec[f"{tid}_ann_pct"] = {m: round(_ann(v, h), 2) for m, v in zip(x["model"], x["value"])}
        for tid in E.QUANT_TARGETS:
            x = g[g["target"] == tid]
            rec[f"{tid}_pct"] = {m: {f: round(_pct(v), 2) for f, v in zip(xx["field"], xx["value"])}
                                 for m, xx in x.groupby("model", sort=False)}
        for tid in [*E.DD_TARGETS, *E.UP_TARGETS, *E.TAIL_TARGETS]:
            x = g[(g["target"] == tid) & (g["field"] == "p")]
            rec[tid] = {m: round(float(v), 4) for m, v in zip(x["model"], x["value"])}
        if tk in ctx_now:
            rec["context"] = ctx_now[tk]
        elif (prev_w.get(tk) or {}).get("data_date") == last and "context" in prev_w[tk]:
            rec["context"] = prev_w[tk]["context"]
        out[tk] = rec
    return out


def _load_json(p: FsPath) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _changed(prev: dict | None, new: dict) -> bool:
    if prev is None:
        return True
    strip = lambda d: {k: v for k, v in d.items() if k != "generated_at_utc"}  # noqa: E731
    return strip(prev) != strip(json.loads(json.dumps(new, ensure_ascii=False)))


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        o = float(o)
        return None if math.isnan(o) or math.isinf(o) else o
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------- 文字报告


def _f(v, fmt="{:.1f}%"):
    return "—" if v is None else fmt.format(v)


def _p(rec: dict | None) -> str:
    if not rec or rec.get("cond_base_rate") is None:
        return "—"
    return f"{rec['cond_base_rate'] * 100:.0f}%（平时 {rec['uncond'] * 100:.0f}%）"


def _pe(r: dict, tid: str) -> str:
    rec = r.get(tid)
    if not rec or rec.get("uncond") is None:
        return "—"
    return f"{rec.get(S.shown_model(tid), rec['uncond']) * 100:.0f}%（平时 {rec['uncond'] * 100:.0f}%）"


def _q(rec: dict, key: str) -> dict | None:
    x = rec.get(key) or {}
    return x.get("fhs_c") or x.get("fhs")


def _range(q: dict | None) -> str:
    if not q or q.get("q10") is None:
        return "—"
    return f"{q['q10']:+.1f}% ~ {q['q90']:+.1f}%"


def render_md(j: dict) -> str:
    L = ["# 市场概率引擎 · 最新预测（规格 v" + j["spec_version"] + "）", "",
         "> 统计预测的实时记录，用来检验模型，不是投资建议，也不触发 IPS 的任何规则。",
         "> 账本：`data/forecast_ledger.csv`（只追加，提交时间即时间戳）；结果：`data/forecast_outcomes.csv`。", "",
         f"数据截至美东 {j.get('data_date')} 收盘 · 生成于 {j['generated_at_utc']}", ""]
    if j.get("late_not_issued"):
        L += ["过了截止时间、本次没有发布：" + "；".join(j["late_not_issued"]), ""]
    if j.get("data_issues"):
        L += ["数据问题：", *[f"- {x}" for x in j["data_issues"]], ""]
    daily = j.get("daily") or {}
    if daily:
        L += ["## 下一个交易日的波动（年化）", "", "| 标的 | 组合 | EWMA | HAR | 隐含波动 | 发布日 |", "|---|---|---|---|---|---|"]
        for tk, rec in daily.items():
            v = rec["vol_1d_ann_pct"]
            L.append(f"| {tk} | {_f(v.get('combo'))} | {_f(v.get('ewma'))} | {_f(v.get('har'))} | "
                     f"{_f(v.get('implied'))} | {rec['data_date']} |")
        L.append("")
    weekly = j.get("weekly") or {}
    if weekly:
        wd = max(r["data_date"] for r in weekly.values())
        L += [f"## 涨跌概率（{wd} 发布）", "", "和发布日收盘比，5 / 20 / 65 / 250 个交易日后收盘更高的概率；后两列是 20 个交易日后。", "",
              "| 标的 | 1 周涨 | 1 个月涨 | 3 个月涨 | 1 年涨 | 1 个月跌超 5% | 1 个月涨超 5% |", "|---|---|---|---|---|---|---|"]
        for tk, r in weekly.items():
            L.append(f"| {tk} | " + " | ".join(_pe(r, t) for t in ("up_5d", "up_20d", "up_65d", "up_250d", "dn5_20d", "gain5_20d")) + " |")
        L += ["", f"## 每周发布（{wd}）：未来 20 个交易日", "",
              "| 标的 | 波动（年化） | 收益 80% 区间 | 中位数 | 期间曾跌 5% | 期间曾跌 10% |",
              "|---|---|---|---|---|---|"]
        for tk, r in weekly.items():
            q = _q(r, "q_20d_pct")
            L.append(f"| {tk} | {_f((r.get('vol_20d_ann_pct') or {}).get('combo'), '{:.0f}%')} | {_range(q)} | "
                     f"{_f((q or {}).get('q50'), '{:+.1f}%')} | {_p(r.get('dd5_20d'))} | {_p(r.get('dd10_20d'))} |")
        L += ["", "## 未来 65 个交易日（约一个季度）", "", "| 标的 | 收益 80% 区间 | 中位数 | 期间曾跌 10% |", "|---|---|---|---|"]
        for tk, r in weekly.items():
            q = _q(r, "q_65d_pct")
            L.append(f"| {tk} | {_range(q)} | {_f((q or {}).get('q50'), '{:+.1f}%')} | {_p(r.get('dd10_65d'))} |")
        L += ["", "口径：区间用过滤历史模拟；概率是“当前预测波动所在档位”的历史频率，括号里是不分档的历史频率。"
              "布朗运动首达模型的数值在 `forecast_latest.json` 里。", ""]
    L += ["## 这些数字可以信多少（历史回放 v1，1950–2026，详见 `forecast/research/README.md`）", "",
          "- 波动：可信。组合模型在三个年代都好于 EWMA 基准，2010 年后 20 日目标好 27%。",
          "- 收益区间：略好于历史分位数（2%–8%），80% 区间的实际覆盖率 75%–87%。",
          "- 回撤概率：2010 年以前好于平时频率；2010 年后“10% 回撤”两项反而更差。只当参考。",
          "- 大跌、大涨的概率：1 周可信，1 个月大体可信；3 个月和 1 年直接给历史频率。",
          "- 涨跌方向：试过 11 种算法，没有一种能稳定地明显更准，所以上涨概率总在平时水平附近。", "",
          "## 实时打分进度", "", "| 目标 | 已结算的独立日期 | 需要 | 组合/主模型相对基准 |", "|---|---|---|---|"]
    for tid, rec in (j.get("scoreboard") or {}).items():
        mm = rec.get("models") or {}
        main = S.scored_model(tid)
        sk = next((v for k, v in (mm.get(main) or {}).items() if k.startswith("skill_vs_")), None)
        status = (f"{sk * 100:+.1f}%" if sk is not None else "—") if rec.get("ready") else "样本不足，暂不评价"
        L.append(f"| {S.NAMES[tid]} | {rec.get('independent_dates', 0)} | {rec.get('min_independent_dates')} | {status} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- 入口
def done(root: FsPath, now: dt.datetime) -> bool:
    j = _load_json(root / LATEST_JSON) or {}
    return bool(j.get("complete")) and (j.get("data_date") or "") >= cal.last_closed_session(now).isoformat()


def main():
    ap = argparse.ArgumentParser(description="Forecast ledger daily run")
    ap.add_argument("--skip-if-done", action="store_true", help="最新收盘已经处理完就直接退出（给定时触发用）")
    args = ap.parse_args()
    now = dt.datetime.now(dt.timezone.utc)
    if args.skip_if_done and done(ROOT, now):
        print(f"{cal.last_closed_session(now)} 的预测已处理，本次跳过")
        return
    out = run(ROOT, now=now)
    print(f"data_date={out['data_date']} complete={out['complete']} issued={out['issued_rows_this_run']} "
          f"resolved={out['resolved_rows_this_run']} late={len(out['late_not_issued'])} issues={len(out['data_issues'])}")


if __name__ == "__main__":
    main()
