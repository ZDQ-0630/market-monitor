"""每日入口：python -m monitor.run

输出：
- data/snapshots.csv      只追加的点时快照（每次运行一行），以后做回测/复盘不会有前视偏差
- data/state.json        规则状态（已触发的阶梯档位、两把钥匙状态）
- reports/latest.json    给 Claude 定时任务读取的机器可读摘要
- reports/daily/D.md     人看的日报
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from . import fetch, indicators, policy, report, rules

ROOT = Path(__file__).resolve().parents[1]
NY = ZoneInfo("America/New_York")
US_CLOSE_DONE = (16, 15)  # 美东 16:15 之后才把当天的日线当作已收盘
HY_MIN_HISTORY = 260      # 高收益债利差至少要有约 1 年历史，12 个月均值才有意义


def sgt_date(now: dt.datetime) -> str:
    """运行时刻对应的新加坡日期（报告和快照都按这个日期命名）。"""
    return (now.astimezone(dt.timezone.utc) + dt.timedelta(hours=8)).strftime("%Y-%m-%d")


def drop_unfinished_bar(s, now: dt.datetime):
    """美股当天还没收盘时（例如 GitHub 定时严重延迟到美股交易时段），丢掉当天未完成的日线，
    避免把盘中价格当成收盘价写进快照和规则判断。"""
    if s is None or len(s) == 0:
        return s
    ny = now.astimezone(NY)
    if s.index[-1].date() == ny.date() and (ny.hour, ny.minute) < US_CLOSE_DONE:
        return s.iloc[:-1]
    return s


def expected_data_date(now: dt.datetime) -> str:
    """此刻应该已经拿到的最新收盘日：美东最近一个已收盘（16:15 之后）的工作日。
    不认美股节假日；节假日当天只是多跑几次、结果相同，不会写错数据。"""
    ny = now.astimezone(NY)
    d = ny.date()
    if (ny.hour, ny.minute) < US_CLOSE_DONE:
        d -= dt.timedelta(days=1)
    while d.weekday() >= 5:  # 周六、周日往前推到周五
        d -= dt.timedelta(days=1)
    return d.isoformat()


def ran_today(root: Path, now: dt.datetime) -> bool:
    """今天是否已经有一次完整的运行，可以跳过。

    三个条件都满足才跳过：
    1. 上次运行是今天（新加坡日期）；
    2. 上次没有数据缺失；
    3. 上次拿到的最新数据日不早于此刻应有的数据日。
    第 3 条是关键：GitHub 定时被推迟到美股盘中时，那次运行只能拿到前一天的收盘，
    却被记成今天的运行。只看运行日期就会把后面几次定时全部跳过（2026-12-10、12-11、12-12 都出过）。"""
    p = root / "reports/latest.json"
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if d.get("run_date_sgt") != sgt_date(now):
        return False
    if any("缺失" in str(i) for i in (d.get("data_issues") or [])):
        return False
    as_of = [e.get("as_of") for e in (d.get("etf") or {}).values() if isinstance(e, dict) and e.get("as_of")]
    if not as_of:
        return False
    return max(as_of) >= expected_data_date(now)


def _same_day_duplicate(snap: Path, row: dict, run_date: str) -> bool:
    """同一新加坡日期内重跑、快照内容和上一行完全相同时，不再追加（避免同日重复行）。"""
    if not snap.exists():
        return False
    with snap.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return False
    last = rows[-1]
    try:
        last_at = dt.datetime.strptime(last["run_at_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    except (KeyError, TypeError, ValueError):
        return False
    if sgt_date(last_at) != run_date:
        return False
    norm = lambda v: "" if v is None else str(v)  # noqa: E731
    same = all(norm(v) == (last.get(k) or "") for k, v in row.items() if k != "run_at_utc")
    no_extra = all(not last.get(k) for k in last if k not in row and k != "run_at_utc")
    return same and no_extra


def _clean(o):
    if isinstance(o, float) and math.isnan(o):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    return o


def run(root: Path = ROOT, fetcher=fetch.fetch_all, now: dt.datetime | None = None,
        policy_fetcher=None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    run_date = sgt_date(now)  # 以新加坡日期命名
    cfg = yaml.safe_load((root / "config/ips.yaml").read_text(encoding="utf-8"))
    fred, prices, issues = fetcher(cfg)
    prices = {t: drop_unfinished_bar(s, now) for t, s in prices.items()}
    latest_p = root / "reports/latest.json"
    try:
        prev = json.loads(latest_p.read_text(encoding="utf-8")) if latest_p.exists() else {}
    except (OSError, ValueError):
        prev = {}

    ma_m = cfg["two_key"]["ma_months"]
    px = {}
    for t, s in prices.items():
        try:
            px[t] = indicators.price_indicators(s, ma_m)
        except Exception as e:  # noqa: BLE001
            issues.append(f"{t} 指标计算失败：{e}")
    macro = indicators.macro_indicators(fred)
    hy_days = macro.get("hy_oas_history_days")
    if hy_days is not None and hy_days < HY_MIN_HISTORY:
        issues.append(f"高收益债利差只有 {hy_days} 个交易日的历史（FRED 只提供最近约 3 年），"
                      f"12 个月均值不可靠，宏观钥匙的信用条件需要人工核对")

    # 建仓执行计划：抄底框架的 4 个数据维度 + 技术位置（只描述状态，不产生报警）
    framework, technical = None, None
    plan = cfg.get("entry_plan") or {}
    if plan.get("status") == "active" and plan.get("framework"):
        fw_t = plan["framework"].get("ticker", "QQQ")
        if fw_t in prices:
            try:
                framework = indicators.framework_indicators(prices[fw_t], fred, plan["framework"])
                technical = indicators.technical_indicators(prices[fw_t])
                et = (plan.get("first_half") or {}).get("early_trigger")
                if et:  # 大涨提前买：QQQ 连续 N 个交易日站上 200 日线
                    framework["early_trigger"] = {
                        "days_above_ma200": technical["days_above_ma200"],
                        "required": et["above_ma200_days"],
                        "met": technical["days_above_ma200"] >= et["above_ma200_days"]}
            except Exception as e:  # noqa: BLE001
                issues.append(f"抄底框架计算失败：{e}")
        if framework is not None:  # 政策维度：读 Kalshi 的下一次 FOMC 加息概率；读不到记 None（以复核为准）
            thr = float((plan["framework"].get("policy_auto") or {}).get("hike_prob_below", 0.5))
            pol, pol_issues = policy.policy_dimension(now, thr, fetcher=policy_fetcher)
            issues += pol_issues
            framework["policy"] = pol
            framework["dims"]["policy"] = None if pol is None else int(pol["met"])
            # data_score 保持原义（4 个数据维度）；auto_score = 程序能算的 5 项（另加政策）
            framework["auto_score"] = framework["data_score"] + (framework["dims"]["policy"] or 0)
        else:
            issues.append(f"抄底框架缺少 {fw_t} 价格，本次未计算")

    (root / "data").mkdir(parents=True, exist_ok=True)
    state_p = root / "data/state.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {}
    last_data_date = max((p["as_of"] for p in px.values()), default=None)
    if state.get("last_data_date") == last_data_date:
        # 无新数据时不重新评估，但保留上次报警，避免重跑把报警覆盖掉
        if prev.get("run_date_sgt") == run_date:
            # 同一新加坡日期内重跑（例如推送代码触发）：报警和本日第一次运行完全一样，不标 repeat
            issues.append(f"同日重跑：价格数据与本日上次运行相同（截至 {last_data_date}），报警沿用本日上次结果")
            alerts = [dict(a) for a in (prev.get("alerts") or state.get("last_alerts", []))]
        else:
            issues.append(f"价格数据日期未更新（{last_data_date}），可能是美股休市或数据源延迟；以下报警沿用上次结果")
            alerts = [dict(a, repeat=True) for a in state.get("last_alerts", [])]
        new_state = state
    else:
        alerts, new_state = rules.evaluate(px, macro, cfg, state)
        new_state["last_data_date"] = last_data_date
        new_state["last_alerts"] = alerts
    level = rules.overall_level(alerts)

    out = _clean({
        "run_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "run_date_sgt": run_date,
        "level": level, "alerts": alerts, "etf": px, "macro": macro,
        "framework": framework, "technical": technical,
        "state": new_state, "data_issues": issues,
        "sources": dict(getattr(fetch, "LAST_SOURCES", {})),
    })
    (root / "reports/daily").mkdir(parents=True, exist_ok=True)
    latest_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / f"reports/daily/{run_date}.md").write_text(
        report.to_markdown(run_date, level, alerts, px, macro, new_state, issues,
                           framework=out["framework"], technical=out["technical"],
                           ladder_levels=[lv["drawdown"] for lv in cfg["drawdown_ladder"]["levels"]]),
        encoding="utf-8")
    state_p.write_text(json.dumps(_clean(new_state), ensure_ascii=False, indent=2), encoding="utf-8")

    # 只追加的点时快照
    row = {"run_at_utc": out["run_at_utc"], "level": level, "n_alerts": len(alerts)}
    for t, p in px.items():
        row |= {f"{t}_asof": p["as_of"], f"{t}_close": p["close"], f"{t}_dd": round(p["drawdown"], 5)}
    for k in ("vix", "vix_term_ratio", "hy_oas", "hy_oas_chg_20d", "hy_oas_vs_12m_mean",
              "t10y3m", "real_10y", "ust_10y", "nfci", "sahm", "usd_broad", "baa10y", "baa10y_vs_12m_mean"):
        row[k] = out["macro"].get(k)
    fw, te = out["framework"], out["technical"]
    if fw:
        row |= {"fw_episode_start": fw["episode_start"], "fw_data_score": fw["data_score"],
                **{f"fw_{k}": fw["dims"][k] for k in ("price", "panic", "credit", "macro")}}
        pol = fw.get("policy") or {}
        row |= {"fw_policy": fw["dims"].get("policy"), "fw_auto_score": fw.get("auto_score"),
                "fw_policy_hike_prob": pol.get("hike_prob"), "fw_policy_meeting": pol.get("meeting_date")}
    if te:
        row |= {"fw_rsi14": round(te["rsi14"], 2) if te["rsi14"] is not None else None,
                "fw_vs_ma200": round(te["vs_ma200"], 5) if te["vs_ma200"] is not None else None,
                "fw_ma50_above_ma200": te["ma50_above_ma200"],
                "fw_days_above_ma200": te.get("days_above_ma200")}
    snap = root / "data/snapshots.csv"
    if _same_day_duplicate(snap, row, run_date):
        return out
    fields = list(row)
    if snap.exists():
        with snap.open(encoding="utf-8") as f:
            existing = next(csv.reader(f), [])
        fields = existing + [k for k in row if k not in existing]
        if fields != existing:  # 新增列时重写表头，旧行保留
            rows = list(csv.DictReader(snap.open(encoding="utf-8")))
            with snap.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
    new_file = not snap.exists()
    with snap.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        w.writerow(row)
    return out


def main():
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(description="Daily market monitor")
    ap.add_argument("--skip-if-done", action="store_true",
                    help="今天（新加坡日期）已有一次完整运行就直接退出；给定时触发（含备用定时）用")
    args = ap.parse_args()
    now = dt.datetime.now(dt.timezone.utc)
    if args.skip_if_done and ran_today(ROOT, now):
        print(f"{sgt_date(now)} 今天已有完整运行，本次跳过")
        return
    out = run()
    print(f"{out['run_date_sgt']} level={out['level']} alerts={len(out['alerts'])} issues={len(out['data_issues'])}")


if __name__ == "__main__":
    main()
