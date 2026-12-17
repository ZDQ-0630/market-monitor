"""生成 reports/latest.json（给 Claude 读）和 reports/daily/日期.md（给人看）。"""
from __future__ import annotations

import math

EMOJI = {"red": "🔴", "yellow": "🟡", "white": "⚪"}


def _f(x, fmt="{:.2f}"):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else fmt.format(x)


def _mark(v) -> str:
    return "✓" if v == 1 else ("✗" if v == 0 else "?")


def _key_txt(v) -> str:
    return "已转动" if v is True else ("未转动" if v is False else "数据不足")


def _rule_status(st: dict, ladder_levels: list | None) -> list[str]:
    """规则状态写成中文。阶梯状态里存的是档位编号：-1 = 未触发，0 = 第 1 档，1 = 第 2 档……"""
    keys = st.get("keys") or {}
    lines = [f"- 两把钥匙：趋势 {_key_txt(keys.get('trend'))}｜宏观 {_key_txt(keys.get('macro'))}；"
             f"降风险状态：{'已触发' if st.get('two_key_active') else '未触发'}"]
    parts = []
    for t, i in (st.get("ladder") or {}).items():
        if i is None or i < 0:
            parts.append(f"{t} 未触发")
        else:
            pct = f"（{ladder_levels[i]:.0%}）" if ladder_levels and i < len(ladder_levels) else ""
            parts.append(f"{t} 已触发到第 {i + 1} 档{pct}")
    lines.append("- 抄底阶梯：" + ("｜".join(parts) if parts else "暂无记录"))
    return lines


def _policy_line(fw: dict) -> str:
    pol, d = fw.get("policy"), fw["dims"]
    if not pol:
        return "- 政策：今天没读到 Kalshi，以 Claude 定时任务复核为准；主线由 Claude 定时任务判断"
    return (f"- 政策{_mark(d.get('policy'))}：Kalshi {pol['meeting_date']} 会议加息概率 {pol['hike_prob']:.0%}"
            f"（< {pol['threshold']:.0%} 才满足，读取于 {pol['read_at_utc']}）；"
            f"程序可算的 5 项得分 {fw.get('auto_score')}/5；主线由 Claude 定时任务判断")


def to_markdown(run_date: str, level: str, alerts: list, px: dict, macro: dict, st: dict, issues: list,
                framework: dict | None = None, technical: dict | None = None,
                ladder_levels: list | None = None) -> str:
    L = [f"# 市场监控 {run_date}  {EMOJI[level]} {level.upper()}", ""]
    if alerts:
        L += ["## 报警", *[f"- {EMOJI[a['level']]} {a['msg']}" + ("（沿用上次，数据未更新）" if a.get("repeat") else "")
                          for a in alerts], ""]
    else:
        L += ["今日无规则触发。", ""]
    L += ["## ETF", "| 标的 | 数据日 | 收盘 | 距高点 | 1日 | 200日线下方 | 月末<10月均线 |",
          "|---|---|---|---|---|---|---|"]
    for t, p in px.items():
        L.append(f"| {t} | {p['as_of']} | {_f(p['close'])} | {_f(p['drawdown'], '{:.1%}')} | "
                 f"{_f(p['ret_1d'], '{:+.1%}')} | {p['below_ma200']} | {p['trend_below_ma_month_end']} |")
    L += ["", "## 宏观 / 信用 / 情绪",
          f"- VIX {_f(macro.get('vix'), '{:.1f}')}，VIX/VIX3M {_f(macro.get('vix_term_ratio'))}",
          f"- 高收益债利差 {_f(macro.get('hy_oas'))}%（20日 {_f(macro.get('hy_oas_chg_20d'), '{:+.2f}')}pp，"
          f"较12月均值 {_f(macro.get('hy_oas_vs_12m_mean'), '{:+.2f}')}pp）",
          f"- 信用备用读数（只显示，不触发规则）：Baa−10Y {_f(macro.get('baa10y'))}%"
          f"（较12月均值 {_f(macro.get('baa10y_vs_12m_mean'), '{:+.2f}')}pp）",
          f"- 10Y-3M {_f(macro.get('t10y3m'))}%，10Y {_f(macro.get('ust_10y'))}%，"
          f"实际利率 {_f(macro.get('real_10y'))}%（20日 {_f(macro.get('real_10y_chg_20d'), '{:+.2f}')}）",
          f"- NFCI {_f(macro.get('nfci'))}，Sahm {_f(macro.get('sahm'))}",
          "", "## 规则状态", *_rule_status(st, ladder_levels)]
    if framework:
        d = framework["dims"]
        L += ["", f"## 抄底框架（数据维度，{framework['ticker']}，本轮起点 {framework['episode_start']}）",
              f"- 数据维度得分 {framework['data_score']}/4：价格{_mark(d['price'])} 恐慌{_mark(d['panic'])} "
              f"信用{_mark(d['credit'])} 宏观{_mark(d['macro'])}",
              _policy_line(framework),
              f"- 本轮最低收盘 {_f(framework['episode_low'])}（{framework['episode_low_date']}），"
              f"之后 {framework['days_since_low']} 个交易日，已反弹 {_f(framework['rebound_from_low'], '{:+.1%}')}",
              f"- 本轮 VIX 最高 {_f(framework['vix_max_in_episode'], '{:.1f}')}；"
              f"高收益债利差比本轮最高值低 {_f(framework['hy_off_peak_pp'])}pp；"
              f"首次申领 4 周均值同比 {_f(framework['icsa_4w_yoy'], '{:+.1%}')}"]
        et = framework.get("early_trigger")
        if et:
            L.append(f"- 大涨提前买条件：QQQ 连续 {et['days_above_ma200']}/{et['required']} 个交易日站上 200 日线"
                     f" → {'已满足' if et['met'] else '未满足'}")
        L += [f"- 备注：{n}" for n in framework.get("notes", [])]
    if technical:
        ma = {True: "上方", False: "下方"}.get(technical["ma50_above_ma200"], "—")
        L += [f"- 技术位置（只作参考，不计分）：RSI14 {_f(technical['rsi14'], '{:.0f}')}｜"
              f"距 200 日线 {_f(technical['vs_ma200'], '{:+.1%}')}｜50 日线在 200 日线{ma}｜"
              f"距 52 周高点 {_f(technical['dd_52w'], '{:+.1%}')}"]
    if issues:
        L += ["", "## 数据问题（缺失项不得用推测数字替代）", *[f"- {i}" for i in issues]]
    return "\n".join(L) + "\n"
