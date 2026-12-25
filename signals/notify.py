"""把买卖信号发到手机：在仓库开一条 issue 并 @ 仓库主人，GitHub 发邮件，装了 GitHub App 还有手机推送。

用法：python -m signals.notify（只在 GitHub Actions 里真正发送；本地没有 GITHUB_TOKEN 时只打印）

不经过任何 AI，不占 Claude 或 Gemini 的额度。什么时候发：
- 一周最后一个交易日的数据到了：周报
- signal.json 的 alert.notify 为真：大事提醒（信号变化、到期、趋势钥匙、大跌大涨、VIX、一级数据）
两件事撞在一起就合成一条。发过什么记在 data/notified.json：重跑不重复发，同一天晚到的新事件会补发。
issue 不自动关闭，因为关闭会再触发一次通知。内容和公开网页相同，不含金额。
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import requests

from forecast import calendar as cal
from signals.build import updown_table

ROOT = Path(__file__).resolve().parents[1]
STATE = "data/notified.json"
PAGE = "https://zdq-0630.github.io/market-monitor/"
ICON = {"buy": "🟢", "hold": "⚪", "protect": "🔴"}
ORDER = ["signal_change", "new_item", "month_gate", "trend_key", "macro_key", "near_protect",
         "day_down_3", "week_down_7", "vix_30", "day_up_3", "week_up_7"]          # 标题只写最重要的一件；一级数据排最后


SHOCK = {"day_down_3", "week_down_7", "vix_30", "day_up_3", "week_up_7"}


def _rank(r: dict) -> int:
    return ORDER.index(r["code"]) if r["code"] in ORDER else len(ORDER)


def compose(s: dict, reasons: list[dict], weekly: bool, owner: str) -> tuple[str, str]:
    b, m = s["brief"], s.get("market") or {}
    reasons = sorted(reasons, key=_rank)
    icon = ICON[s["signal"]]
    odds = s["forecast"].get("odds")
    top = reasons[0]["code"] if reasons else None
    if not reasons or (weekly and top not in SHOCK | {"signal_change", "new_item"}):
        ud = {r["h"]: r["up"]["p"] for r in (s["forecast"].get("updown") or {}).get("QQQ") or []}
        title = f"{icon} {s['headline']}" + (f"｜QQQ 一个月后上涨概率 {ud[20]:.0%}" if 20 in ud else "")
    elif top == "signal_change":
        title = f"{icon} {reasons[0]['title']}"
    elif top in SHOCK and odds:
        title = f"{icon} {reasons[0]['title']}｜一个月后上涨概率 {odds['up'][0]:.0%} → {odds['up'][1]:.0%}｜信号不变：{s['label']}"
    else:
        title = f"{icon} {reasons[0]['title']}｜信号不变：{s['label']}"
    lines = [f"@{owner} 数据截至美东 {s['data_date']} 收盘", ""]
    for r in reasons:
        link = f"，数字见[官方发布]({r['url']})" if r.get("url") else ""
        move = f"；当天 QQQ {m['day']:+.1%}" if r["code"].startswith("release_") and m.get("day") is not None else ""
        lines.append(f"- **大事**：{r['title']}{link}{move}" + (f"。{r['history']}" if r.get("history") else ""))
    if odds and any(r["code"] in SHOCK for r in reasons):
        lines.append("- **概率变化**（QQQ 一个月后，出事前 → 现在）：" + "，".join(
            f"{n} {odds[k][0]:.0%} → {odds[k][1]:.0%}" for k, n in (("up", "上涨"), ("dn", "跌超 5%"), ("gain", "涨超 5%"))))
    lines += [f"- **怎么做**：{b['do']}", f"- **卖**：{b['sell']}"]
    if weekly:
        week = "；".join(f"{w['date'][5:]} {w['events']}" for w in s.get("week") or [])
        if m.get("week") is not None:
            lines.append(f"- **本周**：QQQ {m['week']:+.1%}（含分红）" + (f"；{week}" if week else ""))
        if b.get("updown"):
            lines.append(f"- **涨跌**：{b['updown']}（表在下面）")
        lines += [f"- **区间**：{b['forecast']}", f"- **历史**：{b['history']}"]
    if b.get("watch"):
        lines.append("- **接下来看**：" + "；".join(b["watch"]))
    if weekly and s["forecast"].get("updown"):
        lines += ["", "**涨跌概率**（和这天收盘比；括号里是平时；大跌、大涨指超过期限后面写的幅度）", "", *updown_table(s["forecast"])[:-1]]
    if s["sell"].get("due") or any(x["key"].startswith(("entry_", "core_back")) for x in s["items"]):
        lines += ["", "成交以后告诉 Claude 日期，信号才会切到下一步。"]
    lines += ["", f"[决策卡]({PAGE})｜{s['disclaimer']}"]
    return title, "\n".join(lines)


def send(title: str, body: str, repo: str, token: str) -> str:
    r = requests.post(f"https://api.github.com/repos/{repo}/issues", json={"title": title, "body": body}, timeout=30,
                      headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
    r.raise_for_status()
    return r.json()["html_url"]


def run(root: Path = ROOT, env: dict | None = None) -> str | None:
    env = os.environ if env is None else env
    s = json.loads((root / "docs/signal.json").read_text(encoding="utf-8"))
    p = root / STATE
    sent = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    day = s["data_date"]
    last = sent.get("alert") or {}
    done = last.get("codes", []) if last.get("date") == day else []
    reasons = [r for r in s["alert"]["reasons"] if r["code"] not in done]
    weekly = cal.is_week_end_session(dt.date.fromisoformat(day)) and sent.get("weekly", "") < day
    if not weekly and not reasons:
        print("没有要发的")
        return None
    title, body = compose(s, reasons, weekly, env.get("GITHUB_REPOSITORY_OWNER", "owner"))
    token, repo = env.get("GITHUB_TOKEN"), env.get("GITHUB_REPOSITORY")
    if not token or not repo:
        print(f"（没有 GITHUB_TOKEN，只打印）\n{title}\n\n{body}")
        return None
    link = send(title, body, repo, token)
    if weekly:
        sent["weekly"] = day
    if reasons:
        sent["alert"] = {"date": day, "codes": done + [r["code"] for r in reasons]}
    p.write_text(json.dumps(sent, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"已发送：{title} {link}")
    return link


if __name__ == "__main__":
    run()
