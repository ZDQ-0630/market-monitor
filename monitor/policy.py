"""抄底框架的政策维度：读 Kalshi 的 Fed 议息结果市场，算下一次还没公布结果的 FOMC 会议的加息概率。

标准（config/ips.yaml 的 entry_plan.framework.policy，计划期内不改）：
    下一次 FOMC 加息概率 < 50% 记 1 分；议息结果公布后改看再下一次会议。

- 数据来源：Kalshi 公开接口（不需要密钥）
  GET https://api.elections.kalshi.com/trade-api/v2/events?series_ticker=KXFEDDECISION&status=open&with_nested_markets=true
  每个事件是一次会议（例如 KXFEDDECISION-27JAN），下面每个市场是一个档位：
  C26 降息超过 25bp、C25 降息 25bp、H0 维持、H25 加息 25bp、H26 加息超过 25bp。
- 加息概率 = 所有加息档位（H25、H26 等，H0 不算）概率之和。
- 单个档位的概率：买一、卖一都有且价差 ≤ 0.10 美元时用中间价，否则用最近成交价。
- "下一次还没公布结果的会议" = strike_date（公布时间）晚于本次运行时间的最早一次会议。
- 读不到、格式不对、各档位概率加总明显不是 100% 时，这一项记 None（以复核为准），不估算。
"""
from __future__ import annotations

import datetime as dt
import re
from zoneinfo import ZoneInfo

import requests

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2/events"
KALSHI_PAGE = "https://kalshi.com/markets/kxfeddecision"
SERIES = "KXFEDDECISION"
SOURCE = "Kalshi Fed 议息结果市场（公开接口）"
METHOD = "买一卖一中间价；缺报价或价差大于 0.10 时用最近成交价"
MAX_SPREAD = 0.10
TOTAL_RANGE = (0.85, 1.15)   # 各档位概率加总应接近 100%，超出说明数据有问题
NY = ZoneInfo("America/New_York")
_HIKE = re.compile(r"-H(\d+)$")
_CUT = re.compile(r"-C(\d+)$")


def fetch_events(series: str = SERIES, timeout=(5, 20), retries: int = 2) -> list[dict]:
    """取 Kalshi 上该系列所有未结束的事件（含各档位市场）。失败抛异常，由调用方记录。"""
    from .fetch import HEADERS  # 复用同一个 User-Agent
    events: list[dict] = []
    cursor = ""
    for _ in range(5):  # 最多翻 5 页；实际一页就够（一年约 8 次会议）
        params = {"series_ticker": series, "status": "open", "with_nested_markets": "true", "limit": 200}
        if cursor:
            params["cursor"] = cursor
        last = None
        for i in range(retries):
            try:
                r = requests.get(KALSHI_API, params=params, timeout=timeout,
                                 headers={**HEADERS, "Accept": "application/json"})
                r.raise_for_status()
                data = r.json()
                break
            except Exception as e:  # noqa: BLE001
                last = e
        else:
            raise RuntimeError(f"Kalshi 接口读取失败：{last}")
        events += data.get("events") or []
        cursor = data.get("cursor") or ""
        if not cursor:
            break
    return events


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if 0.0 <= v <= 1.0 else None


def market_prob(m: dict) -> float | None:
    bid, ask, last = _f(m.get("yes_bid_dollars")), _f(m.get("yes_ask_dollars")), _f(m.get("last_price_dollars"))
    if bid is not None and ask is not None and ask >= bid and ask - bid <= MAX_SPREAD and ask > 0:
        return (bid + ask) / 2
    return last


def _parse_time(s) -> dt.datetime | None:
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


def _kind(m: dict) -> str | None:
    """hike / hold / cut；认不出返回 None。先看代码后缀，再看中文/英文说明。"""
    t = str(m.get("ticker") or "")
    h = _HIKE.search(t)
    if h:
        return "hike" if int(h.group(1)) > 0 else "hold"
    if _CUT.search(t):
        return "cut"
    label = str(m.get("yes_sub_title") or "").lower()
    if label.startswith("hike"):
        return "hike"
    if label.startswith("cut"):
        return "cut"
    if "maintain" in label or "hold" in label or "no change" in label:
        return "hold"
    return None


def label_zh(label) -> str:
    t = str(label or "")
    for a, b in (("Hike >", "加息超过 "), ("Cut >", "降息超过 "), ("Hike ", "加息 "), ("Cut ", "降息 "),
                 ("Fed maintains rate", "维持不变"), ("bps", "bp")):
        t = t.replace(a, b)
    return t


def next_meeting(events: list[dict], now: dt.datetime) -> dict | None:
    """公布时间晚于 now 的最早一次会议。"""
    best = None
    for e in events:
        ts = _parse_time(e.get("strike_date"))
        if ts is None:  # 没有 strike_date 时用档位市场的收盘时间
            closes = [_parse_time(m.get("close_time")) for m in e.get("markets") or []]
            closes = [c for c in closes if c is not None]
            ts = max(closes) if closes else None
        if ts is None or ts <= now:
            continue
        if not any(str(m.get("status")) == "active" for m in e.get("markets") or []):
            continue
        if best is None or ts < best[0]:
            best = (ts, e)
    return None if best is None else {"announce_at": best[0], "event": best[1]}


def evaluate(events: list[dict], now: dt.datetime, threshold: float = 0.5) -> tuple[dict | None, list[str]]:
    """返回 (政策维度详情, 问题列表)。详情为 None 表示这一项以复核为准。"""
    issues: list[str] = []
    nm = next_meeting(events, now)
    if nm is None:
        return None, ["政策维度：Kalshi 上没有找到还没公布结果的 FOMC 会议，本次以复核为准"]
    e, at = nm["event"], nm["announce_at"]
    bins, total, hike = [], 0.0, 0.0
    n_hike = 0
    for m in e.get("markets") or []:
        kind = _kind(m)
        p = market_prob(m)
        if kind is None or p is None:
            return None, [f"政策维度：Kalshi {e.get('event_ticker')} 的档位 {m.get('ticker')} 读不出类型或价格，本次以复核为准"]
        total += p
        if kind == "hike":
            hike += p
            n_hike += 1
        bins.append({"ticker": m.get("ticker"), "label": m.get("yes_sub_title"), "label_zh": label_zh(m.get("yes_sub_title")),
                     "kind": kind, "prob": round(p, 4),
                     "yes_bid": _f(m.get("yes_bid_dollars")), "yes_ask": _f(m.get("yes_ask_dollars")),
                     "last": _f(m.get("last_price_dollars"))})
    if n_hike == 0:
        return None, [f"政策维度：Kalshi {e.get('event_ticker')} 没有加息档位，本次以复核为准"]
    if not (TOTAL_RANGE[0] <= total <= TOTAL_RANGE[1]):
        return None, [f"政策维度：Kalshi {e.get('event_ticker')} 各档位概率加总 {total:.0%}，明显不是 100%，本次以复核为准"]
    detail = {
        "meeting_date": at.astimezone(NY).date().isoformat(),
        "announce_at_utc": at.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "event_ticker": e.get("event_ticker"),
        "hike_prob": round(hike, 4),
        "total_prob": round(total, 4),
        "threshold": threshold,
        "met": hike < threshold,
        "bins": bins,
        "method": METHOD,
        "source": SOURCE,
        "url": KALSHI_PAGE,
        "read_at_utc": now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return detail, issues


def policy_dimension(now: dt.datetime, threshold: float = 0.5, fetcher=None) -> tuple[dict | None, list[str]]:
    """抓取 + 计算。任何失败都只记问题、返回 None，不让整个运行失败。
    问题文字里不出现"缺失"二字：ran_today 见到"缺失"会让每小时的定时重跑一整天。"""
    fetcher = fetcher or fetch_events
    try:
        events = fetcher()
    except Exception as e:  # noqa: BLE001
        return None, [f"政策维度：Kalshi 读取失败（{str(e)[:160]}），本次以复核为准"]
    try:
        return evaluate(events, now, threshold)
    except Exception as e:  # noqa: BLE001
        return None, [f"政策维度：Kalshi 数据解析失败（{str(e)[:160]}），本次以复核为准"]
