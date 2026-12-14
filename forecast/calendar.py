"""美股交易日历（纽交所常规休市规则），用来判断预测是否按时发布、哪天是一周最后一个交易日。

规格要求"预测在结果窗口开始前提交到 git"。实际执行口径：
- 预测只用发布日 t 收盘及以前的数据，算法完全确定，没有人工挑选；
- 截止时间 = t 之后下一个交易日的常规开盘（美东 09:30）。过了截止时间不再补发，只记一条"迟到未发布"。

不包含临时休市（例如国葬日）。遇到临时休市，最坏情况是那天的预测被判为迟到而不发布，不会写错数据。
"""
from __future__ import annotations

import datetime as dt
from functools import lru_cache
from zoneinfo import ZoneInfo

from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

NY = ZoneInfo("America/New_York")
REGULAR_OPEN = dt.time(9, 30)
CLOSE_DONE = dt.time(16, 15)  # 与 monitor/run.py 一致：美东 16:15 之后才把当天日线当作已收盘


class NYSEHolidays(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),  # 落在周六时纽交所不补休
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


@lru_cache(maxsize=1)
def holidays() -> frozenset:
    return frozenset(d.date() for d in NYSEHolidays().holidays(start="1990-01-01", end="2040-12-31"))


def is_session(d: dt.date) -> bool:
    return d.weekday() < 5 and d not in holidays()


def next_session(d: dt.date) -> dt.date:
    d += dt.timedelta(days=1)
    while not is_session(d):
        d += dt.timedelta(days=1)
    return d


def last_closed_session(now: dt.datetime) -> dt.date:
    """此刻已经收盘（美东 16:15 之后）的最近一个交易日。"""
    ny = now.astimezone(NY)
    d = ny.date()
    if ny.time() < CLOSE_DONE:
        d -= dt.timedelta(days=1)
    while not is_session(d):
        d -= dt.timedelta(days=1)
    return d


def issue_deadline(t: dt.date) -> dt.datetime:
    """发布日 t 的预测最晚在这个时刻之前发布：下一个交易日美东 09:30。"""
    return dt.datetime.combine(next_session(t), REGULAR_OPEN, tzinfo=NY)


def friday_of(d: dt.date) -> dt.date:
    """d 所在周（周六至周五，与 pandas W-FRI 分组一致）的周五。"""
    return d + dt.timedelta(days=(4 - d.weekday()) % 7)


def is_week_end_session(t: dt.date) -> bool:
    """t 是否为本周最后一个交易日（周五；周五休市时是周四，依此类推）。"""
    return is_session(t) and next_session(t) > friday_of(t)
