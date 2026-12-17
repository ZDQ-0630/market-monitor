"""所有测试都不访问网络：Kalshi 接口默认换成一个直接失败的假函数。
需要 Kalshi 数据的测试自己把 policy_fetcher 传进去。"""
import pytest

from monitor import policy


@pytest.fixture(autouse=True)
def _no_kalshi(monkeypatch):
    def offline(*a, **k):
        raise RuntimeError("测试环境不访问网络")
    monkeypatch.setattr(policy, "fetch_events", offline)
