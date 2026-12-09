# forecast：可打分的市场概率引擎

这个目录和 `monitor/`（IPS 规则监控）完全分开。它不读取也不修改 `config/ips.yaml`，不产生任何交易信号。

- `forecast_spec.yaml`：预注册规格。写明预测什么、用什么模型、怎么打分、什么情况下淘汰模型。提交后不改写，改动一律发布新版本。
- 账本（只追加）：
  - `data/forecast_ledger.csv`：每次发布的预测
  - `data/forecast_outcomes.csv`：结果窗口结束后的实际结果
  - `data/claude_notes.csv`：Claude 影子调整的理由和反转条件
- 预测在结果出来之前提交到 git，提交时间就是时间戳证明。

状态（2026-12-09）：规格 v1.0 已冻结；历史回放进行中；实时预测代码在回放检查通过后加入。
