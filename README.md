# market-monitor：美股 ETF 状态监控（低频、规则驱动）

**分工**：Python（GitHub Actions 免费运行）负责数字、信号和提醒；每周的新闻复盘交给 Gemini 的定时操作；Claude 只在改规则、改代码和做重大判断时用。
**原则**：每月按规则决策，每日只做监控；绝大多数日子应当是"⚪ 无事"。

**决策卡（手机打开）**：<https://zdq-0630.github.io/market-monitor/> —— 最上面是买卖信号（买 / 持有 / 防守），下面是离每个触发还有多远、预测引擎的参考区间和概率、历史图。只整理规则状态和统计事实，不是投资建议。

## 每天发生什么
| 新加坡时间 | 谁 | 做什么 |
|---|---|---|
| 05:30 左右（周二–周六） | GitHub Actions，由 Cloudflare 准点触发 | 拉取 FRED 宏观/信用数据和 ETF 价格 → 计算指标 → 对照 `config/ips.yaml` 规则 → 预测、决策卡、买卖信号 → 写入 `reports/`、`data/`、`docs/` 并提交。数据没到时，Cloudflare 在 06:30、07:30、09:30 再触发，GitHub 自己的定时每小时兜底 |
| 同一次运行 | `signals/notify.py` | 每周最后一个交易日之后发一条买卖信号；信号变化、到期、QQQ 单日 ±3% 或 5 日 ±7%、VIX ≥ 30、一级数据公布时加发一条，写明涨跌概率从多少变到多少。做法是开一条 issue 并 @ 仓库主人，由 GitHub 发邮件和手机推送 |
| 周日 | Gemini 定时操作 | 市场复盘（新闻和解读），不参与规则判断 |

每周必有一条消息，所以周六上午没收到，就说明系统出了问题。

## 报警等级
- 🔴 **红色（规则触发，需要行动）**：抄底阶梯越过新档位；"两把钥匙"降风险规则触发或解除
- 🟡 **黄色（观察，不行动）**：VIX ≥ 30、VIX 期限结构倒挂、高收益债利差 20 日走阔、NFCI > 0、跌破 200 日线、单日 ±4%、只有一把钥匙转动
- ⚪ **白色**：无事

## 文件
- `config/ips.yaml`：你的投资规则和阈值（**阈值都是待回测的初始参数**；规则每年最多改一次）；末尾的 `entry_plan` 是一次性的建仓执行计划，不算规则修改
- `CHANGELOG.md`：规则和代码的每次改动
- `monitor/`：采集（`fetch.py`）、指标（`indicators.py`）、规则（`rules.py`）、报告（`report.py`）、入口（`run.py`）
- `data/snapshots.csv`：只追加的点时快照，以后用于复盘和回测，不会产生前视偏差
- `data/state.json`：规则状态（同一档位只报警一次）
- `reports/latest.json`、`reports/daily/*.md`：机器摘要和每日日报（含抄底框架的数据维度 `framework` 和技术位置 `technical`）
- `forecast/`：可打分的预测引擎（规格、模型、账本、打分），与 IPS 规则分开，见 `forecast/README.md`
- `signals/`：买卖信号（`notify.py` 发消息；`build.py` → `docs/signal.json`、`reports/signal_latest.md`、`data/signal_log.csv`），历史检验在 `signals/research/`
- `config/events.yaml`：FOMC、CPI、非农、PCE 的官方日期，用来判断昨晚有没有大事
- `dashboard/build.py`：把规则状态、预测和历史序列整理成 `docs/dashboard.json`
- `docs/`：决策卡网页（GitHub Pages，`main` 分支的 `/docs` 目录）；页面打开时读取最新的 `dashboard.json`
- `tests/`：离线测试（合成数据），每次运行前自动执行

## 上线步骤
1. 在 GitHub 新建仓库（公开仓库的 Actions 分钟数不限；私有仓库在免费计划下每月 2,000 分钟，本任务每月约用 45 分钟）。
2. 上传本文件夹全部内容（包括 `.github/workflows/daily.yml`）。
3. 推送代码后工作流会自动运行一次（也可在 **Actions → daily-monitor → Run workflow** 手动运行），确认 `reports/` 下生成了文件。
4. 在 GitHub 的 Settings → Notifications 里打开 Participating 的邮件或手机通知，才收得到买卖信号。

## 已知限制
- yfinance 是非官方接口，在 GitHub 的共享 IP 上可能被限流；失败时会回退到 Stooq（未做股息复权），并写入 `data_issues`。
- FRED 的部分序列（如 ICE 高收益债利差）的历史长度可能受授权限制；12 个月均值只需要最近约 252 个交易日。
- GitHub 的定时任务实际经常延迟几个小时，偶尔会丢，所以设了备用定时；运行时美股还没收盘的话，当天未完成的日线会被丢掉，不会把盘中价当收盘价。公开仓库如果 60 天没有任何活动，定时任务会被自动停用（每日自动提交通常就算活动）。
- 美股休市日价格不会更新，系统会标注"数据未更新"，并且不会重复报警。
