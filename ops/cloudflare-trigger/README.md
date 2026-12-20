# Cloudflare 外部定时触发

GitHub Actions 的定时触发大多会被推迟几个小时或直接丢掉（2026-12-15 至 12-19，每天排了 12 次，实际只跑了 2–3 次）。
这个 Cloudflare Worker 按点检查仓库里的数据日，落后时调用 `workflow_dispatch` 让 `daily-monitor` 立即运行。

- 时间（新加坡）：周二至周六 05:30、06:30、07:30、09:30。数据日已是最新时什么都不做。
- 已有运行在排队或进行中时不触发，不会叠加。
- 打开 Worker 的网址只显示状态（应有数据日、仓库数据日、是否落后）；加 `?dispatch=1` 强制触发一次，15 分钟内已有运行时不触发。
- 密钥：`GITHUB_TOKEN`，在 Cloudflare 里存成加密密钥（Secret）。fine-grained 令牌，只授权 `market-monitor`，权限只有 Actions: Read and write。代码里没有令牌。

文件：`worker.js`（代码）、`wrangler.toml`（名称和 4 个定时，UTC）。在 Cloudflare 网页里部署时，把 `worker.js` 贴进编辑器，在 Settings → Triggers 里加同样的 4 条 Cron。
