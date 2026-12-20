// market-monitor 外部定时触发（Cloudflare Workers）
// GitHub Actions 的定时触发经常被推迟几个小时甚至丢掉；这个 Worker 按点检查仓库里的数据日，
// 落后时调用 workflow_dispatch 让 daily-monitor 立即运行。
// 需要一个加密密钥 GITHUB_TOKEN：fine-grained 令牌，只授权 market-monitor 一个仓库，权限只有 Actions: Read and write。
// 打开 Worker 网址只显示状态；加 ?dispatch=1 强制触发一次（15 分钟内已有运行时不触发），用来测试。

const REPO = "ZDQ-0630/market-monitor";
const WORKFLOW = "daily.yml";
const API = "https://api.github.com/repos/" + REPO;

function gh(env, path, init = {}) {
  return fetch(API + path, {
    ...init,
    headers: {
      "Authorization": "Bearer " + env.GITHUB_TOKEN,
      "Accept": "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "market-monitor-trigger",
      ...(init.headers || {}),
    },
  });
}

// 与 monitor/run.py 的 expected_data_date 相同：美东最近一个 16:15 之后已收盘的工作日（不认节假日）
function expectedDataDate(now = new Date()) {
  const p = Object.fromEntries(new Intl.DateTimeFormat("en-US", {
    timeZone: "America/New_York", year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", hourCycle: "h23",
  }).formatToParts(now).map((x) => [x.type, x.value]));
  const d = new Date(Date.UTC(+p.year, +p.month - 1, +p.day));
  if (+p.hour * 60 + +p.minute < 16 * 60 + 15) d.setUTCDate(d.getUTCDate() - 1);
  while (d.getUTCDay() === 0 || d.getUTCDay() === 6) d.setUTCDate(d.getUTCDate() - 1);
  return d.toISOString().slice(0, 10);
}

async function latestDataDate(env) {
  const r = await gh(env, "/contents/reports/latest.json?ref=main", {
    headers: { "Accept": "application/vnd.github.raw+json" },
  });
  if (!r.ok) throw new Error("读取 latest.json 失败：HTTP " + r.status);
  const d = await r.json();
  const asOf = Object.values(d.etf || {}).map((e) => e && e.as_of).filter(Boolean).sort();
  return asOf.length ? asOf[asOf.length - 1] : null;
}

async function recentRuns(env) {
  const r = await gh(env, `/actions/workflows/${WORKFLOW}/runs?per_page=5`);
  if (!r.ok) throw new Error("读取运行列表失败：HTTP " + r.status);
  return (await r.json()).workflow_runs || [];
}

async function dispatch(env) {
  const r = await gh(env, `/actions/workflows/${WORKFLOW}/dispatches`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ref: "main" }),
  });
  return r.status; // 成功是 204
}

async function check(env, { force = false } = {}) {
  const expected = expectedDataDate();
  const latest = await latestDataDate(env);
  const runs = await recentRuns(env);
  const busy = runs.some((x) => x.status === "queued" || x.status === "in_progress");
  const lastCreated = runs.length ? Date.parse(runs[0].created_at) : 0;
  const recent = Date.now() - lastCreated < 15 * 60 * 1000;
  const stale = !latest || latest < expected;
  let action = "none", status = null;
  if (busy) action = "skip: 已有运行在排队或进行中";
  else if (force && recent) action = "skip: 15 分钟内已有运行";
  else if (stale || force) { status = await dispatch(env); action = "dispatched"; }
  const out = { expected, latest, stale, busy, force, action, dispatch_status: status,
                checked_at_utc: new Date().toISOString() };
  console.log(JSON.stringify(out));
  return out;
}

export default {
  async scheduled(event, env, ctx) {
    ctx.waitUntil(check(env));
  },
  async fetch(request, env) {
    const force = new URL(request.url).searchParams.get("dispatch") === "1";
    try {
      return Response.json(await check(env, { force }));
    } catch (e) {
      return Response.json({ error: String(e && e.message || e) }, { status: 500 });
    }
  },
};
