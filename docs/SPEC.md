# 系统契约与接口规范 (`SPEC.md`)

## 1. 数据输入契约

每条真空结晶罐糖膏采样记录包含以下字段：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `pan_id` | `str` | 结晶罐编号（如 `PAN-A1`） |
| `lot_id` | `str` | 煮糖批号（如 `LOT-2026-01`） |
| `sample_ts_ms` | `int` | 采样毫秒时间戳 |
| `brix_raw` | `float` | 实测折光锤度（°Bx） |
| `temp_c` | `float` | 糖膏温度（°C） |
| `supersaturation` | `float` | 过饱和度比值 |
| `crystal_pct` | `float` | 晶粒含量百分比 |
| `vacuum_kpa` | `float` | 罐内真空度（kPa） |
| `seeding_target` | `float` | 起晶控制目标响应 |
| `pan_weight` | `float` | 样本置信权重（>0） |
| `is_pad` | `bool` | 微批尾部补齐标记 |

## 2. 状态与版本契约

- 规则版本记录（`RuleProfile`）：包含 `rule_version`、`revision`、`reference_temp_c`、`brix_temp_coeff`、`ridge_lambda`、`base_lr`、`max_grad_norm`、`falsegrain_z_limit`。
- 提交批次必须携带 `batch_id`、`rule_version`、`expected_revision` 与 `idempotency_key`。
- 发生规则回滚或迟到结晶罐撤回时：
  - 对应 `rule_version` 之后的新版本提交记录及检查点标记为 `frozen`；
  - 被撤回的 `pan_id` 写入撤回账本并从后续活跃分片合并中剥离；
  - 对受影响批次重建安全检查点并记录对账差异。

### 2.1 影子试算与自动接管契约

新规程上线不允许直接改变正式起晶提示，必须先以影子候选（`shadow` 状态）注册并与正式规程同批对照试算：

- `POST /api/v1/pan/shadow/candidates` 注册的规则写入 `rule_versions`（`status='shadow'`）与 `shadow_candidates`，**不修改** `active_version`/`active_revision`，不能接收正式提交。
- 每次正式批次提交后，编排引擎对所有 `shadow`/`guarding` 候选各执行一次与正式管线同构的隔离试算，结果写入 `shadow_trial_runs`；影子累积权重仅存于协调器内存与试算历史，不产生正式检查点、不推进正式修订号。
- 影子态从注册时的正式检查点权重起步，保证对照的是同一批糖膏在两版规程下的增量差异；多罐交错提交由工作台 `RLock` 串行化。
- 自动接管门（`ShadowCanaryConfig`）必须同时满足：观测批数 ≥ `min_observation_batches`、逐维权重最大差 ≤ `weight_takeover_tol`、偏置差 ≤ `bias_takeover_tol`、最近 `stable_run_batches` 批处于 `stable_run_tol_ratio` 收紧带内、且方向振荡检测（`oscillation_eps`）未触发。
- 当 `sample_ts_ms` 到达 `seeding_deadline_ms` 且硬性容差与振荡门仍通过时，允许以 `promote_deadline` 决策提前接管，避免错过投种窗口；硬门不通过则保持 `hold_deadline_breach`，杜绝在起晶边界来回切换。
- 接管为单事务原子操作：旧规则置 `superseded`、候选置 `guarding` 并成为 `active_version`，记录 `guard_rollback_target` 与 `shadow_promote` 审计。
- 守护窗口（`TakeoverGuardConfig.guard_batches`）内每批继续与旧版基线对照，任一批权重差超过 `weight_guard_tol` 或偏置差超过 `bias_guard_tol`，立即原子回滚到 `guard_rollback_target`，候选置 `aborted`、相关版本与批次冻结，并写 `shadow_guard_rollback` 审计；守护全部通过后候选转为 `active`。

## 3. CLI 子命令规范

- `python3 -m massecuite_grad.cli demo`：运行多罐微批起晶对齐流程并输出 JSON 摘要（含批间最大偏差、有效/隔离罐数、版本修订号、对账编号）。
- `python3 -m massecuite_grad.cli bench --items 1500 --batch-size 50`：运行可配置规模的线性吞吐、P95 延迟与 `tracemalloc` 峰值内存探测。
- `python3 -m massecuite_grad.cli fault-replay`（别名 `fuzz`）：执行乱序、变切批、补齐槽位、大基线偏移、失效传感器与迟到撤回故障回放校验。
- `python3 -m massecuite_grad.cli shadow-demo`：演示新规程影子注册、逐批对照、自动接管与守护窗口（含回滚事件）的完整生命周期。
- `python3 -m massecuite_grad.cli serve --host 0.0.0.0 --port 8000`：启动标准库 HTTP API 服务。

## 4. HTTP API 规范

| 方法与路径 | 说明 |
| --- | --- |
| `GET /healthz` | 存活与 SQLite WAL 状态检查 |
| `GET /routes` | 已注册 HTTP 路由清单 |
| `GET /api/v1/pan/state` | 当前激活规则版本、修订号、起晶控制权重及冻结状态 |
| `POST /api/v1/pan/batches` | 提交多罐微批记录，返回归约权重、分片合并摘要、审计编号与影子试算对照 |
| `POST /api/v1/pan/policies/rollback` | 回滚至目标规则版本（可附带迟到罐撤回列表），冻结陈旧批次并返回恢复权重 |
| `GET /api/v1/pan/audit` | 返回近期归约前后对账记录与撤回隔离明细 |
| `POST /api/v1/pan/shadow/candidates` | 注册影子候选规程及接管/守护门限，不改动正式提示 |
| `GET /api/v1/pan/shadow/candidates` | 查询全部影子候选状态、接管决策与剩余守护批数 |
| `GET /api/v1/pan/shadow/trials?rule_version=&limit=` | 查询候选与正式规程的逐批对照试算历史 |
| `POST /api/v1/pan/shadow/abort` | 中止影子候选（接管前或守护期），停止后续试算 |
| 其他路径 | 返回 `404 Not Found` |
