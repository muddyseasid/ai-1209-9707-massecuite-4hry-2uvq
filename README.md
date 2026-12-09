> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 制糖结晶罐糖膏饱和度梯度累积与批处理 (`massecuite_grad`)

面向制糖真空结晶罐起晶控制场景的纯 Python 3.11 标准库后端服务：将各真空罐采样的晶种糖膏锤度（Brix）、过饱和度、晶粒含量与真空度微批数据，经过温度补偿归一化、填充槽位掩码、精确有理数加权最小二乘分片合并与梯度累积调度，产出跨罐、跨切批形态一致的起晶控制权重，并提供 SQLite WAL 规则版本账本、伪晶离群罐隔离与迟到撤回对账功能。

## 目录结构

- `src/massecuite_grad/pan_lot_intake/` — 结晶罐采样批次接入、时间窗边界校验、规范排序与补齐切片
- `src/massecuite_grad/brix_mask_align/` — 温度补偿锤度缩放、失效传感器隔离、补齐零掩码与锚点平移统计
- `src/massecuite_grad/crystal_merge_core/` — 基于 `Fraction`/`Decimal` 的精确加权最小二乘正规方程分片合并
- `src/massecuite_grad/syrup_grad_sched/` — 起晶控制权重梯度累积、L2 范数裁剪与版本化步长调度
- `src/massecuite_grad/falsegrain_gate/` — 伪晶异常罐隔离、迟到罐撤回阻断与跨批对拍门控
- `src/massecuite_grad/sugar_rule_wal/` — SQLite WAL 起晶规则版本账本、检查点快照、幂等提交与乐观锁回滚
- `src/massecuite_grad/pan_audit_check/` — 归约前后权重对账汇总与全链路编排引擎（`RLock` 串行化多罐交错提交）
- `src/massecuite_grad/brix_replay_bench/` — 五态切批等价对拍器与 `tracemalloc` 线性吞吐基准
- `src/massecuite_grad/shadow_canary_rollout/` — 新规程影子对照试算、自动接管门限（观测/稳定性/振荡/投种截止）与守护窗口超差即时回滚
- `src/massecuite_grad/cli.py` — 命令行入口（`demo` / `bench` / `fault-replay` / `shadow-demo` / `serve`）
- `src/massecuite_grad/http_api.py` — 标准库 `ThreadingHTTPServer` 诊断与控制 API
- `tests/` — 分模块单元测试与 CLI/HTTP 冒烟测试

## 影子试算与自动接管

新规程启用不会立即改变正式起晶提示：先通过 `POST /api/v1/pan/shadow/candidates` 注册为影子候选，每批正式报样后系统用同构管线对候选规程做隔离试算（不写正式检查点、不推进修订号），并在 `shadow_trial_runs` 中留存两版权重/偏置的逐批对照。满足观测批数、超差门限、稳定性收紧带且无方向振荡后，系统自动原子接管；到达投种截止时间且硬门限通过时可提前接管。接管后的守护窗口内任一批超差，立即回滚到旧版并冻结候选。详见 [docs/SPEC.md](docs/SPEC.md) 2.1 节与 [docs/DESIGN.md](docs/DESIGN.md)。

## 快速运行

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m massecuite_grad.cli demo
PYTHONPATH=src python3 -m massecuite_grad.cli bench --items 1500 --batch-size 50
PYTHONPATH=src python3 -m massecuite_grad.cli fault-replay
PYTHONPATH=src python3 -m massecuite_grad.cli shadow-demo
PYTHONPATH=src python3 -m massecuite_grad.cli serve --host 0.0.0.0 --port 8000
```

## Docker Compose 部署

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18396/healthz
```
