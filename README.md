> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# hip_ball_density — 氮化硅轴承球热等静压致密度微批分片聚合系统

面向氮化硅（$Si_3N_4$）陶瓷轴承球热等静压（HIP）烧结产线的致密度建模与微批分片聚合服务，纯 Python 3.11 标准库实现（零第三方依赖），提供确定性乱序/分片等价归约、传感器异常保护、孔隙率漂移仲裁及 SQLite WAL 版本化检查点台账。

## 快速运行

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行主链路演示（输出五态一致性及漂移诊断 JSON）
PYTHONPATH=src python3 -m hip_ball_density.cli demo

# 运行线性吞吐与内存基准
PYTHONPATH=src python3 -m hip_ball_density.cli bench --items 1500 --batch-size 50

# 运行故障回放校验
PYTHONPATH=src python3 -m hip_ball_density.cli fault-replay

# 运行新旧烧结策略同炉双跑演示（自动切换、超差回滚、迟到重放拒绝）
PYTHONPATH=src python3 -m hip_ball_density.cli shadow-demo

# 启动 HTTP 服务（默认 0.0.0.0:8000）
PYTHONPATH=src python3 -m hip_ball_density.cli serve --host 0.0.0.0 --port 8000
```

## 容器部署

```bash
docker compose up -d --build
curl http://127.0.0.1:18399/healthz
```

## 主要接口

- `GET /healthz`：服务健康检查与当前烧结策略版本状态
- `GET /routes`：可用 HTTP 路由列表
- `GET /api/v1/hip/state`：当前模型权重、偏置、活跃策略版本与修订号（含影子试跑状态）
- `POST /api/v1/hip/batches`：提交 HIP 烧结批次遥测记录并执行校验、聚合与检查点落盘；试跑期间同炉触发新旧策略双跑侧车，提升后进入观察窗
- `POST /api/v1/hip/policies/rollback`：策略版本回滚或迟到批次撤回，自动冻结旧版状态
- `GET /api/v1/hip/audit`：查询 WAL 审计流水、检查点状态、料篮隔离记录及版本化欠烧预警
- `POST /api/v1/hip/shadow/trials`：登记候选烧结策略（如调整烧结气压尺度 `min_scale_floor` 或气孔阈值 `porosity_drift_limit`），启动同炉双跑
- `GET /api/v1/hip/shadow/trials/current`：查询当前试跑生命周期、保留的双跑结果与版本化欠烧预警
- `POST /api/v1/hip/shadow/batches`：纯影子评估单炉数据，只读生产状态、绝不回写正式权重；迟到或重放结果返回 `IGNORED_LATE_OR_REPLAY`
- `POST /api/v1/hip/shadow/abort`：人工终止运行中的试跑，不影响正式策略

## 影子试跑（同炉双跑）裁决规则

- **隔离性**：候选策略在路由内持有独立内存模型态，双跑期间生产权重、偏置与修订号不变；切换仅通过 WAL 台账的策略发布/回滚回调完成。
- **乱序分片一致性**：候选策略对同一炉数据分别跑整炉归约与料篮乱序分片归约，要求权重/偏置/损失差不超过 `parity_tolerance` 且规范摘要一致，压力大偏移下同样必须成立，否则试跑废弃（不切换）。
- **版本化欠烧预警**：门控拒绝（欠烧）按策略版本分别记录；新旧策略对同一炉判定不一致即产生分歧计数，超 `max_underburn_disagreements` 则废弃候选。
- **系统裁决切换**：达到 `min_evaluated_furnaces` 个不同炉次且全部通过一致性、分歧与耗时/峰值内存预算后，由系统自动提升候选，人工无法提前切换。
- **超差回滚**：提升后观察窗（`guard_observation_batches` 个生产炉次）内出现欠烧，立即自动回滚到旧版并冻结候选检查点；迟到或重放的试跑结果在试跑终态后一律拒绝，不能再次触发切换。
- **资源预算**：每次影子评估用 `tracemalloc` 与单调时钟计量峰值内存和耗时，超限计入预算违约，违约数超 `max_budget_breaches` 即废弃；保留结果数受 `max_retained_results` 环形上限约束。
