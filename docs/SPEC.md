# 数据契约与接口规范（SPEC）

## 1. 烧结遥测输入字段

每条氮化硅轴承球 HIP 烧结样本记录包含以下字段：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `sample_id` | `str` | 球批样本唯一标识（用于规范排序键） |
| `furnace_run_id` | `str` | 热等静压炉次编号 |
| `basket_id` | `str` | 炉膛料篮分片标识（如 `BASKET-TOP-A`） |
| `soak_ts_ms` | `int` | 保温保压采样时间戳（毫秒） |
| `pressure_mpa` | `float` | 氮气等静压压力（MPa） |
| `temp_c` | `float` | 热电偶测温（°C） |
| `green_density_pct` | `float` | 烧前素坯相对密度（%） |
| `n2_dwell_min` | `float` | 高压保温保压时长（分钟） |
| `target_density_pct` | `float` | 烧后实测致密度（%） |
| `is_padding` | `bool` | 微批补齐填充槽位标记 |
| `sentinel_tag` | `str` | 传感器质量标签（`OK` / `MISSING` / `NON_FINITE` / `PAD`） |

## 2. 时间窗与掩码规则

- 允许进入当前微批切片的时间范围为 `[window_start_ms - grace_late_ms, window_end_ms]`。
- 超出 `window_end_ms` 的样本计入未来穿越拦截计数；早于下界的样本计入过期迟到拒绝计数。
- 填充槽位、缺失哨兵值及非有限浮点数在标准化与归约阶段保持零权重与零梯度贡献。

## 3. 策略版本与 HTTP API 契约

- `POST /api/v1/hip/batches` 需携带 `policy_version`、`expected_revision`、`idempotency_key`、`window` 及 `records`。
- 相同 `idempotency_key` 与相同批次摘要重复提交返回 `200`（`DEDUPLICATED`）且不推进修订号；修订号冲突或策略版本过期返回 `409`。
- `POST /api/v1/hip/policies/rollback` 支持将活跃策略回滚至指定历史版本或撤回指定批次摘要，并同步冻结依赖旧版本的检查点。

## 4. 影子试跑（同炉双跑）契约

- `POST /api/v1/hip/shadow/trials` 携带 `candidate_policy_version` 与可选 `policy_overrides`（支持 `min_scale_floor`、`porosity_drift_limit` 等烧结气压尺度/气孔阈值调整）及预算门限，登记 `RUNNING` 试跑；已有运行中试跑或候选版本与在役版本相同时返回 `409`。
- `POST /api/v1/hip/shadow/batches` 对同一炉遥测分别执行在役策略整炉归约、候选策略整炉归约与候选策略料篮乱序分片归约；该接口只读生产模型态，不写入 WAL 检查点、不推进修订号。
- 候选策略整炉与分片结果必须满足 `max(|Δweights|, |Δbias|, |Δloss|) <= parity_tolerance` 且 `canonical_digest` 完全一致；不满足时试跑转为 `ABANDONED`，不触发切换。
- 门控欠烧拒绝按 `policy_version` 分别记录为版本化预警；在役与候选对同一炉的欠烧判定不一致计入分歧，分歧数超过 `max_underburn_disagreements` 时试跑废弃。
- 每次影子评估报告 `budget_elapsed_ms` 与 `budget_peak_kb`，任一超出 `max_shadow_elapsed_ms` / `max_shadow_peak_kb` 记一次预算违约；违约数超过 `max_budget_breaches` 即废弃试跑。
- 去重以 `batch_digest` 为准：运行期重复摘要返回 `IGNORED_LATE_OR_REPLAY` 且不产生新评估；试跑进入 `PROMOTED` / `ROLLED_BACK` / `ABANDONED` 终态后，任何迟到或重放结果都不得再次触发切换。
- 当且仅当评估的不同 `furnace_run_id` 数达到 `min_evaluated_furnaces` 且全部历史结果通过一致性、分歧与预算门限时，系统自动发布候选策略（`PROMOTED`）；随后进入 `guard_observation_batches` 个生产炉次的观察窗。
- 观察窗内生产门控出现欠烧即自动回滚至在役旧版本（`ROLLED_BACK`），并通过 WAL 审计事件 `SHADOW_PROMOTED` / `SHADOW_AUTO_ROLLBACK` 留痕；观察窗内全部炉次合格则保持 `PROMOTED`，候选确认为正式策略。
- `GET /api/v1/hip/shadow/trials/current` 返回试跑生命周期、保留结果（受 `max_retained_results` 环形上限约束）与版本化欠烧预警；`POST /api/v1/hip/shadow/abort` 仅终止试跑，不改变正式策略。
