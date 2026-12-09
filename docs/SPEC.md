# 数据契约与接口规范 (SPEC)

## 1. 传感样本与特征契约

每条压榨毛毯真空脱水遥测记录包含以下核心字段：

| 字段 | 类型 | 说明 | 约束 |
| --- | --- | --- | --- |
| `sample_id` | `str` | 样本唯一标识 | 非空 |
| `batch_id` | `str` | 所属批次编号 | 非空 |
| `shard_id` | `str` | 分片编号 | 非空 |
| `nip_id` | `int` | 压区编号（1~4） | `>= 1` |
| `sensor_id` | `str` | 传感器工位编号 | 非空 |
| `timestamp_ms` | `int` | 采样毫秒时间戳 | 须落入声明时间窗内 |
| `sample_seq` | `int` | 窗内采样序号 | `>= 0` |
| `vacuum_kpa` | `float \| None` | 真空箱负压（kPa） | 缺失哨兵或非有限值将被隔离 |
| `machine_speed_mpm` | `float \| None` | 车速（m/min） | 缺失哨兵或非有限值将被隔离 |
| `nip_load_knm` | `float \| None` | 压区线压力（kN/m） | 缺失哨兵或非有限值将被隔离 |
| `moisture_in_pct` | `float \| None` | 入压区纸页水分（%） | 缺失哨兵或非有限值将被隔离 |
| `felt_perm_cfm` | `float \| None` | 毛毯透气度（CFM） | 缺失哨兵或非有限值将被隔离 |
| `dewater_rate_pct` | `float \| None` | 观测脱水率（%） | 训练标签 |
| `sample_weight` | `float` | 样本权重 | 填充槽位强制归零 |
| `is_padding` | `bool` | 是否为微批补齐填充槽位 | `true` 时零贡献 |

## 2. 规则版本快照契约 (`RuleVersionSnapshot`)

- `rule_version`: 规则版本标识（如 `v1.0.0`）
- `revision`: 单调递增修订号（用于乐观锁比较与交换）
- `feature_means` / `feature_scales`: 五维特征基准均值与尺度向量
- `min_scale_eps`: 零方差缩放安全下界
- `sentinel_floor`: 缺失哨兵阈值下限（小于等于该值或非有限值视为缺失）
- `ridge_alpha` / `l2_clip_norm` / `base_lr` / `decay_rate`: 岭回归权重更新参数
- `drift_z_limit` / `felt_replace_threshold` / `felt_watch_threshold`: 偏差与换毯预警阈值

## 3. HTTP API 契约

- `GET /healthz`: 返回服务健康状态、当前生效规则版本与修订号
- `GET /routes`: 返回已注册 HTTP 路由列表
- `GET /api/v1/press/state`: 返回最新模型权重、偏置、检查点摘要、修订号与**在用（稳定）换毯预警等级**、稳定器状态及最近一次共用范围裁定
- `GET /api/v1/press/scope`: 返回最近一批的压区共用范围裁定（队列、角色、生效/隔离压区）、逐压区证据与稳定预警状态
- `POST /api/v1/press/batches`: 提交微批压榨传感样本，执行校验、归一化、分片归约、**共用范围裁定与作用域过滤**、梯度更新、同批读数仲裁与账本提交
  - 请求体可选 `scope` / `alert` 配置块覆盖 `config/defaults.json` 中的裁定与稳定化阈值（如 `alert_confirm_batches`、`compat_mean_delta`）
  - 响应在既有字段外新增：`raw_felt_alert_level` / `raw_predicted_efficiency_pct`（本批作用域内原始裁决）、`felt_alert_level` / `predicted_efficiency_pct`（经迟滞与确认后的**在用**值，与 `/state` 一致）、`alert_stability`、`scope`（同义别名 `sharing_scope`）、`effective_nip_health_scores`
- `POST /api/v1/press/policies/rollback`: 基于乐观锁修订号将规则版本回滚至目标版本，并冻结陈旧版本待处理状态；回滚后稳定预警状态重新锚定到恢复检查点偏置
- `GET /api/v1/press/audit`: 查询最近批次账本状态、隔离记录与审计事件流

### 3.1 共用范围裁定契约 (`SharingScopePlan`)

每批在全量分片诊断与 `ShardVerdict` 之上，由 `NipScopeGovernor` 产出确定性裁定：

| 角色 | 含义 | 是否进入校准权重/同批预警 |
| --- | --- | --- |
| `INDEPENDENT` | 有效读数 ≥ `scope_min_independent_samples`（默认 8）的健康锚定压区 | 是 |
| `SHARED_COHORT` | 稀疏但与某密集锚定队列统计相容（均值差 ≤ `scope_compat_mean_delta`、残差 ≤ `scope_compat_residual_limit`、z 包络 ≤ `drift_z_limit`） | 是 |
| `PEER_COHORT` | 若干稀疏且彼此相容的压区组成的对等共用队列 | 是 |
| `STANDALONE_SPARSE` | 稀疏且无可共用锚/同伴，保留但预警走慢速 EWMA 与完整确认 | 是 |
| `LOCAL_DRIFT` | 中度长尾漂移（`DOWNWEIGHT`）：保留训练、独立队列并在预警加权中按 0.25 阻尼 | 是 |
| `LOCAL_GUARD` | 稀疏且出现残差/z 漂移或与所有可达队列显著背离（> `scope_guard_mean_delta` / `scope_local_residual_limit`） | 否（移出共用池，逐区健康分仍可见） |
| `ISOLATED_FAULT` | 超限/严重离群/哨兵洪泛/非有限（`QUARANTINE`） | 否 |
| `STALE` | 规则版本或修订号不一致 | 否，且整批冻结 |

关键等价不变量：**混合批中被裁定为 `ISOLATED_FAULT`/`LOCAL_GUARD` 的压区读数在进入归一化之后的归约与梯度前被剔除；因此同一初始检查点下，混合批（任意微批切分）的 `new_weights`/`new_bias`/`canonical_digest` 与只含生效正常压区的整批结果逐位（容差 1e-12）一致；本批原始预警与预测也只基于同一生效读数集。**

### 3.2 在用预警稳定化契约 (`AlertStabilizer`)

- 仅当批次通过仲裁并成功提交（`COMMITTED`）时才消费一次作用域一致的观测；`QUARANTINED`/全批失效/奇偶校验失败只调用 `hold()`，在用等级与预测保持不变。
- 乐观锁冲突（`VersionConflictError`，HTTP 409）在状态变更前抛出；即使账本提交阶段发生冲突，已暂存的稳定器状态也会回滚，`/state` 与响应中的在用预测/预警不变。
- 等级切换需连续 `alert_confirm_batches`（默认 2）个同档观测；降级恢复需 `alert_recover_confirm_batches`（默认 3）且平滑预测越过阈值加 `alert_hysteresis`（默认 0.6）的迟滞带。
- 预测值按证据密度做 EWMA：稀疏批（有效样本 < `alert_sparse_min_samples` 或生效压区数 < `alert_sparse_min_nips`）使用更小的 `alert_sparse_ewma_alpha`（默认 0.35），充分证据批使用 `alert_ewma_alpha`（默认 0.7）。
- 充分证据下的强严重越限（`REPLACE_FELT` 且预测 ≤ `felt_replace_threshold - alert_severe_pred_margin`）可立即生效；稀疏证据一律走完整确认。

## 4. CLI 子命令契约

- `demo`: 执行端到端微批训练、分片归约、仲裁与版本回滚演示，输出 JSON 报告
- `bench --items N --batch-size B`: 执行吞吐率、P95 时延与 `tracemalloc` 峰值内存压测
- `fault-replay`（别名 `fuzz`）: 执行五态等价、填充掩码零泄漏、大偏移抵消防护、未来时间窗拦截与回滚脏数据冻结校验
- `scope-replay`: 执行超限隔离-正常整批权重等价、稀疏预警抗跳变、冲突/全批失效状态保持与共用范围裁定的端到端校验，全部通过时退出码 0
- `serve --host H --port P`: 启动标准库多线程 HTTP 服务
