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
- `GET /api/v1/press/state`: 返回最新模型权重、偏置、检查点摘要、修订号与换毯预警等级
- `POST /api/v1/press/batches`: 提交微批压榨传感样本，执行校验、归一化、分片归约、梯度更新、仲裁与账本提交
- `POST /api/v1/press/policies/rollback`: 基于乐观锁修订号将规则版本回滚至目标版本，并冻结陈旧版本待处理状态
- `GET /api/v1/press/audit`: 查询最近批次账本状态、隔离记录与审计事件流

## 4. CLI 子命令契约

- `demo`: 执行端到端微批训练、分片归约、仲裁与版本回滚演示，输出 JSON 报告
- `bench --items N --batch-size B`: 执行吞吐率、P95 时延与 `tracemalloc` 峰值内存压测
- `fault-replay`（别名 `fuzz`）: 执行五态等价、填充掩码零泄漏、大偏移抵消防护、未来时间窗拦截与回滚脏数据冻结校验
- `serve --host H --port P`: 启动标准库多线程 HTTP 服务
