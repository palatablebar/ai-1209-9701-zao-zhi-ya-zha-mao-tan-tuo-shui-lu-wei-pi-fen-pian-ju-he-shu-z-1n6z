> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# felt_dewater_align

造纸压榨部多压区毛毯真空脱水传感微批分片聚合与数值对齐系统（纯 Python 3.11 标准库实现）。

## 核心能力

- **多压区传感接入与时间窗校验**（`nip_batch_loader`）：支持多压区吸真空压、车速、线压力、入压区水分与毛毯透气度遥测切分，强制执行时间窗边界校验并标记填充槽位。
- **跨批特征缩放与掩码隔离**（`vacuum_mask_norm`）：隔离缺失哨兵与非有限数值，保证填充槽位对均值、方差与权重更新零贡献，防止恒定特征除零异常。
- **规范键排序与补偿分片归约**（`felt_shard_sum`）：按规范样本键确定性排序并进行残差补偿累加，保障单条、微批、整批、乱序与跨分片归约结果一致。
- **微批岭回归梯度累积与裁剪调度**（`press_weight_accum`）：在统一规则版本快照下累积梯度，执行 L2 范数裁剪与步进学习率衰减。
- **跨批偏差仲裁与换毯预警**（`dewater_drift_arbiter`）：区分离群损坏分片与有效长尾高脱水样本，输出各压区毛毯健康评分与换毯分级告警。
- **压区共用范围裁定与预警抗跳变**（`press_scope_governance`）：按样本证据与统计相容性裁定多压区共用队列，超限/局部退化压区硬隔离或护栏移出；权重更新与预警严格基于同一裁定读数集，混合批微批权重与「只含正常压区的整批」逐位一致；EWMA + 连续确认 + 迟滞的在用预警在稀疏读数下不来回跳，并发冲突或全批失效时保持原预测与预警。
- **检查点版本账本与回滚隔离**（`press_ckpt_ledger`）：基于 SQLite WAL 维护生效规则版本、幂等批次提交、乐观锁校验及回滚后陈旧批次冻结。
- **五态等价验证与线性基准**（`nip_parity_bench`）：验证逐条、微批、整批、乱序与分片切分五态等价性，并基于 `tracemalloc` 统计吞吐、P95 时延与峰值内存。

## 快速运行

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m felt_dewater_align.cli demo
PYTHONPATH=src python3 -m felt_dewater_align.cli bench --items 1500 --batch-size 50
PYTHONPATH=src python3 -m felt_dewater_align.cli fault-replay
PYTHONPATH=src python3 -m felt_dewater_align.cli scope-replay
PYTHONPATH=src python3 -m felt_dewater_align.cli serve --host 0.0.0.0 --port 8000
```

## 容器部署

```bash
docker compose up --build
```

宿主机映射端口 `18390 -> 8000`，健康检查端点 `GET /healthz`。
