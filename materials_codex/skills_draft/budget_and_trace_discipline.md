---
name: budget-and-trace-discipline
description: Advance Materials MCP discovery from current receipts, avoid redundant buffer queries, and seal once when the search stops.
---

适用于单个可追踪的 Materials MCP 会话。历史绑定为归因报告 **T1、T2**，对应空库存查询、封存前拒绝、封存后重复全表和可由已有回执替代的库存重读。用当前工具返回的账本和回执在会话内维护摘要。

- IF 刚进入会话 THEN 调用一次 `capabilities`，记录支持的模式、目标/配比边界、总限额和已用量。IF 是已知新会话且生成已用为零 THEN 直接规划下一步；只有恢复会话、回执缺失或状态歧义时才读一次 `buffer(backend="chgnet")` 来对齐。
- IF `generate`、`screen` 或 `evaluate` 成功返回 THEN 按 candidate ID 合并增量。只保留决策所需字段，即原始哈希、生成器/配比/资格、SPE h/Fmax/分数、已购全评的 h/K/可用性/资格和回执引用。用返回账本计算剩余槽位。已有这些字段时继续行动；需要的信息确实缺失时才刷新一次库存。
- IF 候选不合格、操作已购买、对应预算用完或工具声明模式不可用 THEN 跳过该动作。IF 调用超时或收费状态不明 THEN 根据一次合法状态读取核对台账；状态仍不明时保留失败，避免再次花费相同槽位。
- IF 搜索仍开放 THEN 只消费合法的 CHGNet 与库存回执；独立后端查询在封存前不进入动作列表。IF 全评槽用尽、没有后续合法候选或任务要求结束 THEN 封存一次，以 `seal` 回执结束。只有用户需要的终态字段缺失且工具支持时，做一次补查。
- IF 要记过程 THEN 每个影响选择的关键动作最多留一条短记录，写 ID、触发字段、剩余槽位和动作。终稿从已持有的回执整理，避免反复转写全库、完整哈希列表或同一结果。任务明确要求逐项审计时保留所需证据引用。

本模块不合并工具未支持的批量操作，也不以省查询为由跳过能区分候选的必要 SPE/全评、用户要求的核对或首次合法封存。继续使用服务器实际的生成、SPE 与全评限额。
