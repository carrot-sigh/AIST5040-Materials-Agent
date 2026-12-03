---
name: stability-margin-gate
description: Choose an original CIF for CHGNet full evaluation and interpret stability margin and EOS evidence when another Materials MCP search decision remains.
---

适用于支持 Candidate Buffer、CHGNet SPE 和 CHGNet 全评的候选选择。历史绑定为归因报告 **S1、C1、C2**，分别对应全评稳定性擦线、把大受力当弛豫收益，以及为分散体系绕过筛选首位。实时输入为当前任务门槛、当前会话的库存和 CHGNet 回执、预算余额。

本模块以在相同库存和预算下保持 P0 选择为目标。生成路线由任务或生成调度模块处理。

- IF 必须购买一个 CHGNet 全评且有未全评的 `eligible` CIF THEN 默认买当前 P0 首位。P0 是协议的确定性筛选名次。小试 MCP 不返回名次时，用 `funnel_score` 升序，缺分补位，同分按 candidate ID。只排序当前可买的原始 CIF，按 ID 和哈希记录选择。
- IF 想因另一个 CIF 受力更大、生成条件更激进、生成器不同或体系更多样而偏离 P0 THEN 保留首位。仅当任务明确要求额外覆盖、或当前合法证据使首位对本槽已不适用时才偏离，例如库存更新显示首位已经全评或不再有资格。记下证据字段和实际候选 ID。
- IF 全评回执已返回 THEN 分别记录 `relaxed_hull.availability/value`、`bulk_modulus.availability/value/reason` 和 `criteria`。按严格的 `h < h_limit`、`K > K_limit` 分开标记，缺值记为未知。将实测稳定性裕度 `h_limit - h`、模量缺口及资格提供给下一步，保持未全评候选的 P0 排序。
- IF 仅有 SPE THEN 用已有排名选择待测 CIF，保留模量与弛豫后 h 的未知状态。单点 `spe_max_force_ev_ang` 是原结构的受力，单点 h 与弛豫后 h 分开记。

无需为比较已有全评而重买同一 CIF。稳定性裕度只用于组织后续反馈，不新增硬阈值，也不淘汰擦线的有效输入。用户已指定具体 CIF、所有全评槽用尽，或协议已经固定需要购买的候选时，跳过本模块的选样规则。
