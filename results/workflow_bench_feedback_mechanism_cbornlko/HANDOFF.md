# feedback_supplement_v1 · 人工核验交接

阶段 A 已完成。2026-12-02 14:34 HKT 的候选身份为 `d92dd7c3cca705221642e818d6b47ad9c886e30effdcf1f5fdc4886a5ca77d6e`。 [六例审核卡](review_cards.md)、[协议](protocol.md)、[公共关系表](public_contract.json) 和 [204 项身份清单](candidate.json) 共同界定本次人工核验。原 Step 2 主表仍为 12/12、6/12、6/12。

六例均通过身份匹配的档案回放。工程记录包含 [226 项逐例夹具断言](qualification/verification.json)、[原生无模型隔离及宿主检查](engineering_final/checks.json)、[调度器复核](dispatcher_final/checks.json) 和 [9 项冻结 CPU 测试](frozen_tests.log)。226 包含不同分支上的重复检查。各例目录保存经过 gzip 压缩的实际夹具 stdin 字节、T0/B/R 哈希、原始记录哈希、真实 trace 与科学／契约反例。被测模型和审查模型调用分别为 0，新增物理计算、GPU、MixRoute 均为 0。281,326 项受保护输入的阶段前后摘要相同。当前正式实验执行 0，有效配对 0，各项实验成绩未产生。

准备时保留了早期夹具和测试启动错误。最初的信息边界断言把 T0 已公开的目标 CIF 哈希也当成隐藏字段；核对范围改为新出现的来源和数值。首版续接夹具缺少预算 caps，随后使用回执中的真实预算。历史测试的首次启动缺少 WB_V2_VALIDATED，第二次从项目根载入了旧包。最终入口固定 V10 模块文件和冻结数据根，原断言全部通过。上述调整仅涉及新目录中的准备和校验代码。

**恢复入口。** 在项目根执行 `sh results/workflow_bench_feedback_mechanism_cbornlko/supplement.sh run --check-ready` 可重查候选哈希和确认状态。宿主取得项目负责人对这六例和该 SHA-256 的明确批准后，按 run.py 的 authorization() 保存真实逐字确认记录，使用同一入口的 `--execute` 单次运行。该入口校验全部身份并拒绝复用 experiment 目录。若项目负责人要求改动，需重新形成待审版本。截止为 **2026-12-03 12:00 HKT**。截至本次交接，人工核验、实验冻结和模型采样均待执行。[准备状态](preparation_status.json)
