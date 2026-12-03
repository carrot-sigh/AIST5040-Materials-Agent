# Implemented architecture

The natural-language objective enters one native Codex turn for M4, M5 or M8. The harness exposes a scoped MCP interface over the scientific study. M7 reaches the same study through its local DSPy ReAct adapter, with repeated model requests and a metered tool gateway. Fixed policies call the scientific layer without these model controllers. Figure A shows the fully exercised native path.

| Component | What is controlled | Evidence in the repository |
|---|---|---|
| Controller | Inspect capabilities or inventory, spend at a particular generator and chemistry, choose specific eligible CIF IDs for CHGNet full evaluation, and request seal. | materials_codex/made_plus_v2/service.py; materials_codex/experiment_scheduler_v2_2_terminal/native.py; the actual MCP event locators in ../data/agent_tool_evidence.csv |
| Generator tools | MatterGen uses the fixed chemical-system / energy-above-hull checkpoint. Chemeleon uses the composition checkpoint with exact formula/size settings; output composition is checked. | materials_codex/multigenerator/backend.py and contracts.py; checkpoints and observed requests in ../data/candidate_evidence_summary.csv and ../data/agent_tool_evidence.csv |
| Shared buffer | Origin generator, conditions, dispatch seed, batch, parsed formula, CIF SHA-256, duplicate relation, SPE evidence and paid full receipts persist within one trajectory. Earlier-batch candidates remain addressable by ID. | materials_codex/multigenerator/buffer.py; state_source in ../data/results_normalized.csv |
| Scientific environment | Validates parameters, checks allowed chemistry and reference support, meters logical attempts, suppresses duplicate inputs, gates physical evidence, enforces post-seal evaluation and scores terminal credits. | materials_codex/made_plus_v2/session.py; materials_codex/experiment_scheduler_v2_2_terminal/science.py |
| Search observations | CHGNet single-point signed distance and force signal, then selected relaxed local-hull and EOS measurements. A generator conditioning target is a proposal parameter. | materials_codex/made_plus_v2/acquisition.py; candidate receipts in ../data/candidate_evidence_summary.csv |
| Seal and independent endpoint | Seal records purchased IDs, original CIF hashes, order, pre-terminal ledger and backend protocol. MatterSim starts from original CIFs in precisely that order. | Reverified seal and receipt-chain locators in ../data/results_normalized.csv |

The workflow benchmark is a separate typed Plan execution task. It makes branching and report evidence binding auditable and uses a deterministic grader. Its SAR table measures scientific acceptance of recorded executions. It supplies no material-discovery score for the V2 policies.

The studied setting exposes exact-composition Chemeleon calls and system-conditioned MatterGen calls. The more general generator capabilities in source and upstream papers have their own scope. Treat symmetry/text-conditioned and simultaneous multi-property generation as outside the evaluated setting.
