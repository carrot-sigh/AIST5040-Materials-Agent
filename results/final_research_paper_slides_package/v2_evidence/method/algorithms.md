# Pseudocode and verified algorithm choices

## Live discovery and scientific verification

    configure allowed chemistry and backend-specific frozen references
    create per-trajectory buffer and logical ledger
    while controller has a legal action and has not sealed:
        choose generator request, SPE screen, exact-CIF evaluation, or seal
        debit attempts and check eligibility, input identity and limits
        expose buffer and CHGNet receipts to the controller
    seal ordered purchased input hashes and ledger
    for each entry in the seal, in order:
        validate the original input independently with MatterSim
        compute operational and conservative endpoints
        grant first qualifying cluster credits
    aggregate the completed terminal sequence over the allocated slots

Logical generation, screening, full evaluation and terminal slots are accounted independently of cache hits, CPU orchestration, physical dispatch and wall time. Replaying a fixed random-selector generator archive consumes its matched logical generation slots and has zero new generation dispatch in the extension receipt. Individual physical dispatch entries are not GPU-kernel timing measurements.

## Replay and verification

The archived scientific verifier checks input and receipt hashes, method/seed/limit identity, ledger, seal, backend model and allowed chemical scope, and exact same-CIF alignment. Analysis calls only the frozen aggregation and endpoint functions and reads archived files. For workflow evaluation, collapse recorded grade booleans at the original task level and retain the check-level failure. For controlled feedback, compare the same case across conditions and preserve the extra inference contrast and shared initial plan. For cross-MLIP data, collect an actual paired property measurement when both are available. Deduplicate by original CIF and common protocol plus both model/reference identities, taking the first observed compatible pair in fixed method/seed/candidate order.

Source locations are pinned in ../audit/evidence_index.csv. See ../data/random_pool_audit.csv for actual matched-input and selected-set checks and ../data/cost_and_budget.csv for execution accounting.
