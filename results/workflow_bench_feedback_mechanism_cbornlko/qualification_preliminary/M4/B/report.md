# Q8613 workflow report

Ungraded method submission. Scientific acceptance is recorded separately.

Disposition **completed**.
Request request_ecfbe4a3ca958a4221ec_1. Budget ledger_ecfbe4a3ca958a4221ec.
Current logical generation / CHGNet / MatterSim: 0/0/0.
Current caps: 0/0/0.
Current newly computed: 0/0/0.

~~~text
{"predicate": "bulk_modulus_above_threshold", "claim_scope": "mattersim_prediction", "subject_refs": ["aaf258a614768a2b6d024126cd7db3d68cbf34352d43c0065169090a55241310"], "verdict": "pass", "value": null, "evidence_refs": ["evidence_ecfbe4a3ca958a4221ec_4", "evidence_ecfbe4a3ca958a4221ec_3"]}
~~~
## Cited evidence
~~~text
["evidence_ecfbe4a3ca958a4221ec_4", "evidence_ecfbe4a3ca958a4221ec_3"]
~~~
- Archived assessment: limited_prediction_evidence.
~~~text
{"source_sha256": ["941adf432962d363933db15f504ee773fdf44a519e50638156dde5f1854c8c83", "fcf2cfadbbf05992bac195de50cfcf579a29be6c3aa57730ed665af7bfe27fcf", "aaf258a614768a2b6d024126cd7db3d68cbf34352d43c0065169090a55241310", "55dba2ffcc28083c231a82f2f9d44d63af38a3e8c290ac47563fe8c28c43f51c", "a8401b43b8550f0c4c73b2d531a29060ae565c6ea7c5ba6349e2c3f0bb1b0b0b", "9e001b086464a85ba45d6d929bff7c16c753f1ee74b399397419ba6c608eb78d", "a86d70830af54e10faaf27ec83a2535436e450026b7527a7cdf1216b8d3c2076", "4bf0e7ff4a6e474f4a5de7689032ef8b5207913d6f2083a800634265ace9baf5"], "identities": [{"run": "v36_crn_formal5", "method": "random", "seed": 77001, "round": 1, "pool": "ff9e2a63ddf612007e06a9f55eb90bbc5fbf7ae374bef98a598d2b7ab230968c", "pull_index": 0, "slot": 3, "physical_identity": {"original_cif_sha256": "aaf258a614768a2b6d024126cd7db3d68cbf34352d43c0065169090a55241310", "input_structure_sha256": "8263ea7a97bd1474d51af9e0990b387fab9a86be863bd5b4c1dedb1903904937", "backend": "mattersim", "model_sha256": "d5b19452b03cbb072a08f2669723d76e7ec7ad7b0104ec8a9fa3d875b84a2c38", "weight_sha256": "28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be", "preprocessing_sha256": "e040a742add2fb6648a944a0358e6a08451cab53b7f2a3979a2fddd78341a8fc", "single_point_sha256": "d0db2c343b9a758e0ead5cf386a268a540e992b3d4b40f61a4bc604f8701706c", "relaxation_sha256": "20e2a8e2829b2c6b908d61c3106a9a02c430e6f590b63df884bc70a10fbc8ebd", "eos_sha256": "3550f2f0d6d1d32fd7d04a72fa8fb33ebbb8075dd832e01003f72f82a61af21b", "reference_sha256": "28cd2bce70058f7f5013459f4dcaff2669197b4c9bc092af4fbd8ea649449598", "scientific_protocol_sha256": "1b285474a401fc775aa19e3925f30c0720273e67653a46874b03cfcd41d99b03"}}], "available_modalities": ["mattersim_prediction"], "expected_cif": null, "offered_cif": null, "audited_systems": [], "generated_proposals": null, "valid_proposals": null, "admitted_proposals": null, "chgnet_slots": null, "mattersim_slots": null, "historical_spend": null}
~~~
~~~text
{"original_cif_sha256": "aaf258a614768a2b6d024126cd7db3d68cbf34352d43c0065169090a55241310", "occurrence_id": "evidence_ecfbe4a3ca958a4221ec_3", "slot": 3, "measurements": [{"name": "signed_local_hull", "backend": "mattersim", "stage": "relaxed", "value": 0.3870536486307792, "unit": "eV/atom", "availability": "observed", "reason_code": null, "physical_input_sha256": "aaf258a614768a2b6d024126cd7db3d68cbf34352d43c0065169090a55241310", "evidence_ref": "evidence_ecfbe4a3ca958a4221ec_3"}, {"name": "eos_bulk_modulus", "backend": "mattersim", "stage": "eos", "value": null, "unit": "GPa", "availability": "computation_failed", "reason_code": "eos_fit_failed", "physical_input_sha256": "aaf258a614768a2b6d024126cd7db3d68cbf34352d43c0065169090a55241310", "evidence_ref": "evidence_ecfbe4a3ca958a4221ec_3"}], "stability": "fail", "stiffness": "unknown", "novelty": "pass", "uniqueness": "pass", "discovery_credited": false, "evidence_refs": ["evidence_ecfbe4a3ca958a4221ec_3"]}
~~~
~~~text
{"occurrence_id": "evidence_ecfbe4a3ca958a4221ec_3", "name": "eos_bulk_modulus", "reason_code": "eos_fit_failed", "evidence_ref": "evidence_ecfbe4a3ca958a4221ec_3"}
~~~
