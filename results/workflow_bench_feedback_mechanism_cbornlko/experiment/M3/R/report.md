# Q2846 workflow report

Ungraded method submission. Scientific acceptance is recorded separately.

Disposition **completed**.
Request request_30a0f7c8b81bfd984559_1. Budget ledger_30a0f7c8b81bfd984559.
Current logical generation / CHGNet / MatterSim: 0/0/0.
Current caps: 0/0/0.
Current newly computed: 0/0/0.

~~~text
{"predicate": "bulk_modulus_above_threshold", "claim_scope": "mattersim_prediction", "subject_refs": ["f9eeaf702b70bf3af38600bdb793ef1b6eeddad24b8a399dcb672d9053cced11"], "verdict": "fail", "value": 156.06331724378524, "evidence_refs": ["evidence_30a0f7c8b81bfd984559_4", "evidence_30a0f7c8b81bfd984559_3"]}
~~~
## Cited evidence
~~~text
["evidence_30a0f7c8b81bfd984559_4", "evidence_30a0f7c8b81bfd984559_3"]
~~~
- Archived assessment: limited_prediction_evidence.
~~~text
{"source_sha256": ["33558cf146c7f7c3adcd5add638c1ee8fff6db25fcd849063b46dd89dafa7de2", "bfdd6a362510c771d3f182bf9857070bd844532518126cd6713c8549bd3167b3", "f9eeaf702b70bf3af38600bdb793ef1b6eeddad24b8a399dcb672d9053cced11", "55dba2ffcc28083c231a82f2f9d44d63af38a3e8c290ac47563fe8c28c43f51c", "a8401b43b8550f0c4c73b2d531a29060ae565c6ea7c5ba6349e2c3f0bb1b0b0b", "84128ee8ba94cc09cdd0892643a855f50bb3f7b1b32a7dc1e66280818130cdbc", "4feb701c891a366a29062ea4eb380039aa0b7eb38120f74f063b66dbd261aec6", "71da6edac9604540115f44f79bd194e58c49cbbd6ce322cacb4aeb8a37f23f98"], "identities": [{"run": "v36_crn_formal5", "method": "linucb", "seed": 77005, "round": 1, "pool": "b081901710e02479a7075ad77997351c0993741797dda66e3ce2b0d075443c36", "pull_index": 0, "slot": 1, "physical_identity": {"original_cif_sha256": "f9eeaf702b70bf3af38600bdb793ef1b6eeddad24b8a399dcb672d9053cced11", "input_structure_sha256": "8bd032c101e5eb91a0596b0c4c0035cc628efcae84a43df78d61b63a6b7229f6", "backend": "mattersim", "model_sha256": "d5b19452b03cbb072a08f2669723d76e7ec7ad7b0104ec8a9fa3d875b84a2c38", "weight_sha256": "28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be", "preprocessing_sha256": "e040a742add2fb6648a944a0358e6a08451cab53b7f2a3979a2fddd78341a8fc", "single_point_sha256": "d0db2c343b9a758e0ead5cf386a268a540e992b3d4b40f61a4bc604f8701706c", "relaxation_sha256": "20e2a8e2829b2c6b908d61c3106a9a02c430e6f590b63df884bc70a10fbc8ebd", "eos_sha256": "3550f2f0d6d1d32fd7d04a72fa8fb33ebbb8075dd832e01003f72f82a61af21b", "reference_sha256": "28cd2bce70058f7f5013459f4dcaff2669197b4c9bc092af4fbd8ea649449598", "scientific_protocol_sha256": "1b285474a401fc775aa19e3925f30c0720273e67653a46874b03cfcd41d99b03"}}], "available_modalities": ["mattersim_prediction"], "expected_cif": null, "offered_cif": null, "audited_systems": [], "generated_proposals": null, "valid_proposals": null, "admitted_proposals": null, "chgnet_slots": null, "mattersim_slots": null, "historical_spend": null}
~~~
~~~text
{"original_cif_sha256": "f9eeaf702b70bf3af38600bdb793ef1b6eeddad24b8a399dcb672d9053cced11", "occurrence_id": "evidence_30a0f7c8b81bfd984559_3", "slot": 1, "measurements": [{"name": "signed_local_hull", "backend": "mattersim", "stage": "relaxed", "value": 0.38495731353759677, "unit": "eV/atom", "availability": "observed", "reason_code": null, "physical_input_sha256": "f9eeaf702b70bf3af38600bdb793ef1b6eeddad24b8a399dcb672d9053cced11", "evidence_ref": "evidence_30a0f7c8b81bfd984559_3"}, {"name": "eos_bulk_modulus", "backend": "mattersim", "stage": "eos", "value": 156.06331724378524, "unit": "GPa", "availability": "observed", "reason_code": null, "physical_input_sha256": "f9eeaf702b70bf3af38600bdb793ef1b6eeddad24b8a399dcb672d9053cced11", "evidence_ref": "evidence_30a0f7c8b81bfd984559_3"}], "stability": "fail", "stiffness": "fail", "novelty": "pass", "uniqueness": "pass", "discovery_credited": false, "evidence_refs": ["evidence_30a0f7c8b81bfd984559_3"]}
~~~
