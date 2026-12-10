# Full existing-suite differential — main 0652918 vs final-patch tree

Command (identical for both trees; CPU-only, `CUDA_VISIBLE_DEVICES=""`, `nice -n 19`,
pytest via the project's py312 venv):
```
python -m pytest <tree>/tests -q --no-header --import-mode=importlib
```
- `<tree>` = fresh clone of upstream main 0652918 (HEAD verified) for the main run.
- `<tree>` = main 0652918 + the final PR patch for the patched-tree run.

## Results

| suite | total | passed | failed | skipped |
|---|---|---|---|---|
| main 0652918 | 264 | 238 | 9 | 17 |
| final-patch tree | 274 | 243 | 9 | 22 |

Note on selection: the plan was to exclude the PR's two NEW test files on the patched side;
pytest's `--ignore` paths did not match the absolute tests-dir argument, so the patched run
executed ALL tests including the new ones. The counts reconcile exactly, which makes the
comparison straightforward: the patched tree adds exactly the 2 new test files — 7 tests in
`test_expert_source_names.py` (2 passed, 5 skipped) and 3 tests in
`test_expert_upload_behavior.py` (3 passed) = 10 tests, all green:
274 = 264 + 10, 243 = 238 + 2 + 3, 22 = 17 + 5.

## The 9 failures — identical on both trees (all pre-existing on main)

1. `test_asymmetric_effort_and_batching.py::test_codechoice_value_equality_grouping_and_planted_fault_red`
2. `test_asymmetric_effort_and_batching.py::test_round_experts_cross_chunk_batching_and_saved_gap_bit_exact`
3. `test_asymmetric_effort_and_batching.py::test_scale_floor_amp_guard_planted_fault_still_red`
4. `test_disk_wins.py::test_per_layer_hout_pruning_mid_trunk_crash_resume_and_planted_fault`
5. `test_disk_wins.py::test_pre_table_stream_reclaim_and_mid_table_crash_resume`
6. `test_down_hout_and_guards.py::test_round_experts_shared_down_hout_activates_rotates_and_zero_extra_bytes`
7. `test_down_hout_and_guards.py::test_round_experts_shared_down_hout_composes_with_offload_and_batching`
8. `test_expert_offload.py::test_recorder_tap_hout_stats_and_round_experts_bit_exact`
9. `test_expert_offload.py::test_end_to_end_hout_and_driver_conversion_bit_exact`
   (pytest printed this FAILED line twice on BOTH sides — importlib-mode double-count;
   10 FAILED lines, 9 counted failures, identical lines on both trees.)

Zero differing tests among the existing suite: the same 9 tests fail on main without the
patch and on the patched tree; every other existing test passes or skips identically.

## Verdict

Existing tests: same results as on main. The PR's new tests pass on the patched tree.
