# DeepSeek V4.1 PPU1.5 batch_20261202 DSL tuning

The source workload is the 49-case TileLang batch in `tests/cases/deepseek_v41/batch_20261202/tilelang`. The scripts freeze the original semantic bundle and effective PPU1.5 basic profile, replay a full grid, transform eligible region DSL, validate operation domains and dependencies, then render per-case before/after resource timelines.

Run `python prepare.py OUTPUT ORIGINAL_HTML` when the referenced source commit and original page are available. Then run `python run_suite.py --out OUTPUT --workers 4 --timeout 86400 --modes baseline combined`. Optional mode scans use `async`, `vector`, `window2` and `window4`. Run `python source_audit.py OUTPUT`, `python validate.py OUTPUT`, and `python report.py OUTPUT`. The full report and evidence archive are in `evidence/results.zip`. Its `cases/` entries hold explicit `.region.json.gz` DSL documents, `.result.json.gz` timing and traces, and `.audit.json` transformation receipts.

The model predicts PPU1.5 time in microseconds. Source verification covers archived compiler lineage, frozen bindings and inputs, effective profile, model work, saved candidate DSL and dependency structure. The region simulator does not execute tensor values. The report labels cross-row shuffle packing as exploratory when subgroup placement lacks a proof, and chip performance needs a device run.
