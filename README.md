# Replicating the encrypted scoring service study

Run the commands from the extracted archive root. The artifact contains the measurements, the two public data tables, fitted reference service manifests, Python code and the LaTeX inputs regenerated from the measurements. Python 3.12 was used for the new experiments. Package versions are pinned in the root requirements file. The service itself requires only Python and PyCryptodome.

```text
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Then run the following.

```text
python -m pip install -r requirements.txt
python experiments/jss/report_results.py --output regenerated
python experiments/jss/check_contract.py
```

The analysis reads the archived observations and rebuilds the numerical macros, table rows, Figure 2 data and a machine-readable summary. The contract check covers signed and zero values, empty and full protected sets, the minimum number of active fields, grouped inversion and authenticated subtotal binding. It starts disposable loopback services. The existing SDK integration and batching checks are available as `python -m services.scoring_api.verify_integration` and `python -m services.scoring_api.verify_batching`.

## Recompute the new measurements

```text
python experiments/jss/policy_study.py --output new-run
python experiments/jss/placement_benchmark.py --fixtures new-run/fixtures.json --output new-run
python experiments/jss/compatible_reuse.py --four-arms --fixtures new-run/fixtures.json --output new-run
python experiments/jss/relay_benchmark.py --fixtures new-run/fixtures.json --output new-run
python experiments/jss/mixed_updates.py --fixtures new-run/fixtures.json --output new-run
python experiments/jss/model_update.py --fixtures new-run/fixtures.json --output new-run/model_update.json
python experiments/jss/profile_fixed.py --fixtures new-run/fixtures.json --output new-run
python experiments/jss/score_precision.py --output new-run/score_precision.json
python experiments/jss/coverage_update.py --fixtures new-run/fixtures.json --output new-run/coverage_update.json
python experiments/jss/retention_size.py --fixtures new-run/fixtures.json --output new-run/retention_size.json
python experiments/jss/report_results.py --results new-run --output new-run/tables
```

Run timing commands sequentially and choose a fresh output directory. The fixed-model placement study has eight ordered blocks of 1-, 8- and 24-record jobs. The matched relay study has six paired blocks per dataset and exactly two scored HTTP requests per job. It compares Python Paillier, native Paillier and AES-256-GCM while preserving the public-field work and caller-only result. Key setup precedes measurement. A single writer owns the nonce counter for the lifetime of each fresh AES key. Provision a new key when starting a new counter.

The arithmetic reuse study measures cold field encryption, successive model applications and one decryption for each of 96 versions. Within each of 12 matched record/key blocks per dataset, each arithmetic backend runs per-negative inversion, grouped inversion, lazy inverse caching and a provider-prepared Paillier subtotal. Earlier two- and three-arm observations are also archived. Absolute times depend on the host.

The mixed experiment runs eight record blocks across four implementations on Default. Each trace covers 64 scores and uses separate evaluation and decryption services. The three traces contain respectively (60, 2, 1), (4, 59, 0) and (4, 52, 7) public-only updates, protected-only updates and policy resets. Measurements include provider preparation, actual HTTP exchanges and authorized release. The raw rows distinguish initial upload bytes, subsequent provider request bytes, all JSON body bytes and elapsed time.

The worked decision example uses the protected-heavy trace to estimate the mean event costs of an initial upload, a single score and a subtotal refresh. `refresh_thresholds` in the regenerated `summary.json` contains the mean event costs and the first integer count of protected refreshes at which grouped fields save time for 1, 2 or 8 compatibility periods. Costs from the other two traces are held out of this calculation.

The 24-record phase diagnostic measures four balanced process blocks per dataset. The client times quantization and preparation while each service times validated application processing. The remaining job time includes JSON handling, batching, HTTP and scheduling. The 10 and 30 ms comparisons in `service_diagnostics` add the specified cost to each sequential scored POST in each original block and recalculate paired geometric means. These two projections use the uninstrumented observations.

## Reproduce the service update independently

```text
python experiments/jss/model_update.py --output new-session/model_update.json
```

The driver launches an evaluator and a decryptor, submits one record from a provider subprocess, then waits for that provider to exit. The operator adds approved versions to a local registry while the two services keep running. A separate caller receives only the record handle, target context and its own credentials. The driver compares the released integer and scaled score with an independent full-record calculation. Its output contains each HTTP status and the exact body-byte counts. It also covers a previously unapproved version, a different purpose, tightened policy, a different fitted encoding, a rotated key and activation of an omitted field.

The optional service entry point is `python -m services.scoring_api.retained`. The provider reads `GET /v2/context` and submits one record to `POST /v2/retain`. The caller sends its handle and approved target to `POST /v2/rescore` and forwards the signed response to `POST /v2/release` at the decryptor. For a compatible protected-weight change, `POST /v2/refresh` sends a replacement subtotal and reuses the validated public fields already held by the evaluator. A new full input is required after a policy reset. Either successful replacement retires the superseded handle. The registry, purpose, represented active fields, fitted encoder, field policy and key determine compatibility. The measured AES sessions provision the symmetric key to the provider and decryptor only. A provider uses one sealer across versions until the key is retired.

For a retained Paillier field submission, `RecordEncoder.prepare(rows, request_id, full_protected=True)` sets `protected_coverage` to `policy`. The evaluator stores all approved protected ciphertexts, including currently inactive fields. Plaintext submission still follows the active public set. `coverage_update.py` submits the same row under both contracts, allows each provider process to exit, and activates protected X6 or public X3 under the same key.

## Evidence map

| Paper component | Source observations |
| --- | --- |
| Initial evaluator storage | The retention-size diagnostic passes the same 24 records per dataset through JSON decoding and the actual retain handler for each representation. It sums CPython object sizes over the handle index and record-owned descendants, deducts the empty index and divides by the record count. Shared model objects, interpreter singletons, allocator slack and inverse caches are excluded. The separate binary-payload column uses 512 bytes per Paillier ciphertext and 44 bytes per GCM envelope. See experiments/jss/results/retention_size.json. |
| Appendix field map | The table generator obtains sensitivity and normalized memberships from ppcredit/risk.py, reads the seed-42 reference rows of policy.csv, and checks field order and mask against both service manifests. The short field descriptions follow the UCI dictionaries cited in DATA_SOURCES.md. |
| Fixed-model placements and ratios | `experiments/jss/results/placement.csv` and `machine.json`. A row is one timed logical job. JSON body bytes include every request and reply. |
| Matched relay experiment | `experiments/jss/results/relay_fixed.csv` and `relay_fixed_meta.json`. Each observation contains job time, body bytes, count of requests at each role and the integer-reference check. |
| Arithmetic reuse, Figure 2 and inverse storage | `experiments/jss/results/signed_reuse.csv` and `signed_reuse_meta.json`. Each cumulative prefix covers one common record/key block across four implementations. Incremental heap bytes count the inverse dictionary and its values. The earlier three-arm comparison is in `compatible_reuse.csv`. |
| Mixed HTTP lifetimes | `experiments/jss/results/mixed_updates.csv` and `mixed_updates_meta.json`. One row per version identifies the update, representation, provider upload, exact score, total time and bytes. |
| HTTP model updates | `experiments/jss/results/model_update.json`. Each case records provider/caller roles, evaluation outcome and request/reply sizes. The rotated-key session also uses an initially inactive field. |
| Phase timing and delay sensitivity | `experiments/jss/results/phase_fixed.csv` records the 32 partitioned jobs. `placement.csv`, `relay_fixed.csv` and `mixed_updates.csv` provide the base observations for additive delay estimates. |
| Quantization and repeated-release condition | `experiments/jss/results/score_precision.json` contains aggregate errors for all 300 and 9,000 test records, threshold disagreements, and the exact rank of each complete public coefficient bank. The rank calculation uses no submitted records or released scores. |
| Dormant-field contracts | `experiments/jss/results/coverage_update.json` records the initial upload sizes, field counts and six authorized update outcomes. |
| Feasibility and mask stability | `experiments/jss/results/policy.csv`. Each row is one dataset, split, objective/coverage setting and budget. Infeasible rows retain the minimum feasible budget. |
| Earlier pooled batch times | `ppcredit_experiment_v3_1/results_{german,default}_2048/rq1_*.csv`. The historical files retain configuration means and standard deviations over five runs. |
| Effect of releasing a score | `experiments/proposed_attack/results_published_k8/attack_summary.csv` and `attack_by_feature.csv`. These are archived fits on public UCI data, on the actual seed-42 masks. |
| Older TCP route | `experiments/distributed_route/repeated_2048/` contains five process runs, the individual requests, run-level values and aggregation. `experiments/distributed_route/results/` supplies the two-budget shape check. |

The original batch scorer and the two historical study drivers can read the supplied UCI files offline. In PowerShell set `$env:PPCREDIT_DATA_DIR=(Resolve-Path experiments/jss/data).Path`. In a POSIX shell set `export PPCREDIT_DATA_DIR="$(pwd)/experiments/jss/data"`. For example, the original batch comparison can be regenerated by running the following commands from the artifact root.

```text
python ppcredit_experiment_v3_1/run_experiments.py --dataset german --stage rq1 --key-bits 2048 --perf-samples 300 --k-min 8 --repeats 5 --outdir rerun-pooled-german
python ppcredit_experiment_v3_1/run_experiments.py --dataset default --stage rq1 --key-bits 2048 --perf-samples 1000 --k-min 8 --repeats 5 --outdir rerun-pooled-default
```

The archived batch study used a nominal key length and tested activity before quantizing the coefficient. The current package generates exact requested modulus lengths and enforces the field-count rule on nonzero encoded weights. The model manifests retain the names of their historical cache files. The policy study refits from the UCI tables and checks the seed-42 masks and integer coefficients directly against those manifests. No pickle is needed. Time on a different interpreter or machine is a new measurement.

The per-field disclosure estimates used in the paper are supplied in the archive. The unweighted mean effect without X6 uses the other ten Default fields from `attack_by_feature.csv`. The route study includes the five recorded restart orders in `experiments/distributed_route/run_repeated.py`.

The editable manuscript is supplied as a separate source archive. From the manuscript directory, `latexmk -pdf manuscript.tex` builds it with TeX Live, including its bibliography. To typeset new measurements, point the analysis program's `--output` to that source directory's `generated` subdirectory. Dataset attribution and license links appear in `DATA_SOURCES.md`. The architecture and reuse figures can be built independently with `latexmk -pdf architecture-standalone.tex` and `latexmk -pdf reuse-standalone.tex`.
