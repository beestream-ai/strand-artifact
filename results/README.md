# Raw measurements

One folder per experiment. `r1` to `r5` are the rounds; the first, on a freshly started DataNode, is left out of every
median. In the query files (`latency.csv`, `baselines.csv` and similar), a line is one run of a query: `name` is
`path:workload:points`, `rep` counts the runs (0 is not used), `seconds` is the time the client saw, and the last two
columns are the stages that Strand and AINode timed. `spec*.tsv` holds the SQL of every query. Host names and user
directories are replaced by placeholders such as `host-a100` and `$HOME`. All runs used Apache IoTDB 2.0.13-SNAPSHOT and
TornadoVM 8.2.0.

| Path name | What answers |
|---|---|
| `table`, `udtf`, `jitcast` | Strand: its table functions, its tree-model functions, its forecasts |
| `ainode` | AINode with TSB-AD's own PyTorch detectors |
| `ainode-tornado` | AINode with Strand's algorithms written in PyTorch |
| `ainode-scamp-double`, `ainode-stumpy` | AINode with SCAMP's CUDA kernels (`pyscamp`), with `stumpy.gpu_stump` |
| `ainode-builtin` | AINode's built-in Chronos-2 |
| `ainode-official`, `ainode-eager`, `ainode-compiled` | the model authors' engines on AINode, without and with `torch.compile` |

| Folder | Experiment |
|---|---|
| `rounds` | every single-host experiment, five rounds |
| `matrixprofile` | MatrixProfile on every path (`rounds`), with AINode across the network (`far`), with `stumpy` (`stumpy`), and the scores on TSB-AD-U (`tsbad_udf_validation.csv`). For 100,000 points and more, Strand 0.1.1 has a new kernel, and the paper takes both paths from here instead of from `rounds`, `far` and `pyscamp`. Shorter series use the same kernel as before, and the paper keeps the rows of those folders; here they are slower on both paths, because this DataNode had run fewer queries |
| `chronos2` | AINode's built-in Chronos-2 with its weights loaded correctly. These runs replace its rows in the other folders |
| `cores` | concurrent clients, on all cores (`call`) and on 8, 16 and 32 |
| `full_context` | forecasts from all 8,192 points |
| `pyscamp` | SCAMP's CUDA kernels on AINode |
| `far`, `far_a10` | AINode across the network, and on a second host with an A10 |
| `cluster`, `cluster_a10` | two DataNodes; with AINode next to the second one |
| `remote` | the client on another host |
| `iotbench` | analytics next to IoT-Benchmark |
| `gil_free`, `mps`, `threads`, `one_slot`, `queue_order` | why AINode stops scaling; one device slot; IoTDB's queue order |
| `extras` | several models on one GPU, CPU time per query, a composed query |
| `faults`, `faults_memory` | injected device failures, a full GPU |
| `accuracy` | the anomaly scores on TSB-AD-U against TSB-AD's CPU detectors |

**First queries after a start.** Round `r1` of `rounds` and of `chronos2/rounds` follows a restart of IoTDB and AINode, so its
runs with `rep` 0 are the cold starts, and in `rounds/r1/baselines.csv` the first compilation of each input shape.

**Agreement of the results.** The `*_compare.csv` files next to the timings compare the answers of the paths to the same
query. The paper's forecast comparison uses `full_context`, and `chronos2/rounds` for AINode's built-in model.
`matrixprofile/concurrent_check.txt` compares four clients at once with one.

The rate of Strand's Chronos-2 forecasts at 16 clients depends on what ran before. In `cores`, which the paper reports, each
run follows queries that hardly use the GPU, and it reaches about 316 queries/s. In `chronos2/cores`, only forecasts ran,
one after another without a pause, and Strand reached about 190. AINode's rate is about the same in both.
