# Reproducing the paper's experiments

This repository reproduces the evaluation of the paper on Strand, which compares GPU time-series analytics inside Apache
IoTDB's DataNode (Strand) with the same analytics in AINode, IoTDB's separate Python service.

There are three ways to use it:

| You have | You can | Command | Time |
|---|---|---|---|
| Any computer with Python | recompute the paper's tables and figures from our raw measurements | `./tables.py` | seconds |
| Linux with an NVIDIA GPU | install everything and check the main comparison | `./setup.sh all && ./run.sh quick` | about 1 hour |
| The same | rerun the single-host experiments and print them next to the paper's | `./run.sh all` | about 3 hours |

## 1. The paper's numbers from the raw measurements

Needs Python 3.9 or newer, on any system; no GPU and no database.

```bash
git clone https://github.com/beestream-ai/strand-artifact.git
cd strand-artifact
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python3 tables.py                      # Tables 2 to 7, and the data of Figures 4 to 7
python3 tables.py --figures figures    # also draws the figures, as PDF files in figures/
```

The raw measurements are in [`results/`](results), one CSV line per run of a query; [`results/README.md`](results/README.md)
says which experiment each folder holds.

## 2. Requirements for running the experiments

`./setup.sh check` tests all of these and changes nothing.

| | Needed | We used |
|---|---|---|
| System | Linux on x86-64 or aarch64 | AlmaLinux 9 on aarch64, 128 cores |
| GPU | NVIDIA, 16 GB of memory or more, with its driver | A100, 80 GB |
| CUDA toolkit | only for TiRex-2's reference engine and `pyscamp`; not newer than the driver supports | 13.0 |
| JDK | 22 or newer, in `JAVA_HOME` | 25 |
| Memory and disk | 32 GB of RAM; 40 GB free, and the disk less than 95% full | 512 GB of RAM |
| Tools | `git`, `curl`, `unzip`, `python3`, [`uv`](https://docs.astral.sh/uv/getting-started/installation/) | |
| Network | GitHub, Maven Central, PyPI, PyTorch and Hugging Face during `setup.sh` | |
| Ports | 6667, 10710 to 10760 and 10810 free: no other IoTDB on the machine | |

Nothing needs root, and everything is installed below one directory, `$WORK` (default `~/strand-work`). To remove the
installation, run `./run.sh stop` and delete that directory.

On a GPU with less than 32 GB, set `export DEVICE_MEMORY=12GB` (Strand's share of the GPU memory; the default is 24 GB)
before `./run.sh start`.

## 3. Install

```bash
export JAVA_HOME=/path/to/jdk-25
export CUDA_HOME=/usr/local/cuda       # or: export CUDA_HOME=none
export WORK=$HOME/strand-work
./setup.sh check
./setup.sh all                         # 20 to 40 minutes, mostly downloads and the build of IoTDB
```

Set the same variables in every shell that uses the scripts; [`env.sh`](env.sh) lists all of them, and every version and
commit that is installed. Each step of `setup.sh` can be repeated, and skips what is already there.

| Step | Installs |
|---|---|
| `strand` | TornadoVM 8.2.0, and the compiled Strand from this repository (`strand-0.1.1.tar.gz`) |
| `iotdb` | Apache IoTDB 2.0.13-SNAPSHOT, built from its [`research/strand`](https://github.com/apache/iotdb/tree/research/strand) branch |
| `ainode` | AINode from the same sources, in its own Python environment with PyTorch |
| `models` | the checkpoints of Chronos-2, Timestral-5M and TiRex-2, and their authors' inference code |

`research/strand` holds the two changes to AINode that the paper's measurements include: the faster conversion of results
([apache/iotdb#19251](https://github.com/apache/iotdb/pull/19251)) and the fix that keeps the weights of the built-in
Chronos-2 ([apache/iotdb#19769](https://github.com/apache/iotdb/pull/19769)). The paper ran an earlier commit of
2.0.13-SNAPSHOT (`db92a3f`) with the same two changes applied, and every run of IoTDB in `results/` used that version.

The checkpoints come from their authors under their own licences. Timestral's excludes companies above a revenue threshold;
read it before you download the model.

## 4. A first look: `./run.sh quick`

```bash
./run.sh quick
```

This starts IoTDB and AINode, registers both sides' functions, loads two series and runs a short version of the main
comparison: Sub_PCA, MatrixProfile and Chronos-2 with one client, and Sub_PCA with 16. It ends with a table of the paper's
numbers and, in brackets, yours. The first start takes a few minutes longer, because it registers AINode's models.

What to expect on another machine: the absolute times change with the GPU and the CPU, but these should hold.

* On Sub_PCA, Strand is several times faster than AINode with TSB-AD's detector at 100,000 points, and slightly faster than
  AINode with Strand's algorithm.
* With 16 clients, Strand answers several times as many Sub_PCA queries per second as AINode.
* On Chronos-2, Strand is faster than the built-in model, and close to the compiled engine.

Right after IoTDB starts, Strand's times are up to twice as high, because the DataNode's Java code is still being compiled.
Run `./run.sh quick` a second time to see it warm.

## 5. The experiments

```bash
./run.sh load                          # once: writes the synthetic series, less than a minute
./run.sh rounds                        # five rounds, about half an hour each
./setup.sh pyscamp                     # optional, needs the CUDA toolkit: a column of Table 5
./run.sh matrixprofile                 # five rounds, about ten minutes each
./run.sh context
./tables.py --mine $WORK/results       # the paper's numbers and [yours]
```

`./run.sh all` runs `load`, `rounds`, `matrixprofile` and `context`. `tables.py` needs pandas: use the
environment of section 1, or `$WORK/ainode/venv/bin/python tables.py --mine $WORK/results`. `./run.sh rounds 2` gives a
first result in an hour; the first round after a start warms the DataNode up and is left out of the medians.

| In the paper | Command | Raw results of the paper |
|---|---|---|
| Tables 2, 3 and 4; Figures 4 and 7 | `./run.sh rounds`, `./run.sh matrixprofile` | `rounds`, `matrixprofile/rounds`, `chronos2/rounds`, `cores` |
| Table 5 | `./setup.sh pyscamp`, `./run.sh rounds`, `./run.sh matrixprofile` | `rounds`, `pyscamp`, `matrixprofile` |
| Table 6 | `./run.sh rounds`, `./run.sh context` | `rounds`, `full_context` |
| Table 7 | `./setup.sh iotbench`, `./run.sh load`, `./run.sh iotbench` | `iotbench` |
| Python's global interpreter lock (Section 7.6) | `./run.sh gil` | `gil_free` |
| Accuracy of the anomaly scores (Section 7.9) | `./setup.sh tsbad`, `./run.sh accuracy` | `accuracy`, `matrixprofile` |
| Injected device failures (Section 7.9) | `scripts/bench/fault-test.sh`, described in its header | `faults`, `faults_memory` |
| Several models on one GPU, a composed query (Section 7.6) | `scripts/bench/extras.sh`, described in its header | `extras` |
| Figure 5, AINode across the network | by hand, see below | `far`, `matrixprofile/far` |
| Figure 6, two DataNodes; the remote client | needs two GPU hosts; not scripted | `cluster`, `cluster_a10`, `remote` |

**How a time is measured.** The client sends SQL over JDBC and reads every row of the result. In each round, a query runs
five times (three for the slowest ones) and the first run does not count; a table shows the median over the rounds of each
round's median.

**The GPU's temperature.** The long MatrixProfile queries load the GPU enough to heat it up, and a hot GPU lowers its clock.
`./run.sh matrixprofile` therefore waits before every query until the GPU is at 68 °C or below; `COOL_C` sets another limit.

**Figure 5** uses a second host, reachable by SSH without a password, only to pass AINode's traffic through the network
twice. AINode then listens on port 10811, and the tunnel takes its usual port:

```bash
./run.sh stop
scripts/ainode/remote-path.sh up OTHER_HOST
STRAND_AINODE_BIND_PORT=10811 RESULTS=$WORK/results-far PHASES="baselines series concurrency" ./run.sh rounds
./run.sh stop
scripts/ainode/remote-path.sh down
```

## 6. When something goes wrong

| Symptom | What to do |
|---|---|
| `setup.sh check` reports a port in use | Another IoTDB is running. Stop it; the scripts use the default ports. |
| "DataNode is not enough", or writes are refused | The disk is more than 95% full. Free space, or lower `disk_space_warning_threshold` in `$WORK/iotdb/conf/iotdb-system.properties` and run `./run.sh restart`. |
| Rows of TiRex-2 or `pyscamp` show `--` | They need `CUDA_HOME`. If the toolkit is newer than the driver supports, TiRex-2's kernels do not load: use an older toolkit, delete `$WORK/ainode-models` and run `./run.sh register`. |
| Strand is much slower than expected | The query may have run on the CPU, Strand's fallback after a device failure. Look for "device" in `$WORK/iotdb/logs/log_datanode_all.log`; a full GPU is the usual cause, and `DEVICE_MEMORY` sets Strand's share. |
| PyTorch finds no GPU | The wheels are built for CUDA 12.6. For another build, set `TORCH_INDEX` (for example `https://download.pytorch.org/whl/cu130`) before `./setup.sh ainode`. |
| A step stopped halfway | Run it again. Logs are in `$WORK/*.log`, `$WORK/iotdb/logs` and `$WORK/ainode/logs`. |

## 7. What is in this repository

| Path | What it is |
|---|---|
| `setup.sh`, `run.sh`, `env.sh` | install, run, and the settings and pinned versions of both |
| `tables.py` | prints the tables and draws the figures, from our results and yours |
| `results/` | the raw measurements behind the paper |
| `ainode/models/` | AINode's side of the comparison: TSB-AD's detectors, Strand's algorithms in PyTorch, `pyscamp`, and the reference forecasting engines |
| `scripts/`, `python/`, `iotbench/` | the benchmark, the analysis, and the workload with IoT-Benchmark |
| `strand-0.1.1.tar.gz` | Strand, compiled: the functions, the benchmark client and their documentation |

Strand is distributed in binary form, under the Apache License 2.0 (`LICENSE`, `NOTICE` and `THIRD-PARTY-NOTICES.md`). To use it
outside these experiments, see [strand-dist](https://github.com/beestream-ai/strand-dist). The libraries that hold its GPU
kernels are open source:
[tsb-ad-tornadovm](https://github.com/beehive-lab/tsb-ad-tornadovm), [jitCast](https://github.com/beestream-ai/jitCast) and
[kshape-tornadovm](https://github.com/beehive-lab/kshape-tornadovm).
