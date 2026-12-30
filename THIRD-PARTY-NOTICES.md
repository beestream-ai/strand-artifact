# Third-party notices

`lib/strand-0.1.1.jar` bundles the compiled classes of the following open-source libraries. Each stays under
its own licence, whose full text is in `licenses/`. Strand itself is under the Apache License 2.0 (`LICENSE`).

| Component | Version | Classes in the jar | Licence | Licence text |
|---|---|---|---|---|
| [kshape-tornadovm](https://github.com/beehive-lab/kshape-tornadovm) | 0.1.0-SNAPSHOT | `org.beehive.kshape` | MIT, Copyright (c) 2026 Beehive lab | `licenses/kshape-tornadovm-LICENSE.txt` |
| [tsb-ad-tornadovm](https://github.com/beehive-lab/tsb-ad-tornadovm) | 0.1.0-SNAPSHOT | `org.beehive.tsbad` | MIT, Copyright (c) 2026 Beehive lab | `licenses/tsb-ad-tornadovm-LICENSE.txt` |
| [jitCast](https://github.com/beestream-ai/jitCast) | 0.1.0-jdk22plus | `ai.beestream.jitcast` | Apache License 2.0, Copyright (c) 2026 Beestream Ltd | `licenses/jitcast-LICENSE.txt`, with its notice in `licenses/jitcast-NOTICE.txt` |

tsb-ad-tornadovm reimplements algorithms of [TSB-AD](https://github.com/TheDatumOrg/TSB-AD) (Apache License
2.0) and does not include its code. jitCast's notice credits code derived from
[jitllm](https://github.com/beehive-lab/jitllm) (MIT).

The following are needed at run time but are **not** included; obtain them from their providers:

* [Apache IoTDB](https://iotdb.apache.org) 2.0.13-SNAPSHOT (Apache License 2.0), including its `library-udf` for the
  CPU fallback of `cluster_gpu`. `setup.sh` builds both from source.
* [TornadoVM](https://github.com/beehive-lab/TornadoVM) 8.2.0, under its own licence (see its repository).
* A JDK 22 or newer.
* Model checkpoints for `jitcast_forecast`, under their authors' terms: Amazon's Chronos-2 (Apache License 2.0),
  Mistral AI's Timestral (a Modified MIT licence with a revenue condition) and NX-AI's TiRex-2 (NX-AI's own
  licence).
* For the benchmark comparison: IoTDB's AINode 2.0.13-SNAPSHOT, PyTorch, and the reference engines it runs.
