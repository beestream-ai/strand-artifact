#!/bin/bash
# Installs the UDF jar into an IoTDB installation, restarts its DataNode with the TornadoVM flags and
# registers the GPU UDFs.
#
# Usage: deploy-udfs.sh <jar> [iotdb-home]
# Environment:
#   JAVA_HOME, TORNADOVM_HOME  the DataNode runs on that JDK with @$TORNADOVM_HOME/tornado-argfile
#   JITCAST_MODELS=DIR         checkpoint directory for jitcast_forecast's model_id
#   UDF_TIMING=FILE            the UDFs append per-stage timings to FILE
#   EXTRA_JVM_OPTS             more DataNode JVM options
set -euo pipefail

JAR=$1
IOTDB_HOME=${2:-${IOTDB_HOME:?set IOTDB_HOME or pass it}}
CLI="$IOTDB_HOME/sbin/start-cli.sh -h 127.0.0.1 -p 6667 -u root -pw root"

"$IOTDB_HOME/sbin/stop-datanode.sh" || true
for _ in $(seq 1 60); do
  pgrep -f 'org.apache.iotdb.db.service.DataNode' >/dev/null || break
  sleep 1
done
for old in "$IOTDB_HOME"/ext/udf/strand-[0-9]*.jar; do      # with two versions there, IoTDB may load the older one
  [ "$old" -ef "$JAR" ] || rm -f "$old"
done
[ "$IOTDB_HOME/ext/udf/$(basename "$JAR")" -ef "$JAR" ] || cp "$JAR" "$IOTDB_HOME/ext/udf/"
# jitcast uses the Vector API on the host
OPTS="@$TORNADOVM_HOME/tornado-argfile --add-modules jdk.incubator.vector"
[ -n "${JITCAST_MODELS:-}" ] && OPTS="$OPTS -Dstrand.jitcast.models=$JITCAST_MODELS"
[ -n "${UDF_TIMING:-}" ] && OPTS="$OPTS -Dstrand.udf.timing=$UDF_TIMING"
[ -n "${EXTRA_JVM_OPTS:-}" ] && OPTS="$OPTS $EXTRA_JVM_OPTS"
IOTDB_JVM_OPTS="$OPTS" nohup "$IOTDB_HOME/sbin/start-datanode.sh" > "$IOTDB_HOME/dn.out" 2>&1 &
for _ in $(seq 1 120); do
  $CLI -e "show version" >/dev/null 2>&1 && break
  sleep 1
done

register() {
  # an existing function of the same name is kept
  $CLI ${3:-} -e "CREATE FUNCTION $1 AS '$2'" 2>&1 | grep -v 'the same name UDF has been created' | grep -E 'Msg|rror' || true
}
register cluster_gpu ai.beestream.strand.kshape.UDTFClusterGPU
register anomaly_gpu ai.beestream.strand.tsbad.UDTFAnomalyGPU
register vus_gpu ai.beestream.strand.tsbad.UDTFVusGPU
register kshape_gpu ai.beestream.strand.kshape.UDTFKShapeGPU
register jitcast_forecast ai.beestream.strand.jitcast.JitcastForecast "-sql_dialect table"
register anomaly_gpu ai.beestream.strand.tsbad.TableAnomalyGPU "-sql_dialect table"
register cluster_gpu ai.beestream.strand.kshape.TableClusterGPU "-sql_dialect table"
register kshape_gpu ai.beestream.strand.kshape.TableKShapeGPU "-sql_dialect table"
$CLI -e "show functions" | grep -iE 'gpu'
$CLI -sql_dialect table -e "show functions" | grep -iE 'jitcast|anomaly|cluster|kshape'
