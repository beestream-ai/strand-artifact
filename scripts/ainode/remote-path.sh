#!/bin/bash
# Routes the DataNode's connections to AINode through a second host and back, so that every request and result
# crosses the network twice: an upper bound for AINode one network hop away, on the same GPU.
#
#   remote-path.sh up HOST     # AINode started with STRAND_AINODE_BIND_PORT=10811 (ain_rpc_port stays 10810)
#   remote-path.sh down
#
# DATABASE_HOST:10810 (what the DataNode connects to) -> ssh -L -> HOST:17010 -> ssh -R -> DATABASE_HOST:10811 (AINode).
# Both sessions get a terminal, so OpenSSH disables Nagle's algorithm on them, and
# ObscureKeystrokeTiming=no stops OpenSSH 9.5+ from holding small writes of terminal sessions for up to 20 ms.
set -euo pipefail
ADV=${ADV_PORT:-10810}
BIND=${BIND_PORT:-10811}
MID=${MID_PORT:-17010}
O="-o BatchMode=yes -o Ciphers=aes128-gcm@openssh.com -o Compression=no -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ObscureKeystrokeTiming=no"
case $1 in
up)
  ssh $O -f -tt -R $MID:127.0.0.1:$BIND "$2" 'sleep 86400' </dev/null >/dev/null 2>&1
  sleep 2
  ssh $O -f -tt -L $ADV:127.0.0.1:$MID "$2" 'sleep 86400' </dev/null >/dev/null 2>&1
  sleep 2
  ps -eo args | grep -E "[R] $MID:127.0.0.1:$BIND|[L] $ADV:127.0.0.1:$MID"
  ;;
down)
  ps -eo pid,args | grep -E "[R] $MID:127.0.0.1:$BIND|[L] $ADV:127.0.0.1:$MID" | awk '{print $1}' | xargs -r kill
  ;;
esac
