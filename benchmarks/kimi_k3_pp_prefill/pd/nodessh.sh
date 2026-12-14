#!/usr/bin/env bash
# nodessh.sh <node id> <cmd>: run a command on a GPU node. Set NODE_JUMP (ssh jump host) and NODE_HOST_FMT
# (printf format that turns the node id into a host name, e.g. "gpu-node-%s").
n=$1; shift
H=$(printf "${NODE_HOST_FMT:?set NODE_HOST_FMT}" "$n")
exec ssh -o BatchMode=yes ${NODE_JUMP:+-J $NODE_JUMP} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR "$H" "$*"
