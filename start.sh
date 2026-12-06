#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# SparkGLM: GLM-5.3-Flash on two or four DGX Sparks, served by Atlas. Run on the
# Spark that will serve the API (rank 0); WORKER names the others, driven over ssh.
#
#   ./start.sh              prepare whatever is missing, then serve
#   ./start.sh fabric       inspect the selected ports without changing anything
#   ./start.sh clock-cap    cap the GPU clock on every Spark (sudo; once per Spark)
#   ./start.sh --version    checkout product version and pinned engine
#   ./start.sh stop         stop every rank
#   ./start.sh status       container state and health
#   ./start.sh logs [worker [HOST]]
#   ./start.sh build | download | convert    run one preparation step
#   ./start.sh --model sage-s2.1-flash [--mode strict] [--drafter dspine2] [command]
#                           Sage S2.1 Flash instead of GLM-5.3-Flash (SPARKGLM_MODEL in .env);
#                           --mode strict (MODE in .env) instead of the Spark default;
#                           --drafter dspine2 (SPARKGLM_DRAFTER in .env) for opt-in DSpine2
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ ${1:-} == --version ]]; then exec python3 install/serve.py --version; fi
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi
: "${WORKER:?set WORKER in .env to the ssh destination of the other Spark, or of the other three (see .env.example)}"
read -r -a workers <<< "$WORKER"
case ${#workers[@]} in
  1) world=2 tp_profile=4x1m ;;
  3) world=4 tp_profile=4x1m-tp4 ;;
  *) echo "WORKER names the other Spark, or the other three of four" >&2; exit 2 ;;
esac
# The Hugging Face hub cache that holds the pinned snapshots (the same path on every Spark).
MODEL_ROOT=${MODEL_ROOT:-${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}}
PROFILE=${PROFILE:-$tp_profile}
MODE=${MODE:-spark}
while [[ ${1:-} == --mode || ${1:-} == --model || ${1:-} == --drafter ]]; do
  [[ $# -ge 2 ]] || { echo "$1 needs a value" >&2; exit 2; }
  case $1 in --mode) MODE=$2 ;; --model) SPARKGLM_MODEL=$2 ;; --drafter) SPARKGLM_DRAFTER=$2 ;; esac
  shift 2
done
[[ $MODE == spark || $MODE == strict ]] || { echo "--mode must be spark or strict" >&2; exit 2; }
IMAGE=${IMAGE:-}
CHECKPOINT=nvidia/GLM-5.3-Flash-FP4-Local@76348ddb2be2e35e39ecfc00e75dc07703f4f3d5
case ${SPARKGLM_MODEL:=glm-5.3-flash} in
  glm-5.3-flash) ;;
  sage-s2.1-flash) CHECKPOINT=Enntity/Sage-S2.1-Flash-NVFP4@6967e49571a951ac0c71bb554eeeca365e838130 ;;
  *) echo '--model (SPARKGLM_MODEL) must be glm-5.3-flash or sage-s2.1-flash' >&2; exit 2 ;;
esac
# .env may name another GLM-5.3-Flash checkpoint (both values or neither); the image stays the same.
if [[ -n ${CHECKPOINT_REPO:-} || -n ${CHECKPOINT_REVISION:-} ]]; then
  [[ $SPARKGLM_MODEL == glm-5.3-flash ]] ||
    { echo "CHECKPOINT_REPO and CHECKPOINT_REVISION replace glm-5.3-flash's checkpoint; unset them for --model $SPARKGLM_MODEL" >&2; exit 2; }
  [[ ${CHECKPOINT_REPO:-} =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$ && ${CHECKPOINT_REVISION:-} =~ ^[0-9a-f]{40}$ ]] ||
    { echo 'set both CHECKPOINT_REPO (owner/name) and CHECKPOINT_REVISION (a 40-hex commit) in .env, or neither' >&2; exit 2; }
  CHECKPOINT=$CHECKPOINT_REPO@$CHECKPOINT_REVISION
fi
case ${SPARKGLM_DRAFTER:=dflash2} in
  dflash2) DRAFTER=incoai/GLM-5.3-Flash-DFlash2@6cc6c481eee930a5139619ed919f78726371adbc ;;
  dspine2) DRAFTER=0xSero/GLM-5.3-Flash-DSpine@2c0a63b99802d00a2f2786adb809b5e5abb47567 ;;
  *) echo '--drafter (SPARKGLM_DRAFTER) must be dflash2 or dspine2' >&2; exit 2 ;;
esac
# A supervisor (such as Irori's capture proxy) may pick rank 0's loopback API
# port per start in $PORT; served through a bind-mounted serve.py, no rebuild.
ENGINE_PORT=${PORT:-8893}
[[ $ENGINE_PORT =~ ^[0-9]{1,5}$ ]] && ((ENGINE_PORT >= 1024 && ENGINE_PORT <= 65535)) ||
  { echo "PORT must be a TCP port from 1024 to 65535" >&2; exit 2; }
rank0_port=()
[[ -z ${PORT:-} ]] || rank0_port=(--api-port "$PORT" --serve-py "$PWD/install/serve.py")
API=http://127.0.0.1:$ENGINE_PORT
NAME=atlas-sparkglm-rank
# The engine serves rank 0's loopback only. API_BIND (such as 0.0.0.0) also
# exposes it on API_PORT through a forwarder; the API has no authentication.
PROXY=atlas-sparkglm-api
PROXY_IMAGE=alpine/socat@sha256:c95c67c1b4860a195bb2ea1351cb8388e1ec1bf4636633ccac7e0d19661ed5fe
API_PORT=${API_PORT:-8083}
if [[ -n ${API_BIND:-} ]]; then
  [[ $API_BIND =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] || { echo "API_BIND must be an IPv4 address, such as 0.0.0.0" >&2; exit 2; }
  [[ $API_PORT =~ ^[0-9]{1,5}$ ]] && ((API_PORT >= 1 && API_PORT <= 65535 && API_PORT != ENGINE_PORT)) ||
    { echo "API_PORT must be a TCP port other than the engine's $ENGINE_PORT" >&2; exit 2; }
fi

say() { printf '\033[1m== %s\033[0m\n' "$*"; }
on() { ssh -o BatchMode=yes "$1" "${@:2}"; }
# Run a local script on a worker with safely quoted arguments.
script_on() { local host=$1 script=$2; shift 2; on "$host" "bash -s -- $(printf '%q ' "$@")" < "$script"; }
has_image() { docker image inspect "$IMAGE" >/dev/null 2>&1; }

fabric_ports() { bash install/fabric-ports.sh; }

pick_fabric() {
  local here there choice
  ((world == 4)) && { pick_ring; return; }
  here=$(fabric_ports)
  there=$(on "${workers[0]}" "bash -s" < install/fabric-ports.sh)
  choice=$(python3 fabric.py "$here" "$there" \
    "${LEADER_FABRIC_HCA:-${FABRIC_HCA:-}}" "${WORKER_FABRIC_HCA:-${FABRIC_HCA:-}}" \
    "${LEADER_FABRIC_INTERFACE:-${FABRIC_INTERFACE:-}}" "${WORKER_FABRIC_INTERFACE:-${FABRIC_INTERFACE:-}}" \
    "${LEADER_ADDRESS:-}") || return 2
  read -r hca0 iface0 ip0 hca1 iface1 ip1 <<< "$choice"
  say "fabric: $hca0 ($iface0, $ip0) here; $hca1 ($iface1, $ip1) on ${workers[0]}"
}

# Four Sparks: one line per rank (rank host kind interface leader left right),
# host 0 being this one, in the order the cables put them.
pick_ring() {
  local here inventories=() host rank kind iface left right
  here=$(fabric_ports)
  for host in "${workers[@]}"; do inventories+=("$(on "$host" "bash -s" < install/fabric-ports.sh)"); done
  plan=$(python3 fabric.py topology "$here" "${inventories[@]}") || return 2
  while read -r rank host kind iface _ left right; do
    say "rank $rank on $(host_name "$host"): $kind, $iface, left $left, right $right"
  done <<< "$plan"
  check_sockets "$here" "${inventories[@]}"
}

host_name() { if (($1)); then echo "${workers[$1 - 1]}"; else echo here; fi; }

# NCCL's startup sockets join every rank's interface address to every other's.
# Across point-to-point links that takes host routes and forwarding; without
# them the far ranks retry for hours. The launcher adds the routes a host lacks
# (sudo; FABRIC_ROUTES=0 to skip) and never replaces one: another stack on the
# same Sparks may route these addresses its own way, and the ping below checks
# whatever route is there. Forwarding stays yours to allow (see the docs).
# Each host's command reads /dev/null: ssh would read the rest of the route list.
add_routes() {  # each host's port inventory, this host first
  local rank host dst via dev src
  python3 fabric.py routes "$@" | while read -r rank host dst via dev src; do
    run_at "$host" "ip -4 route show $dst/32 | grep -q . || {
      sudo -n ip route add $dst/32 via $via dev $dev src $src && echo '  added $dst/32 via $via dev $dev src $src on $(host_name "$host")'; }" </dev/null ||
      { echo "could not add the route to $dst on $(host_name "$host") (needs passwordless sudo for ip; or set FABRIC_ROUTES=0 and add it by hand)" >&2; return 2; }
  done
}

check_sockets() {  # each host's port inventory, this host first
  local inventories=("$@") hosts=() addrs=() rank host iface rest src dst others unreachable failed=0
  while read -r rank host _ iface rest; do
    hosts[rank]=$host
    addrs[rank]=$(awk -v i="$iface" '$2 == i {sub(/\/.*/, "", $3); print $3; exit}' <<< "${inventories[host]}")
  done <<< "$plan"
  if [[ ${FABRIC_ROUTES:-1} == 1 ]]; then add_routes "${inventories[@]}" || return 2; fi
  for src in 0 1 2 3; do
    others=()
    for dst in 0 1 2 3; do ((dst == src)) || others+=("${addrs[dst]}"); done
    unreachable=$(run_at "${hosts[src]}" "for a in ${others[*]}; do ping -c1 -W2 -I ${addrs[src]} \$a >/dev/null 2>&1 || echo \$a; done")
    for dst in $unreachable; do
      echo "rank $src ($(host_name "${hosts[src]}"), ${addrs[src]}) cannot reach $dst" >&2
      failed=1
    done
  done
  if ((failed)); then
    echo "Every rank must reach the others' socket addresses: add host routes and allow forwarding between the fabric subnets (docs/INSTALL-MANUAL.md#four-spark-chain-or-ring)." >&2
    return 2
  fi
  say "sockets: every rank reaches ${addrs[*]}"
}
run_at() { if (($1)); then on "${workers[$1 - 1]}" "$2"; else bash -c "$2"; fi; }

# Sustained full GPU load can power an uncapped Spark off, with no log.
clock_cap() {
  local max=${GPU_CLOCK_MAX_MHZ:-2200}
  # It reaches a root shell on the worker unquoted, so it must be a plain number.
  [[ $max =~ ^[0-9]+$ ]] || { echo "GPU_CLOCK_MAX_MHZ must be a number of MHz" >&2; exit 2; }
  say "GPU clock cap 300,$max MHz here (sudo)"
  sudo bash gpu-clock-cap.sh "$max"
  for host in "${workers[@]}"; do
    say "GPU clock cap 300,$max MHz on $host (sudo)"
    ssh -t "$host" "sudo bash -c $(printf '%q' "$(cat gpu-clock-cap.sh)") gpu-clock-cap $max"
  done
}

check_clock_cap() {
  [[ ${CLOCK_CAP:-1} == 0 ]] && return
  local host
  for host in here "${workers[@]}"; do
    if [[ $host == here ]]; then systemctl is-active --quiet gpu-clock-cap.service && continue
    else on "$host" systemctl is-active --quiet gpu-clock-cap.service && continue; fi
    echo "GPU clocks are not capped on $host: long prefills can power the Spark off." >&2
    echo "Run ./start.sh clock-cap once (sudo on both Sparks), or set CLOCK_CAP=0 to skip this check." >&2
    exit 2
  done
}

build() {
  say "image $IMAGE"
  if ! has_image; then
    if [[ ${BUILD:-0} == 1 ]] || ! docker pull "$IMAGE"; then
      say "building $IMAGE from source (a cold build takes 30-60 minutes)"
      IMAGE=$(install/build.sh)
    fi
  fi
  for host in "${workers[@]}"; do
    on "$host" docker image inspect "$IMAGE" >/dev/null 2>&1 && continue
    on "$host" docker pull "$IMAGE" || { say "copying the image to $host"; docker save "$IMAGE" | on "$host" docker load; }
  done
}

# A pinned owner/name@commit's snapshot directory, relative to MODEL_ROOT.
snapshot() { local repo=${1%@*}; echo "models--${repo/\//--}/snapshots/${1#*@}"; }

hf_download() {  # repo revision, into the cache; uses a throwaway container when hf is not installed
  if command -v hf >/dev/null; then
    HF_HUB_CACHE=$MODEL_ROOT hf download "$1" --revision "$2"
  else
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_TOKEN -e HF_HUB_CACHE="$MODEL_ROOT" \
      -v "$MODEL_ROOT:$MODEL_ROOT" python:3.12-slim sh -c \
      'pip install -q --disable-pip-version-check --target /tmp/hf huggingface_hub &&
        PYTHONPATH=/tmp/hf /tmp/hf/bin/hf download "$0" --revision "$1"' "$1" "$2"
  fi
}

# One ssh stream moves ~0.5 GB/s; eight parallel streams fill ~3.5 GB/s of the
# cable. The final rsync picks up the small files and anything left over.
copy_to() {  # worker, directory name under MODEL_ROOT
  on "$1" mkdir -p "$MODEL_ROOT"
  (cd "$MODEL_ROOT" && find "$2" -type f -size +64M ! -name '*.incomplete' -print0) |
    xargs -0 -P8 -I{} rsync -aR -e 'ssh -c aes128-gcm@openssh.com' "$MODEL_ROOT/./{}" "$1:$MODEL_ROOT/"
  rsync -a --exclude "*.incomplete" "$MODEL_ROOT/$2" "$1:$MODEL_ROOT/"
}

# Download each pinned checkpoint into the cache once (a snapshot already there
# is reused), then mirror its cache directory to the workers. The marker is
# written only after every copy is complete.
download() {
  local spec repo revision dir host
  for spec in "$CHECKPOINT" "$DRAFTER"; do
    repo=${spec%@*} revision=${spec#*@}
    dir="$MODEL_ROOT/models--${repo/\//--}"
    [[ $(cat "$dir/.sparkglm-revision" 2>/dev/null) == "$revision" ]] && continue
    say "download $repo @ $revision"
    hf_download "$repo" "$revision"
    # hf 2.x links large blobs to a store outside $dir, which neither the copy nor
    # the containers' mounts include: hard-link them in place (no extra space).
    find "$dir/blobs" -type l -exec bash -ec 'for b; do ln -f "$(readlink -f "$b")" "$b"; done' _ {} +
    for host in "${workers[@]}"; do say "copy $repo to $host:$MODEL_ROOT"; copy_to "$host" "${dir##*/}"; done
    echo "$revision" > "$dir/.sparkglm-revision"
  done
}

# Only NVIDIA's earlier NVFP4 release needs the MTP overlay; FP4-Local ships its
# MTP layer quantized and is served as published.
convert() {
  [[ ${CHECKPOINT%@*} == nvidia/GLM-5.3-Flash-NVFP4 ]] || { say "no overlay: ${CHECKPOINT%@*} is served as published"; return; }
  local src; src=$(snapshot "$CHECKPOINT")
  say "overlay on this node"; install/convert.sh "$MODEL_ROOT" "$IMAGE" "$src"
  for host in "${workers[@]}"; do say "overlay on $host"; script_on "$host" install/convert.sh "$MODEL_ROOT" "$IMAGE" "$src"; done
}

stop() {
  local host
  docker rm -f "$PROXY" "${NAME}0" >/dev/null 2>&1 || true
  for host in "${workers[@]}"; do on "$host" docker rm -f "${NAME}1" "${NAME}2" "${NAME}3" >/dev/null 2>&1 || true; done
}

state() { docker inspect -f '{{.State.Status}}' "${NAME}0" 2>/dev/null || echo absent; }
# A worker holds one rank, whichever the cables gave it.
worker_state() { on "$1" docker ps -a --filter "name=$NAME" --format "'{{.State}}'" 2>/dev/null | grep . || echo absent; }
worker_logs() { on "$1" "docker logs ${*:2} \$(docker ps -aq --filter name=$NAME | head -1)"; }

proxy() {
  [[ -n ${API_BIND:-} ]] || return 0
  local url=http://${API_BIND/#0.0.0.0/127.0.0.1}:$API_PORT
  docker run -d --name "$PROXY" --restart no --network host --read-only --cap-drop ALL \
    --security-opt no-new-privileges=true "$PROXY_IMAGE" \
    "TCP-LISTEN:$API_PORT,bind=$API_BIND,fork,reuseaddr" TCP:127.0.0.1:$ENGINE_PORT >/dev/null
  curl -sf --retry 5 --retry-connrefused --retry-delay 1 "$url/health" >/dev/null ||
    { docker logs "$PROXY" 2>&1 | tail -5; echo "the forwarder on $API_BIND:$API_PORT did not answer" >&2; exit 1; }
  say "forwarding $API_BIND:$API_PORT to $API (no authentication)"
}

serve() {
  local common
  common=(--model-root "$MODEL_ROOT" --checkpoint "$(snapshot "$CHECKPOINT")" --drafter "$(snapshot "$DRAFTER")" --drafter-kind "$SPARKGLM_DRAFTER" --image "$IMAGE"
          --profile "$PROFILE" --mode "$MODE"
          --tool-guard "${TOOL_GUARD:-on}" --tool-guard-max-bytes "${TOOL_GUARD_MAX_BYTES:-1048576}"
          --tool-guard-allow-hosts "${TOOL_GUARD_ALLOW_HOSTS:-}" --tool-guard-deny-hosts "${TOOL_GUARD_DENY_HOSTS:-}"
          ${THINKING_OFF:+--thinking-off "$THINKING_OFF"}
          ${GPU_MEMORY_UTILIZATION:+--gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"}
          ${PREFIX_CACHE_DIR:+--prefix-cache-dir "$PREFIX_CACHE_DIR"} ${PREFIX_CACHE_GB:+--prefix-cache-gb "$PREFIX_CACHE_GB"})
  case ${DISPLAY_CARVEOUT:-0} in
    0) ;;
    1) common+=(--display-carveout) ;;
    *) echo "DISPLAY_CARVEOUT must be 0 or 1" >&2; exit 2 ;;
  esac
  case ${KV_SHARD:-1} in
    0) ;;
    1) common+=(--kv-shard) ;;
    *) echo "KV_SHARD must be 0 or 1" >&2; exit 2 ;;
  esac
  case ${STRICT_MTP:-0} in
    0) ;;
    1) common+=(--strict-mtp) ;;
    *) echo "STRICT_MTP must be 0 or 1" >&2; exit 2 ;;
  esac
  stop
  if ((world == 4)); then
    say "start the ranks on ${workers[*]}, then rank 0 here (profile $PROFILE, mode $MODE)"
    local rank host kind iface leader left right args
    while read -r rank host kind iface leader left right; do
      # TOPOLOGY=chain leaves a ring's closing link unused.
      if [[ ${TOPOLOGY:-$kind} == chain ]]; then
        kind=chain; ((rank == 0)) && left=-; ((rank == 3)) && right=-
      fi
      args=(--rank "$rank" --world-size 4 --topology "$kind" --leader-address "$leader" --fabric-interface "$iface" "${common[@]}")
      [[ $left == - ]] || args+=(--left-hca "$left")
      [[ $right == - ]] || args+=(--right-hca "$right")
      if ((host)); then script_on "${workers[host - 1]}" install/start-node.sh "${args[@]}"
      else install/start-node.sh "${args[@]}" ${rank0_port[@]+"${rank0_port[@]}"}; fi
    done < <(sort -rn <<< "$plan")
  else
    say "start rank 1 on ${workers[0]}, then rank 0 here (leader $ip0, profile $PROFILE, mode $MODE)"
    script_on "${workers[0]}" install/start-node.sh --rank 1 --leader-address "$ip0" --fabric-hca "$hca1" --fabric-interface "$iface1" --no-fabric-siblings "${common[@]}"
    install/start-node.sh --rank 0 --leader-address "$ip0" --fabric-hca "$hca0" --fabric-interface "$iface0" --no-fabric-siblings "${common[@]}" ${rank0_port[@]+"${rank0_port[@]}"}
  fi
  say "loading (about 2.5 minutes)"
  for ((i = 0; i < 120; i++)); do
    if curl -sf "$API/health" >/dev/null; then
      curl -fsS --max-time 300 "$API/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model": "glm-5.3-flash-atlas",
        "max_tokens": 1024, "temperature": 0, "top_p": 1, "reasoning_effort": "low",
        "messages": [{"role": "user", "content": "What is 17*23? Answer with the number."}]}' |
        python3 install/smoke.py
      proxy
      say "ready: $API/v1 model glm-5.3-flash-atlas"
      return
    fi
    if [[ $(state) != running ]]; then docker logs --tail 40 "${NAME}0"; echo 'rank 0 stopped' >&2; exit 1; fi
    for host in "${workers[@]}"; do
      if [[ $(worker_state "$host") != running ]]; then worker_logs "$host" --tail 40; echo "the rank on $host stopped" >&2; exit 1; fi
    done
    sleep 10
  done
  echo 'not ready after 20 minutes; see ./start.sh logs' >&2; exit 1
}

if [[ ${1:-up} == fabric ]]; then pick_fabric; exit; fi
if [[ ${1:-up} == clock-cap ]]; then clock_cap; exit; fi
if [[ ${1:-up} == up ]]; then
  SPARKGLM_TOOL_GUARD="${TOOL_GUARD:-on}" SPARKGLM_TOOL_GUARD_MAX_BYTES="${TOOL_GUARD_MAX_BYTES:-1048576}" \
  SPARKGLM_TOOL_GUARD_ALLOW_HOSTS="${TOOL_GUARD_ALLOW_HOSTS:-}" SPARKGLM_TOOL_GUARD_DENY_HOSTS="${TOOL_GUARD_DENY_HOSTS:-}" \
    python3 -c 'import os,sys; sys.path.insert(0,"install"); import serve; serve.tool_guard_args(os.environ, [])'
  pick_fabric; check_clock_cap
fi
IMAGE=${IMAGE:-$(install/build.sh --tag)}
mkdir -p "$MODEL_ROOT"; MODEL_ROOT=$(realpath "$MODEL_ROOT")
case ${1:-up} in
  up) build; download; convert; serve ;;
  build | download | convert | stop) "$1" ;;
  status)
    echo "checkout: $(python3 install/serve.py --version | head -1)"
    docker inspect -f 'running rank 0: version={{index .Config.Labels "org.opencontainers.image.version"}} image={{.Image}}' "${NAME}0" 2>/dev/null || true
    for host in "${workers[@]}"; do
      echo "$host: $(on "$host" docker ps -a --filter "name=$NAME" --format "'{{.Names}} {{.State}} image={{.Image}}'" 2>/dev/null)"
    done
    echo "image  $IMAGE"
    echo "rank 0 $(state)"
    curl -sf "$API/health" >/dev/null && echo "health ok ($API)" || echo 'health: not serving'
    docker ps --filter "name=^$PROXY\$" --format 'forwarder {{.Status}}' ;;
  logs) if [[ ${2:-} == worker ]]; then worker_logs "${3:-${workers[0]}}" -f --tail 100; else docker logs -f --tail 100 "${NAME}0"; fi ;;
  *) sed -n '5,16p' "$0" >&2; exit 2 ;;
esac
