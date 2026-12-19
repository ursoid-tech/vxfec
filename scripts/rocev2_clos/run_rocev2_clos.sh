#!/usr/bin/env bash
#
# run_rocev2_clos.sh — Local Multi-Spine 2-Leaf / N-Spine L3 ECMP Clos + Soft-RoCEv2 (rdma_rxe) Benchmark
#
# Default Topology (8 Spines, MTU 9000 Jumbo Frames, Linux fib_multipath_hash_policy=1 L4 ECMP):
#
#   [vxf_h0:   10.10.0.2] ──┐                    ┌── [vxf_spine0..7] (8x Parallel Clos Spines, E-core pinned) ──┐                    ┌── [vxf_h2:   10.10.2.2]
#   [vxf_h1:   10.10.1.2] ──┼── [vxf_leaf0 ECMP] ┤      * 1 Hot Spine (Elephant Collision)                      ├── [vxf_leaf1 ECMP] ┼── [vxf_h3:   10.10.3.2]
#   [vxf_ele0: 10.10.10.2] ─┘                    └      * 7 Clean Spines (87.5% Open Bisection)               ──┘                    └── [vxf_ele1: 10.10.11.2]
#
# Modes:
#   1. Unprivileged (default, $0/zero-sudo via `unshare -Urnm`):
#      Builds a production `-DVXFEC_ENABLE_SIM=0` `libnccl-vxfec.so` (zero simulator hooks!) and runs
#      live 4-rank ROCm/CUDA GPU `MoE AllToAll` + `DP AllReduce` + `SGEMM` across the 8-spine Clos.
#   2. Kernel Soft-RoCEv2 (`sudo ./scripts/rocev2_clos/run_rocev2_clos.sh --rxe`):
#      Loads `rdma_rxe`, uses `rdma system set netns exclusive` when available (falling back cleanly
#      to `shared` RDMA netns mode with per-host `vxf_rxe0..3` devices when systemd `PrivateNetwork`
#      namespaces keep `rdma_nets` busy), and compares Stock RCCL/NCCL `NCCL_IB` (`IBV_QPT_RC`)
#      head-to-head against `vxfec` (`IBV_QPT_UC` 16 QPs + per-QP UC loss eviction) over the Clos fabric.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

USE_RXE=0
INNER_RUN=0
BENCH_MODE=0
SMOKE_MODE=0
WAN_MODE=0
ITERS_SET=0
TRIALS_SET=0
CLEAN_SET=0
MMU_SET=0
ECN_MIN_SET=0
ECN_MAX_SET=0
ECN_PMAX_SET=0
DELAY_SET=0
SGEMM_MODE="auto" # auto | on | off
NUM_SPINES=8
ITERS=20
TRIALS=1
CLEAN_CONTROL=0
HOST_NIC_MBPS=1200
SPINE_MBPS=1000
ELEPHANT_MBPS=1040
MMU_KB=160
ECN_KB=32
ECN_MAX_KB=96
ECN_PMAX_PCT=10
ONE_WAY_US=200

while [[ $# -gt 0 ]]; do
    case "$1" in
        --rxe) USE_RXE=1; shift ;;
        --smoke) SMOKE_MODE=1; shift ;;
        --bench) BENCH_MODE=1; shift ;;
        --pod) WAN_MODE=0; shift ;;
        --wan) WAN_MODE=1; shift ;;
        --spines) NUM_SPINES="$2"; shift 2 ;;
        --iters) ITERS="$2"; ITERS_SET=1; shift 2 ;;
        --trials) TRIALS="$2"; TRIALS_SET=1; shift 2 ;;
        --clean-control) CLEAN_CONTROL=1; CLEAN_SET=1; shift ;;
        --no-clean-control) CLEAN_CONTROL=0; CLEAN_SET=1; shift ;;
        --with-sgemm) SGEMM_MODE="on"; shift ;;
        --no-sgemm) SGEMM_MODE="off"; shift ;;
        --host-mbps) HOST_NIC_MBPS="$2"; shift 2 ;;
        --spine-mbps) SPINE_MBPS="$2"; shift 2 ;;
        --elephant-mbps) ELEPHANT_MBPS="$2"; shift 2 ;;
        --mmu-kb) MMU_KB="$2"; MMU_SET=1; shift 2 ;;
        --ecn-kb) ECN_KB="$2"; ECN_MIN_SET=1; shift 2 ;;
        --ecn-max-kb) ECN_MAX_KB="$2"; ECN_MAX_SET=1; shift 2 ;;
        --ecn-pmax-pct) ECN_PMAX_PCT="$2"; ECN_PMAX_SET=1; shift 2 ;;
        --one-way-us) ONE_WAY_US="$2"; DELAY_SET=1; shift 2 ;;
        --_inner) INNER_RUN=1; shift ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [[ "$WAN_MODE" -eq 1 ]]; then
    [[ "$DELAY_SET" -eq 0 ]] && ONE_WAY_US=1500
    [[ "$ECN_MIN_SET" -eq 0 ]] && ECN_KB=96
    [[ "$ECN_MAX_SET" -eq 0 ]] && ECN_MAX_KB=288
    [[ "$ECN_PMAX_SET" -eq 0 ]] && ECN_PMAX_PCT=10
    [[ "$MMU_SET" -eq 0 ]] && MMU_KB=512
elif [[ "$ECN_MIN_SET" -eq 1 && "$ECN_MAX_SET" -eq 0 && "$ECN_KB" -gt "$ECN_MAX_KB" ]]; then
    ECN_MAX_KB="$ECN_KB"
fi

if [[ "$BENCH_MODE" -eq 1 && "$SMOKE_MODE" -eq 1 ]]; then
    echo "ERROR: choose either --smoke or --bench" >&2
    exit 1
fi
if [[ "$BENCH_MODE" -eq 1 ]]; then
    [[ "$ITERS_SET" -eq 0 ]] && ITERS=100
    [[ "$TRIALS_SET" -eq 0 ]] && TRIALS=3
    [[ "$CLEAN_SET" -eq 0 ]] && CLEAN_CONTROL=1
fi
if [[ "$TRIALS" -lt 1 ]]; then
    echo "ERROR: --trials must be >= 1 (got $TRIALS)" >&2
    exit 1
fi

if [[ "$NUM_SPINES" -lt 2 || "$NUM_SPINES" -gt 8 ]]; then
    echo "ERROR: --spines must be between 2 and 8 (got $NUM_SPINES)" >&2
    exit 1
fi

if [[ "${USE_RXE}" -eq 1 && "$(id -u)" -ne 0 ]]; then
    echo "ERROR: --rxe requires root (run: sudo $0 --rxe)" >&2
    exit 1
fi

command -v ethtool >/dev/null || { echo "ERROR: ethtool is required for packet-level Clos forwarding" >&2; exit 1; }
TOTAL_CPUS="$(nproc)"

# Step 1: Compile clos_switch + production -DVXFEC_ENABLE_SIM=0 libnccl-vxfec.so in host workspace first
if [[ "$INNER_RUN" -eq 0 ]]; then
    mkdir -p build build-nosim
    cc -O3 -g -std=c11 -Wall -Wextra -Werror scripts/rocev2_clos/clos_switch.c -o build/clos_switch
    make -j"$TOTAL_CPUS" all
    make -j"$TOTAL_CPUS" BUILD_DIR=build-nosim OUT_PREFIX=build-nosim/ \
        CPPFLAGS="-DVXFEC_ENABLE_SIM=0" \
        build-nosim/libnccl-vxfec.so
fi

# Step 2: Re-exec inside unshare -Urnm when running unprivileged so `ip netns` works without sudo
if [[ "$(id -u)" -ne 0 ]]; then
    inner_flags=(--_inner --spines "$NUM_SPINES" --iters "$ITERS" --trials "$TRIALS"
                 --host-mbps "$HOST_NIC_MBPS" --spine-mbps "$SPINE_MBPS" --elephant-mbps "$ELEPHANT_MBPS"
                 --mmu-kb "$MMU_KB" --ecn-kb "$ECN_KB" --ecn-max-kb "$ECN_MAX_KB" --ecn-pmax-pct "$ECN_PMAX_PCT"
                 --one-way-us "$ONE_WAY_US")
    [[ "$WAN_MODE" -eq 1 ]] && inner_flags+=(--wan)
    [[ "$BENCH_MODE" -eq 1 ]] && inner_flags+=(--bench)
    [[ "$SMOKE_MODE" -eq 1 ]] && inner_flags+=(--smoke)
    [[ "$CLEAN_CONTROL" -eq 1 ]] && inner_flags+=(--clean-control) || inner_flags+=(--no-clean-control)
    [[ "$SGEMM_MODE" == "on" ]] && inner_flags+=(--with-sgemm)
    [[ "$SGEMM_MODE" == "off" ]] && inner_flags+=(--no-sgemm)
    exec unshare -Urnm bash "$0" "${inner_flags[@]}"
fi

WORK_TMP="$(mktemp -d /tmp/vxfec_clos.XXXXXX)"
ORIG_RDMA_MODE=""
RXE_SHARED_NETNS=0
RXE_RUN_ID="$$"
created_rxe_devs=()
BG_PIDS=()
SPINE_PIDS=()
NIC_PIDS=()
NIC_COUNT=0
TBF_LINKS=()
ELEPHANT_PIDS=()
HOST_SHAPER_KIND="unshaped"
ALL_NS=(vxf_h0 vxf_h1 vxf_h2 vxf_h3 vxf_leaf0 vxf_leaf1)
if [[ "$ELEPHANT_MBPS" -gt 0 ]]; then
    ALL_NS+=(vxf_ele0 vxf_ele1)
fi
created_namespaces=()
for ((s = 0; s < NUM_SPINES; s++)); do
    ALL_NS+=("vxf_spine${s}")
done

rxe_dev_for_host() {
    local idx="$1"
    if [[ "$RXE_SHARED_NETNS" -eq 1 ]]; then
        echo "vxf_rxe${RXE_RUN_ID:-$$}_${idx}"
    else
        echo "rxe0"
    fi
}

cleanup() {
    set +e
    for p in "${BG_PIDS[@]:-}"; do
        [[ -n "$p" ]] && kill "$p" 2>/dev/null
    done
    wait 2>/dev/null || true
    if [[ "${RXE_SHARED_NETNS:-0}" -eq 1 ]]; then
        for rdev in "${created_rxe_devs[@]:-}"; do
            [[ -n "$rdev" ]] && rdma link del "$rdev" 2>/dev/null || true
        done
    fi
    for ns in "${created_namespaces[@]}"; do
        ip netns del "$ns" 2>/dev/null || true
    done
    if [[ -n "$ORIG_RDMA_MODE" ]]; then
        rdma system set netns "$ORIG_RDMA_MODE" 2>/dev/null || true
    fi
    rm -rf "$WORK_TMP"
}
trap cleanup EXIT

if [[ ! -w /run ]]; then
    export XDG_RUNTIME_DIR="$WORK_TMP/xdg"
    mkdir -p "$XDG_RUNTIME_DIR"
    mount -t tmpfs tmpfs /run
fi
mkdir -p /run/netns

enable_rxe() {
    local original_mode
    modprobe rdma_rxe
    modprobe sch_tbf 2>/dev/null || true
    original_mode="$(rdma system show | awk '{for (i=1; i<NF; i++) if ($i == "netns") {print $(i+1); exit}}')"
    case "$original_mode" in
        exclusive) return ;;
        shared)
            if rdma system set netns exclusive 2>/dev/null; then
                ORIG_RDMA_MODE="$original_mode"
            else
                # Hosts with active systemd PrivateNetwork namespaces keep rdma_nets busy (-EBUSY);
                # per-host vxf_rxe<N> names isolate each host netns cleanly in shared RDMA mode.
                RXE_SHARED_NETNS=1
            fi
            ;;
        *) echo "Cannot determine original RDMA netns mode" >&2; exit 1 ;;
    esac
}

if [[ "$USE_RXE" -eq 1 ]]; then
    # RDMA namespace mode is host-wide. Hold the lock through its restoration.
    exec {rdma_lock_fd}>>/run/vxfec-clos-rxe.lock
    flock -n "$rdma_lock_fd" || { echo "Another Soft-RoCE Clos run is active" >&2; exit 1; }
    enable_rxe
fi

create_namespaces() {
    local ns
    for ns in "${ALL_NS[@]}"; do
        ip netns add "$ns"
        created_namespaces+=("$ns")
        ip -n "$ns" link set lo up
    done
}

create_namespaces

disable_rp_filter() {
    local ns="$1"
    ip netns exec "$ns" sysctl -qw net.ipv4.conf.all.rp_filter=0
    ip netns exec "$ns" sysctl -qw net.ipv4.conf.default.rp_filter=0
}

setup_router_ns() {
    local ns="$1"
    disable_rp_filter "$ns"
    ip netns exec "$ns" sysctl -qw net.ipv4.ip_forward=1
    ip netns exec "$ns" sysctl -qw net.ipv4.fib_multipath_hash_policy=1
    ip netns exec "$ns" sysctl -qw net.ipv4.tcp_ecn=1
}

for h in vxf_h0 vxf_h1 vxf_h2 vxf_h3; do
    disable_rp_filter "$h"
done
if [[ "$ELEPHANT_MBPS" -gt 0 ]]; then
    disable_rp_filter vxf_ele0
    disable_rp_filter vxf_ele1
fi
setup_router_ns vxf_leaf0
setup_router_ns vxf_leaf1

# Keep MMU/ECN/shaping units at one Ethernet frame per queue entry. Preserve
# checksum offload metadata with PACKET_VNET_HDR, but prohibit GSO/GRO batches.
disable_link_offloads() {
    local ns="$1" dev="$2" features
    ip netns exec "$ns" ethtool -K "$dev" tso off gso off gro off lro off \
        tx-udp-segmentation off rx-gro-hw off rx-udp-gro-forwarding off >/dev/null 2>&1 || true
    features="$(ip netns exec "$ns" ethtool -k "$dev")" || return 1
    if ! awk '
        BEGIN {
            split("tcp-segmentation-offload generic-segmentation-offload generic-receive-offload", core)
            for (i in core) {required[core[i]]=1; wanted[core[i]]=1}
            split("large-receive-offload tx-udp-segmentation rx-gro-hw rx-udp-gro-forwarding", optional)
            for (i in optional) wanted[optional[i]]=1
        }
        {key=$1; sub(/:$/, "", key); if (wanted[key]) {seen[key]=1; if ($2 != "off") bad=1}}
        END {for (key in required) if (!seen[key]) bad=1; exit bad ? 1 : 0}
    ' <<< "$features"; then
        echo "ERROR: segmentation/coalescing remains enabled or unverifiable on $ns/$dev" >&2
        return 1
    fi
}

install_tbf_qdisc() {
    local ns="$1" dev="$2" rate_mbps="$3"
    if command -v tc >/dev/null 2>&1 &&
       ip netns exec "$ns" tc qdisc replace dev "$dev" root tbf rate "${rate_mbps}mbit" burst 32kb limit 4mb 2>/dev/null; then
        return 0
    fi
    ip netns exec "$ns" "$ROOT_DIR/build/clos_switch" tbf "$dev" "$rate_mbps" 32768 4194304 2>/dev/null
}

read_tbf_drops() {
    local total=0 entry ns dev d
    for entry in "${TBF_LINKS[@]:-}"; do
        [[ -z "$entry" ]] && continue
        ns="${entry%%:*}"
        dev="${entry#*:}"
        d=""
        if command -v tc >/dev/null 2>&1; then
            d="$(ip netns exec "$ns" tc -s qdisc show dev "$dev" root 2>/dev/null | \
                awk '{for (i=1; i<NF; i++) if ($i == "dropped" || $i == "(dropped") {gsub(/[^0-9]/, "", $(i+1)); print $(i+1); exit}}')" || true
        fi
        if [[ -z "$d" ]]; then
            d="$(ip netns exec "$ns" "$ROOT_DIR/build/clos_switch" tbf-drops "$dev" 2>/dev/null)" || {
                echo "ERROR: failed to read kernel sch_tbf drop counter on ${ns}/${dev}" >&2
                return 1
            }
        fi
        if [[ ! "$d" =~ ^[0-9]+$ ]]; then
            echo "ERROR: invalid kernel sch_tbf drop counter '${d}' on ${ns}/${dev}" >&2
            return 1
        fi
        total=$(( total + d ))
    done
    echo "$total"
}

# Wire Hosts <-> Leaves (MTU 9000 Jumbo frames so rdma_rxe activates IBV_MTU_4096)
# Shapes both host egress and leaf->host delivery at HOST_NIC_MBPS across every transport.
wire_host() {
    local h_idx="$1" leaf_ns="$2" subnet="$3"
    local h_ns="vxf_h${h_idx}"
    local l_if="l_h${h_idx}"
    ip link add eth0 netns "$h_ns" type veth peer name "$l_if" netns "$leaf_ns"
    ip -n "$h_ns" link set eth0 mtu 9000 up
    ip -n "$leaf_ns" link set "$l_if" mtu 9000 up
    disable_link_offloads "$h_ns" eth0
    disable_link_offloads "$leaf_ns" "$l_if"

    if [[ "$HOST_NIC_MBPS" -gt 0 ]]; then
        if install_tbf_qdisc "$h_ns" eth0 "$HOST_NIC_MBPS" &&
           install_tbf_qdisc "$leaf_ns" "$l_if" "$HOST_NIC_MBPS"; then
            TBF_LINKS+=("${h_ns}:eth0" "${leaf_ns}:${l_if}")
            HOST_SHAPER_KIND="kernel sch_tbf @ ${HOST_NIC_MBPS} Mbps"
        else
            ip -n "$h_ns" link del eth0
            local nic_ns="vxf_nic${h_idx}"
            ip netns add "$nic_ns"
            created_namespaces+=("$nic_ns")
            ip -n "$nic_ns" link set lo up
            ip link add eth0 netns "$h_ns" type veth peer name "n${h_idx}_h" netns "$nic_ns"
            ip link add "n${h_idx}_l" netns "$nic_ns" type veth peer name "$l_if" netns "$leaf_ns"
            ip -n "$h_ns" link set eth0 mtu 9000 up
            ip -n "$nic_ns" link set "n${h_idx}_h" mtu 9000 up
            ip -n "$nic_ns" link set "n${h_idx}_l" mtu 9000 up
            ip -n "$leaf_ns" link set "$l_if" mtu 9000 up
            disable_link_offloads "$h_ns" eth0
            disable_link_offloads "$nic_ns" "n${h_idx}_h"
            disable_link_offloads "$nic_ns" "n${h_idx}_l"
            disable_link_offloads "$leaf_ns" "$l_if"
            ip netns exec "$nic_ns" "$ROOT_DIR/build/clos_switch" switch "n${h_idx}_h" "n${h_idx}_l" \
                "$HOST_NIC_MBPS" 4096 0 0 "$WORK_TMP/nic${NIC_COUNT}.stats" &
            local nic_pid="$!"
            BG_PIDS+=("$nic_pid")
            NIC_PIDS+=("$nic_pid")
            NIC_COUNT=$(( NIC_COUNT + 1 ))
            HOST_SHAPER_KIND="L2 wire shaper @ ${HOST_NIC_MBPS} Mbps"
        fi
    fi

    ip -n "$h_ns" addr add "10.10.${subnet}.2/24" dev eth0
    ip -n "$leaf_ns" addr add "10.10.${subnet}.1/24" dev "$l_if"
    ip -n "$h_ns" route add default via "10.10.${subnet}.1" dev eth0
    ip netns exec "$h_ns" sysctl -qw net.ipv4.conf.eth0.rp_filter=0
    ip netns exec "$leaf_ns" sysctl -qw "net.ipv4.conf.${l_if}.rp_filter=0"
    if [[ "$USE_RXE" -eq 1 ]]; then
        local rxe_dev
        rxe_dev="$(rxe_dev_for_host "$h_idx")"
        ip netns exec "$h_ns" rdma link add "$rxe_dev" type rxe netdev eth0
        created_rxe_devs+=("$rxe_dev")
    fi
}

wire_host 0 vxf_leaf0 0
wire_host 1 vxf_leaf0 1
wire_host 2 vxf_leaf1 2
wire_host 3 vxf_leaf1 3

# Wire dedicated cross-rack elephant endpoints directly to Leaf0/Leaf1 so background
# spine cross-traffic does not consume Rank 0/Rank 2's shaped host NICs.
wire_elephant_host() {
    local e_ns="$1" leaf_ns="$2" l_if="$3" subnet="$4"
    ip link add eth0 netns "$e_ns" type veth peer name "$l_if" netns "$leaf_ns"
    ip -n "$e_ns" link set eth0 mtu 9000 up
    ip -n "$leaf_ns" link set "$l_if" mtu 9000 up
    disable_link_offloads "$e_ns" eth0
    disable_link_offloads "$leaf_ns" "$l_if"
    ip -n "$e_ns" addr add "10.10.${subnet}.2/24" dev eth0
    ip -n "$leaf_ns" addr add "10.10.${subnet}.1/24" dev "$l_if"
    ip -n "$e_ns" route add default via "10.10.${subnet}.1" dev eth0
    ip netns exec "$e_ns" sysctl -qw net.ipv4.conf.eth0.rp_filter=0
    ip netns exec "$leaf_ns" sysctl -qw "net.ipv4.conf.${l_if}.rp_filter=0"
}
if [[ "$ELEPHANT_MBPS" -gt 0 ]]; then
    wire_elephant_host vxf_ele0 vxf_leaf0 l_ele0 10
    wire_elephant_host vxf_ele1 vxf_leaf1 l_ele1 11
fi

# Wire Leaf0 <-> Spine[0..N-1] <-> Leaf1
NH_LEAF0=()
NH_LEAF1=()
for ((s = 0; s < NUM_SPINES; s++)); do
    sp_ns="vxf_spine${s}"
    ip link add "l0_s${s}" netns vxf_leaf0 type veth peer name "s${s}_l0" netns "$sp_ns"
    ip link add "l1_s${s}" netns vxf_leaf1 type veth peer name "s${s}_l1" netns "$sp_ns"

    ip -n vxf_leaf0 link set "l0_s${s}" mtu 9000 up
    ip -n vxf_leaf1 link set "l1_s${s}" mtu 9000 up
    ip -n "$sp_ns" link set "s${s}_l0" mtu 9000 up
    ip -n "$sp_ns" link set "s${s}_l1" mtu 9000 up
    disable_link_offloads vxf_leaf0 "l0_s${s}"
    disable_link_offloads vxf_leaf1 "l1_s${s}"
    disable_link_offloads "$sp_ns" "s${s}_l0"
    disable_link_offloads "$sp_ns" "s${s}_l1"

    ip -n vxf_leaf0 addr add "10.20.${s}.1/30" dev "l0_s${s}"
    ip -n vxf_leaf1 addr add "10.20.${s}.2/30" dev "l1_s${s}"
    ip netns exec vxf_leaf0 sysctl -qw "net.ipv4.conf.l0_s${s}.rp_filter=0"
    ip netns exec vxf_leaf1 sysctl -qw "net.ipv4.conf.l1_s${s}.rp_filter=0"

    NH_LEAF0+=(nexthop via "10.20.${s}.2" dev "l0_s${s}" weight 1)
    NH_LEAF1+=(nexthop via "10.20.${s}.1" dev "l1_s${s}" weight 1)
done

# Equal-Cost Multi-Path (ECMP) routes on Leaf0 & Leaf1 across all N Spines
for dst_sub in 2 3 11; do
    ip -n vxf_leaf0 route replace "10.10.${dst_sub}.0/24" "${NH_LEAF0[@]}"
done
for dst_sub in 0 1 10; do
    ip -n vxf_leaf1 route replace "10.10.${dst_sub}.0/24" "${NH_LEAF1[@]}"
done

# Launch Spine[0..N-1] MMU Switch ASIC emulators (1 dedicated E-core per spine on >= 20-core hosts)
for ((s = 0; s < NUM_SPINES; s++)); do
    if [[ "$TOTAL_CPUS" -ge 20 ]]; then
        sp_cpu=$(( 12 + (s % 8) ))
        taskset -c "$sp_cpu" ip netns exec "vxf_spine${s}" "$ROOT_DIR/build/clos_switch" switch "s${s}_l0" "s${s}_l1" \
            "$SPINE_MBPS" "$MMU_KB" "$ECN_KB" "$ONE_WAY_US" "$WORK_TMP/spine${s}.stats" "$ECN_MAX_KB" "$ECN_PMAX_PCT" &
    elif [[ "$TOTAL_CPUS" -ge 16 ]]; then
        sp_cpu=$(( 8 + (s % (TOTAL_CPUS - 8)) ))
        taskset -c "$sp_cpu" ip netns exec "vxf_spine${s}" "$ROOT_DIR/build/clos_switch" switch "s${s}_l0" "s${s}_l1" \
            "$SPINE_MBPS" "$MMU_KB" "$ECN_KB" "$ONE_WAY_US" "$WORK_TMP/spine${s}.stats" "$ECN_MAX_KB" "$ECN_PMAX_PCT" &
    else
        ip netns exec "vxf_spine${s}" "$ROOT_DIR/build/clos_switch" switch "s${s}_l0" "s${s}_l1" \
            "$SPINE_MBPS" "$MMU_KB" "$ECN_KB" "$ONE_WAY_US" "$WORK_TMP/spine${s}.stats" "$ECN_MAX_KB" "$ECN_PMAX_PCT" &
    fi
    sp_pid="$!"
    BG_PIDS+=("$sp_pid")
    SPINE_PIDS+=("$sp_pid")
done
sleep 0.2

# Warm up ARP across Leaf0 <-> Leaf1 <-> Hosts
ip netns exec vxf_h0 ping -c 1 -W 2 10.10.2.2 >/dev/null
ip netns exec vxf_h1 ping -c 1 -W 2 10.10.3.2 >/dev/null
if [[ "$ELEPHANT_MBPS" -gt 0 ]]; then
    ip netns exec vxf_ele0 ping -c 1 -W 2 10.10.11.2 >/dev/null
fi

flush_spine_stats() {
    local s n nic_cnt="${NIC_COUNT:-0}" before current task_deadline
    for ((s = 0; s < NUM_SPINES; s++)); do
        before="$(read_stat_val "$WORK_TMP/spine${s}.stats" stat_seq)"
        [[ "$before" =~ ^[0-9]+$ ]] || return 1
        kill -USR1 "${SPINE_PIDS[s]}" || return 1
        task_deadline=$((SECONDS + 5))
        while :; do
            check_spine_health || return 1
            current="$(read_stat_val "$WORK_TMP/spine${s}.stats" stat_seq)"
            if [[ "$current" =~ ^[0-9]+$ ]] && (( current > before )); then break; fi
            if (( SECONDS >= task_deadline )); then
                echo "ERROR: spine$s did not publish fresh forwarding statistics" >&2
                return 1
            fi
            sleep 0.01
        done
    done
    for ((n = 0; n < nic_cnt; n++)); do
        before="$(read_stat_val "$WORK_TMP/nic${n}.stats" stat_seq)"
        [[ "$before" =~ ^[0-9]+$ ]] || return 1
        kill -USR1 "${NIC_PIDS[n]}" || return 1
        task_deadline=$((SECONDS + 5))
        while :; do
            check_spine_health || return 1
            current="$(read_stat_val "$WORK_TMP/nic${n}.stats" stat_seq)"
            if [[ "$current" =~ ^[0-9]+$ ]] && (( current > before )); then break; fi
            if (( SECONDS >= task_deadline )); then
                echo "ERROR: host shaper nic$n did not publish fresh forwarding statistics" >&2
                return 1
            fi
            sleep 0.01
        done
    done
}

read_stat_val() {
    local file="$1" key="$2"
    awk -v k="$key" '{for(i=1;i<=NF;i++){split($i,a,"="); if(a[1]==k){print a[2]; exit}}}' "$file"
}

check_spine_health() {
    local s n nic_cnt="${NIC_COUNT:-0}"
    for ((s = 0; s < NUM_SPINES; s++)); do
        if ! kill -0 "${SPINE_PIDS[s]}" 2>/dev/null ||
           [[ "$(read_stat_val "$WORK_TMP/spine${s}.stats" valid)" != 1 ]]; then
            echo "ERROR: spine$s exited or reported invalid packet forwarding" >&2
            return 1
        fi
    done
    for ((n = 0; n < nic_cnt; n++)); do
        if ! kill -0 "${NIC_PIDS[n]}" 2>/dev/null ||
           [[ "$(read_stat_val "$WORK_TMP/nic${n}.stats" valid)" != 1 ]]; then
            echo "ERROR: host shaper nic$n exited or reported invalid packet forwarding" >&2
            return 1
        fi
    done
}

monitor_case() {
    # Stop ranks promptly if the switch rejects a frame or records hidden loss.
    # Otherwise collectives could wait for a failed forwarding process forever.
    while check_spine_health; do sleep 0.02; done
    kill "$@" 2>/dev/null || true
    return 1
}

check_spine_health

# Query runtime-visible compute GPUs so ordinals match CUDA/HIP visibility masks and ignore non-compute DRM nodes
detect_gpu_count() {
    local cnt
    cnt="$("$ROOT_DIR/demo_nccl_e2e" --print-gpu-count 2>/dev/null || true)"
    if [[ "$cnt" =~ ^[0-9]+$ ]]; then
        echo "$cnt"
    else
        echo 0
    fi
}

NUM_GPUS="$(detect_gpu_count)"
USE_NO_SGEMM=0
if [[ "$SGEMM_MODE" == "off" ]]; then
    USE_NO_SGEMM=1
elif [[ "$SGEMM_MODE" == "auto" && "$NUM_GPUS" -lt 4 ]]; then
    USE_NO_SGEMM=1
fi

HOT_SPINE=0
ELEPHANT_ACTIVE=0
start_elephant() {
    [[ "$ELEPHANT_MBPS" -le 0 || "$ELEPHANT_ACTIVE" -eq 1 ]] && return 0
    local ele_cpu=$(( TOTAL_CPUS >= 20 ? 10 : (TOTAL_CPUS > 1 ? TOTAL_CPUS - 1 : 0) ))
    local ele_tx_cpu=$(( TOTAL_CPUS >= 20 ? 11 : ele_cpu ))
    local b_before=() s pk max_delta=0
    flush_spine_stats
    for ((s = 0; s < NUM_SPINES; s++)); do
        b_before+=("$(read_stat_val "$WORK_TMP/spine${s}.stats" tot_tx_pkts)")
    done
    taskset -c "$ele_cpu" ip netns exec vxf_ele1 "$ROOT_DIR/build/clos_switch" elephant-rx 10.10.11.2 52001 &
    local rx_pid="$!"
    BG_PIDS+=("$rx_pid")
    sleep 0.05
    taskset -c "$ele_tx_cpu" ip netns exec vxf_ele0 "$ROOT_DIR/build/clos_switch" elephant-tx 10.10.10.2 50021 10.10.11.2 52001 "$ELEPHANT_MBPS" 4096 &
    local tx_pid="$!"
    BG_PIDS+=("$tx_pid")
    ELEPHANT_PIDS=("$rx_pid" "$tx_pid")
    ELEPHANT_ACTIVE=1
    sleep 0.20
    flush_spine_stats
    for ((s = 0; s < NUM_SPINES; s++)); do
        pk=$(( $(read_stat_val "$WORK_TMP/spine${s}.stats" tot_tx_pkts) - b_before[s] ))
        if [[ "$pk" -gt "$max_delta" ]]; then
            max_delta="$pk"
            HOT_SPINE="$s"
        fi
    done
}

TOTAL_NS=$(( ${#ALL_NS[@]} + NIC_COUNT ))
SPRAY_PORTS=$(( USE_RXE == 1 ? 16 : 32 ))
PROFILE_TAG="$( [[ "$BENCH_MODE" -eq 1 ]] && echo "BENCHMARK (iters=${ITERS}, trials=${TRIALS}, clean-control=${CLEAN_CONTROL})" || echo "SMOKE/VALIDATION (iters=${ITERS}, trials=${TRIALS}; pass --bench for N=100 + 3 trials + clean control)" )"
GPU_LAYOUT_DESC="$( [[ "$NUM_GPUS" -ge 4 ]] && echo "1 dedicated GPU/rank across ${NUM_GPUS} GPUs" || echo "4 ranks across $(( NUM_GPUS > 0 ? NUM_GPUS : 1 )) GPU(s)" )"
WORKLOAD_DESC="$( [[ "$USE_NO_SGEMM" -eq 1 ]] && echo "Collective-only CCT (--no-sgemm; avoids multi-rank single-GPU SGEMM contention)" || echo "Overlapped Collective + SGEMM (--with-sgemm)" )"
RXE_DESC="$( [[ "$RXE_SHARED_NETNS" -eq 1 ]] && echo "rdma_rxe vxf_rxe0..3 [shared netns]" || echo "rdma_rxe0 [exclusive netns]" )"
echo "==============================================================================================================================="
echo "Local ${TOTAL_NS}-Namespace 2-Leaf / ${NUM_SPINES}-Spine L3 Clos Fabric (Production -DVXFEC_ENABLE_SIM=0, Zero Synthetic Drops)"
echo "  Profile     : ${PROFILE_TAG}"
echo "  Topology    : [h0,h1] <-> [leaf0 L4-ECMP] <-> [${NUM_SPINES}x spines @ ${SPINE_MBPS} Mbps ($((NUM_SPINES * SPINE_MBPS)) Mbps bisection), MMU=${MMU_KB}KB, WRED=(${ECN_KB}..${ECN_MAX_KB}KB @ ${ECN_PMAX_PCT}%), 1-way=${ONE_WAY_US}us] <-> [leaf1] <-> [h2,h3]"
echo "  Host Links  : ${HOST_SHAPER_KIND} (enforced identically on native RC and vxfec) + pacer cap=${HOST_NIC_MBPS} Mbps"
echo "  GPU / Mode  : ${GPU_LAYOUT_DESC} | ${WORKLOAD_DESC}"
echo "  CPU Pinning : $( [[ "$TOTAL_CPUS" -ge 20 ]] && echo "Ranks 0..3 -> Shared P-core Pool 0..9 | Elephant -> 10..11 | Spines 0..$((NUM_SPINES-1)) -> Dedicated E-cores 12..$((11 + NUM_SPINES))" || echo "Ranks 0..3 -> P-cores 0..7 | Spines 0..$((NUM_SPINES-1)) -> E-cores 8..$((7 + NUM_SPINES))" )"
echo "  Transport   : $( [[ "$USE_RXE" -eq 1 ]] && echo "Kernel Soft-RoCEv2 (${RXE_DESC}, UDP 4791, MTU 4096)" || echo "Routed Clos Ethernet + GPU GDR (run with 'sudo $0 --rxe' for rdma_rxe)" )"
echo "==============================================================================================================================="

run_clos_case() {
    local label="$1"
    local mode="$2"      # native-ib | vxfec-ibv | vxfec-udp
    local codec="$3"     # rc | gbn | sack | auto
    local nports="$4"    # 1..32
    local port_base="$5"

    flush_spine_stats
    local b0=() e0=() d0=() roce0=0 nic_d0=0 n
    for ((s = 0; s < NUM_SPINES; s++)); do
        b0+=("$(read_stat_val "$WORK_TMP/spine${s}.stats" tot_app_tx_bytes)")
        e0+=("$(read_stat_val "$WORK_TMP/spine${s}.stats" tot_app_ecn_marks)")
        d0+=("$(read_stat_val "$WORK_TMP/spine${s}.stats" tot_app_tail_drops)")
        roce0=$(( roce0 + $(read_stat_val "$WORK_TMP/spine${s}.stats" tot_app_roce_pkts) ))
    done
    for ((n = 0; n < NIC_COUNT; n++)); do
        nic_d0=$(( nic_d0 + $(read_stat_val "$WORK_TMP/nic${n}.stats" tot_tail_drops) ))
    done
    local tbf_d0
    tbf_d0="$(read_tbf_drops)" || return 1
    nic_d0=$(( nic_d0 + tbf_d0 ))

    local rcv_err0=0
    for r in 0 1 2 3; do
        local re
        re="$(ip netns exec "vxf_h${r}" awk '/^Udp:/{cnt++; if(cnt==2) print $6}' /proc/net/snmp)"
        rcv_err0=$(( rcv_err0 + ${re:-0} ))
    done

    local gpu_fec_be="auto"
    local vk_mode="1"
    if [[ "$NUM_GPUS" -le 1 ]]; then
        # Avoid 4-process single-GPU KFD/RADV queue preemption against RCCL persistent Ring kernels
        gpu_fec_be="cpu"
        vk_mode="0"
    fi

    local rank_pids=()
    for r in 0 1 2 3; do
        local h_ns="vxf_h${r}"
        local gpu_idx=$(( NUM_GPUS > 0 ? (r % NUM_GPUS) : 0 ))
        local extra_args=(--train-step --clos-fabric --gpu "$gpu_idx" --master "10.10.0.2:${port_base}" --rank "$r" --nranks 4 --ifname eth0 --iters "$ITERS" --label-tag "$label")
        [[ "$USE_NO_SGEMM" -eq 1 ]] && extra_args+=(--no-sgemm)
        local env_vars=(
            VXFEC_NCCL_SO_PATH="$ROOT_DIR/build-nosim/libnccl-vxfec.so"
            NCCL_SOCKET_IFNAME=eth0
            NCCL_MAX_NCHANNELS=2
            VXFEC_NCCL_IFNAMES=eth0
            VXFEC_NCCL_PORTS="$nports"
            VXFEC_NCCL_GPU_BACKEND="$gpu_fec_be"
            VXFEC_NCCL_VULKAN="$vk_mode"
        )
        local rxe_dev
        rxe_dev="$(rxe_dev_for_host "$r")"
        [[ "$HOST_NIC_MBPS" -gt 0 ]] && env_vars+=(VXFEC_NCCL_MAX_RATE_MBPS="$HOST_NIC_MBPS")
        if [[ "$mode" == "native-ib" ]]; then
            extra_args+=(--native-ib --ibv-devs "${rxe_dev}:1")
            env_vars+=(NCCL_IB_HCA="=${rxe_dev}:1" NCCL_IB_ROCE_VERSION_NUM=2 NCCL_IB_TIMEOUT="${NCCL_IB_TIMEOUT:-12}")
        elif [[ "$mode" == "vxfec-ibv" ]]; then
            extra_args+=(--backend ibv --single-codec "$codec" --ibv-devs "${rxe_dev}:1")
            # Keep every IBV_QPT_UC symbol inside one IBV_MTU_4096 RoCEv2 frame (4032 + 48B hdr <= 4096)
            env_vars+=(VXFEC_NCCL_MTU_SYM=4032)
        else
            extra_args+=(--backend udp --single-codec "$codec")
        fi

        local r_cpus="0-$((TOTAL_CPUS - 1))"
        if [[ "$TOTAL_CPUS" -ge 20 ]]; then
            r_cpus="0-9"
        elif [[ "$TOTAL_CPUS" -ge 16 ]]; then
            r_cpus="0-7"
        fi

        if [[ "$r" -eq 0 ]]; then
            taskset -c "$r_cpus" ip netns exec "$h_ns" env "${env_vars[@]}" "$ROOT_DIR/demo_nccl_e2e" "${extra_args[@]}" >"$WORK_TMP/r0.out" 2>"$WORK_TMP/r0.err" &
        else
            taskset -c "$r_cpus" ip netns exec "$h_ns" env "${env_vars[@]}" "$ROOT_DIR/demo_nccl_e2e" "${extra_args[@]}" >/dev/null 2>"$WORK_TMP/r${r}.err" &
        fi
        rank_pids+=("$!")
        BG_PIDS+=("$!")
    done
    monitor_case "${rank_pids[@]}" &
    local monitor_pid=$!
    BG_PIDS+=("$monitor_pid")

    local rc=0
    for pid in "${rank_pids[@]}"; do
        if ! wait "$pid"; then
            rc=1
        fi
    done

    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
    # Forget finished temporary children so cleanup cannot target reused PIDs.
    local -a keep_pids=()
    local bg temporary is_temporary
    for bg in "${BG_PIDS[@]}"; do
        is_temporary=0
        for temporary in "${rank_pids[@]}" "$monitor_pid"; do
            if [[ "$bg" == "$temporary" ]]; then is_temporary=1; break; fi
        done
        if (( ! is_temporary )); then keep_pids+=("$bg"); fi
    done
    BG_PIDS=("${keep_pids[@]}")
    if ! flush_spine_stats; then
        echo "  [FAILED] $label: invalid or unavailable Clos forwarding telemetry" >&2
        cat "$WORK_TMP/r0.err" >&2 || true
        return 1
    fi
    local roce1=0
    for ((s = 0; s < NUM_SPINES; s++)); do
        roce1=$(( roce1 + $(read_stat_val "$WORK_TMP/spine${s}.stats" tot_app_roce_pkts) ))
    done
    local roce_pkts=$(( roce1 - roce0 ))

    if [[ "$mode" == "native-ib" || "$mode" == "vxfec-ibv" ]]; then
        if [[ "$roce_pkts" -le 0 ]]; then
            echo "  [FAILED] $label: expected RoCEv2 (UDP/4791) wire frames on Clos spines, got 0" >&2
            cat "$WORK_TMP/r0.err" >&2 || true
            return 1
        fi
    fi

    local hot_bytes=$(( $(read_stat_val "$WORK_TMP/spine${HOT_SPINE}.stats" tot_app_tx_bytes) - b0[HOT_SPINE] ))
    local hot_mb clean_mb=0 hot_e hot_d clean_e=0 clean_d=0
    hot_mb="$(awk -v x="$hot_bytes" 'BEGIN{printf "%.1f", x/1048576.0}')"
    hot_e=$(( $(read_stat_val "$WORK_TMP/spine${HOT_SPINE}.stats" tot_app_ecn_marks) - e0[HOT_SPINE] ))
    hot_d=$(( $(read_stat_val "$WORK_TMP/spine${HOT_SPINE}.stats" tot_app_tail_drops) - d0[HOT_SPINE] ))

    local clean_bytes_sum=0
    local per_spine_str=""
    for ((s = 0; s < NUM_SPINES; s++)); do
        if [[ "$ELEPHANT_ACTIVE" -eq 1 && "$s" -eq "$HOT_SPINE" ]]; then
            continue
        fi
        local sb1 se1 sd1 db sm
        sb1="$(read_stat_val "$WORK_TMP/spine${s}.stats" tot_app_tx_bytes)"
        se1="$(read_stat_val "$WORK_TMP/spine${s}.stats" tot_app_ecn_marks)"
        sd1="$(read_stat_val "$WORK_TMP/spine${s}.stats" tot_app_tail_drops)"
        db=$(( sb1 - b0[s] ))
        clean_bytes_sum=$(( clean_bytes_sum + db ))
        clean_e=$(( clean_e + (se1 - e0[s]) ))
        clean_d=$(( clean_d + (sd1 - d0[s]) ))
        sm="$(awk -v x="$db" 'BEGIN{printf "%.0f", x/1048576.0}')"
        per_spine_str+=" s${s}=${sm}M"
    done
    clean_mb="$(awk -v x="$clean_bytes_sum" 'BEGIN{printf "%.1f", x/1048576.0}')"

    local rcv_err1=0
    for r in 0 1 2 3; do
        local re
        re="$(ip netns exec "vxf_h${r}" awk '/^Udp:/{cnt++; if(cnt==2) print $6}' /proc/net/snmp)"
        rcv_err1=$(( rcv_err1 + ${re:-0} ))
    done
    local rcv_drops=$(( rcv_err1 - rcv_err0 ))
    local nic_d1=0 tbf_d1
    for ((n = 0; n < NIC_COUNT; n++)); do
        nic_d1=$(( nic_d1 + $(read_stat_val "$WORK_TMP/nic${n}.stats" tot_tail_drops) ))
    done
    tbf_d1="$(read_tbf_drops)" || return 1
    nic_d1=$(( nic_d1 + tbf_d1 ))
    local nic_drops=$(( nic_d1 - nic_d0 ))

    echo ""
    if [[ "$rc" -ne 0 ]]; then
        echo "  [FAILED] $label"
        cat "$WORK_TMP/r0.err" >&2 || true
        return 1
    fi
    grep -E "Solo GPU|Training Collective|---|MoE AllToAll|DP AllReduce" "$WORK_TMP/r0.out"
    local roce_tag=""
    if [[ "$mode" == "native-ib" || "$mode" == "vxfec-ibv" ]]; then
        roce_tag=" | RoCEv2Pkts=${roce_pkts}"
    fi
    if [[ "$ELEPHANT_ACTIVE" -eq 1 ]]; then
        local hit_tag="NO"
        (( hot_bytes >= 131072 )) && hit_tag="YES"
        echo "  [Clos Telemetry] spine${HOT_SPINE}(hot, hit=${hit_tag}): ${hot_mb} MiB, ECN=${hot_e}, TailDrops=${hot_d} | $((NUM_SPINES-1)) clean spines: ${clean_mb} MiB (${per_spine_str# }), ECN=${clean_e}, TailDrops=${clean_d} | HostShaperDrops=${nic_drops} | HostRcvDrops=${rcv_drops}${roce_tag}"
    else
        echo "  [Clos Telemetry] ${NUM_SPINES} clean spines (0 elephant): ${clean_mb} MiB (${per_spine_str# }), ECN=${clean_e}, TailDrops=${clean_d} | HostShaperDrops=${nic_drops} | HostRcvDrops=${rcv_drops}${roce_tag}"
    fi
}

run_transport_matrix() {
    local prefix="$1"
    local base_port="$2"
    if [[ "$USE_RXE" -eq 1 ]]; then
        run_clos_case "${prefix}Stock NCCL_IB RC"           native-ib rc   1              "$((base_port + 0))"
        run_clos_case "${prefix}1-QP RoCE SACK"             vxfec-ibv sack 1              "$((base_port + 10))"
        run_clos_case "${prefix}${SPRAY_PORTS}-QP vxfec UC" vxfec-ibv auto "$SPRAY_PORTS" "$((base_port + 20))"
    else
        run_clos_case "${prefix}1-Flow GBN"                 vxfec-udp gbn  1              "$((base_port + 0))"
        run_clos_case "${prefix}1-Flow SACK"                vxfec-udp sack 1              "$((base_port + 10))"
        run_clos_case "${prefix}${SPRAY_PORTS}-Flow SACK"   vxfec-udp sack "$SPRAY_PORTS" "$((base_port + 20))"
        run_clos_case "${prefix}${SPRAY_PORTS}-Flow vxfec"  vxfec-udp auto "$SPRAY_PORTS" "$((base_port + 30))"
    fi
}

NEXT_PORT_BASE=29610
if [[ "$CLEAN_CONTROL" -eq 1 && "$ELEPHANT_MBPS" -gt 0 ]]; then
    echo ""
    echo ">>> Phase 1: Clean Fabric Control (0 Mbps cross-traffic across all ${NUM_SPINES} spines)"
    run_transport_matrix "Clean " "$NEXT_PORT_BASE"
    NEXT_PORT_BASE=$(( NEXT_PORT_BASE + 100 ))
fi

if [[ "$ELEPHANT_MBPS" -gt 0 ]]; then
    start_elephant
    echo ""
    echo ">>> Elephant Cross-Traffic Active: ${ELEPHANT_MBPS} Mbps (ele0:50021 -> ele1:52001) hashed onto spine${HOT_SPINE} ($((NUM_SPINES - 1))/${NUM_SPINES} spines clean)"
fi

for ((t = 1; t <= TRIALS; t++)); do
    trial_prefix=""
    if [[ "$TRIALS" -gt 1 ]]; then
        echo ""
        echo ">>> Placement Trial ${t}/${TRIALS}"
        trial_prefix="[T${t}] "
    fi
    run_transport_matrix "$trial_prefix" "$NEXT_PORT_BASE"
    NEXT_PORT_BASE=$(( NEXT_PORT_BASE + 100 ))
done

echo ""
echo "==============================================================================================================================="
echo "  PASS: All 4-Host ${NUM_SPINES}-Spine Clos ECMP collectives verified 100% bit-exact with -DVXFEC_ENABLE_SIM=0 (0 synthetic drops)."
echo "==============================================================================================================================="
