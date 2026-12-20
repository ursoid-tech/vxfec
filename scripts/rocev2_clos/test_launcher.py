"""Exercise Clos setup and cleanup without changing host networking."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class RdmaRestoreTest(unittest.TestCase):
    def setup_section(self, output, exclusive_busy=False):
        preamble = '''set -eu
ORIG_RDMA_MODE=""
RXE_SHARED_NETNS=0
modprobe() { :; }
rdma() {
    if [[ "$*" == 'system show' ]]; then
        printf '%s\\n' "$RDMA_TEST_OUTPUT"
    elif [[ "$*" == 'system set netns exclusive' && "${RDMA_TEST_BUSY:-0}" == '1' ]]; then
        echo 'error: Device or resource busy' >&2
        return 16
    else
        printf 'changed %s\\n' "$*"
    fi
}
'''
        return subprocess.run(['bash', '-c', preamble + launcher_functions('rxe_dev_for_host', 'enable_rxe') +
                               '\nenable_rxe\nprintf "saved=%s shared=%s dev2=%s\\n" "$ORIG_RDMA_MODE" "$RXE_SHARED_NETNS" "$(rxe_dev_for_host 2)"'],
                              env={'PATH': '/usr/bin:/bin', 'RDMA_TEST_OUTPUT': output,
                                   'RDMA_TEST_BUSY': '1' if exclusive_busy else '0'},
                              text=True, capture_output=True)

    def test_mode_is_independent_of_following_properties(self):
        for mode in ('shared', 'exclusive'):
            for suffix in ('', ' privileged-qkey off monitor on copy-on-fork on'):
                result = self.setup_section('netns ' + mode + suffix)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('saved=' + ('shared' if mode == 'shared' else '') + ' shared=0 dev2=rxe0\n', result.stdout)
                self.assertEqual('changed system set netns exclusive' in result.stdout, mode == 'shared')

    def test_shared_busy_falls_back_to_per_host_rxe_names(self):
        result = self.setup_section('netns shared privileged-qkey off monitor on copy-on-fork on', exclusive_busy=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout, r'saved= shared=1 dev2=vxf_rxe[0-9]+_2\n')

    def test_shared_rxe_preserves_preexisting_device_on_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            script = '''set -eu
WORK_TMP="$(mktemp -d)"
ORIG_RDMA_MODE=""
RXE_SHARED_NETNS=1
RXE_RUN_ID=99
USE_RXE=1
HOST_NIC_MBPS=0
BG_PIDS=()
created_namespaces=()
created_rxe_devs=()
printf 'vxf_rxe99_1\\n' > "$1/existing.devs"
disable_link_offloads() { :; }
sysctl() { :; }
ip() {
    if [[ "$1 $2" == 'netns exec' ]]; then
        shift 3
        "$@"
    fi
}
rdma() {
    if [[ "$1 $2" == 'link add' ]]; then
        if grep -qx "$3" "''' + directory + '''/existing.devs" 2>/dev/null; then
            echo "error: File exists" >&2
            return 17
        fi
        printf '%s\\n' "$3" >> "''' + directory + '''/existing.devs"
    elif [[ "$1 $2" == 'link del' ]]; then
        printf 'del:%s\\n' "$3" >> "''' + directory + '''/deleted.log"
    fi
}
''' + launcher_functions('rxe_dev_for_host', 'cleanup', 'wire_host') + '''
trap cleanup EXIT
wire_host 0 vxf_leaf0 0
wire_host 1 vxf_leaf0 1
'''
            res = subprocess.run(['bash', '-c', script, 'rxe-preserve-test', directory], capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            deleted = (Path(directory) / 'deleted.log').read_text() if (Path(directory) / 'deleted.log').exists() else ''
            self.assertIn('del:vxf_rxe99_0\n', deleted)
            self.assertNotIn('del:vxf_rxe99_1\n', deleted)

    def test_unknown_format_stops_before_mutating_mode(self):
        result = self.setup_section('copy-on-fork on')
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('changed', result.stdout)



def launcher_functions(*names):
    import re
    source = Path(__file__).with_name('run_rocev2_clos.sh').read_text()
    return '\n'.join(re.search(r'^' + name + r'\(\) \{.*?^\}', source, re.M | re.S).group() for name in names)


class NamespaceOwnershipTest(unittest.TestCase):
    def test_failed_setup_preserves_other_namespaces(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = '''set -eu
cd "$1"
WORK_TMP="$(mktemp -d)"
ORIG_RDMA_MODE=""
BG_PIDS=()
ALL_NS=(first second third)
created_namespaces=()
ip() {
    case "$1 $2" in
        'netns add') mkdir "$3" ;;
        'netns del') rmdir "$3" ;;
        '-n first') return 0 ;;
        *) return 1 ;;
    esac
}
''' + launcher_functions('cleanup', 'create_namespaces') + '''
trap cleanup EXIT
create_namespaces
'''
            for occupied in ('first', 'second', 'third'):
                with self.subTest(occupied=occupied):
                    (root / occupied).mkdir()
                    result = subprocess.run(['bash', '-c', script, 'namespace-test', directory], capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(list(root.iterdir()), [root / occupied])
                    (root / occupied).rmdir()


class OffloadConfigurationTest(unittest.TestCase):
    def invoke(self, features, command_status=0):
        prefix = '''set -eu
ip() {
    shift 3
    if [[ "$1 $2" == 'ethtool -K' ]]; then return "$CLOS_TEST_SET_STATUS"; fi
    [[ "$1 $2" == 'ethtool -k' ]]
    printf '%s\\n' "$CLOS_TEST_FEATURES"
}
'''
        return subprocess.run(['bash', '-c', prefix + launcher_functions('disable_link_offloads') + '\ndisable_link_offloads test eth0'],
                              env={'PATH': '/usr/bin:/bin', 'CLOS_TEST_FEATURES': features, 'CLOS_TEST_SET_STATUS': str(command_status)},
                              capture_output=True, text=True)

    def test_verified_off_features_allow_unsupported_optional_settings(self):
        fields = ('tcp-segmentation-offload', 'generic-segmentation-offload', 'generic-receive-offload',
                  'tx-udp-segmentation', 'rx-udp-gro-forwarding')
        features = '\n'.join(key + ': off [fixed]' for key in fields)
        self.assertEqual(self.invoke(features, 1).returncode, 0)
        for key in fields:
            with self.subTest(key=key):
                self.assertNotEqual(self.invoke(features.replace(key + ': off', key + ': on')).returncode, 0)

    def test_missing_core_feature_fails_verification(self):
        features = 'tcp-segmentation-offload: off\ngeneric-receive-offload: off\n'
        self.assertNotEqual(self.invoke(features).returncode, 0)


class ForwardingHealthTest(unittest.TestCase):
    def test_invalid_switch_stops_waiting_ranks(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            script = '''set -eu
WORK_TMP="$1"
sleep 10 & spine=$!
sleep 10 & rank=$!
trap 'kill "$spine" "$rank" 2>/dev/null || true; wait 2>/dev/null || true' EXIT
NUM_SPINES=1
SPINE_PIDS=("$spine")
NIC_COUNT=0
NIC_PIDS=()
printf 'stat_seq=1 valid=0\n' > "$WORK_TMP/spine0.stats"
''' + launcher_functions('read_stat_val', 'check_spine_health', 'monitor_case') + '''
if monitor_case "$rank"; then exit 2; fi
if wait "$rank"; then exit 3; fi
'''
            result = subprocess.run(['bash', '-c', script, 'health-test', directory], capture_output=True, text=True, timeout=3)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('invalid packet forwarding', result.stderr)

    def test_invalid_host_shaper_stops_waiting_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            script = '''set -eu
WORK_TMP="$1"
sleep 10 & spine=$!
sleep 10 & nic=$!
sleep 10 & rank=$!
trap 'kill "$spine" "$nic" "$rank" 2>/dev/null || true; wait 2>/dev/null || true' EXIT
NUM_SPINES=1
SPINE_PIDS=("$spine")
NIC_COUNT=1
NIC_PIDS=("$nic")
printf 'stat_seq=1 valid=1\n' > "$WORK_TMP/spine0.stats"
printf 'stat_seq=1 valid=0\n' > "$WORK_TMP/nic0.stats"
''' + launcher_functions('read_stat_val', 'check_spine_health', 'monitor_case') + '''
if monitor_case "$rank"; then exit 2; fi
if wait "$rank"; then exit 3; fi
'''
            result = subprocess.run(['bash', '-c', script, 'nic-health-test', directory], capture_output=True, text=True, timeout=3)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('host shaper nic0 exited or reported invalid packet forwarding', result.stderr)

    def test_snapshot_waits_for_fresh_valid_statistics(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            script = '''set -eu
WORK_TMP="$1"
printf 'stat_seq=1 valid=1\n' > "$WORK_TMP/spine0.stats"
printf 'stat_seq=4 valid=1\n' > "$WORK_TMP/nic0.stats"
(
    trap 'printf "stat_seq=2 valid=1\\n" > "$WORK_TMP/next"; mv "$WORK_TMP/next" "$WORK_TMP/spine0.stats"' USR1
    touch "$WORK_TMP/ready"
    while :; do sleep 0.01; done
) & spine=$!
(
    trap 'printf "stat_seq=5 valid=1\\n" > "$WORK_TMP/next_nic"; mv "$WORK_TMP/next_nic" "$WORK_TMP/nic0.stats"' USR1
    touch "$WORK_TMP/nic_ready"
    while :; do sleep 0.01; done
) & nic=$!
trap 'kill "$spine" "$nic" 2>/dev/null || true; wait 2>/dev/null || true' EXIT
NUM_SPINES=1
SPINE_PIDS=("$spine")
NIC_COUNT=1
NIC_PIDS=("$nic")
while [[ ! -f "$WORK_TMP/ready" || ! -f "$WORK_TMP/nic_ready" ]]; do sleep 0.005; done
''' + launcher_functions('read_stat_val', 'check_spine_health', 'flush_spine_stats') + '''
flush_spine_stats
[[ $(read_stat_val "$WORK_TMP/spine0.stats" stat_seq) == 2 ]]
[[ $(read_stat_val "$WORK_TMP/nic0.stats" stat_seq) == 5 ]]
'''
            result = subprocess.run(['bash', '-c', script, 'snapshot-test', directory], capture_output=True, text=True, timeout=8)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_elephant_uses_dedicated_leaf_namespaces(self):
        with tempfile.TemporaryDirectory() as directory:
            script = '''set -eu
WORK_TMP="$1"
ROOT_DIR="$1"
ELEPHANT_MBPS=1040
ELEPHANT_ACTIVE=0
TOTAL_CPUS=20
NUM_SPINES=2
BG_PIDS=()
ELEPHANT_PIDS=()
HOT_SPINE=0
seq_cnt=0
flush_spine_stats() {
    seq_cnt=$((seq_cnt + 1))
    printf 'tot_tx_pkts=0\n' > "$WORK_TMP/spine0.stats"
    printf 'tot_tx_pkts=%d\n' "$((seq_cnt == 2 ? 42 : 0))" > "$WORK_TMP/spine1.stats"
}
taskset() { shift 2; "$@"; }
ip() {
    printf '%s\n' "$*" >> "$WORK_TMP/invocations.log"
    sleep 1
}
''' + launcher_functions('read_stat_val', 'start_elephant') + '''
trap 'for p in "${BG_PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true' EXIT
start_elephant
printf 'hot=%s\n' "$HOT_SPINE"
'''
            result = subprocess.run(['bash', '-c', script, 'elephant-test', directory], capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('hot=1\n', result.stdout)
            invocations = (Path(directory) / 'invocations.log').read_text()
            self.assertIn('netns exec vxf_ele1', invocations)
            self.assertIn('netns exec vxf_ele0', invocations)
            self.assertNotIn('vxf_h0', invocations)
            self.assertNotIn('vxf_h2', invocations)


class GpuCountTest(unittest.TestCase):
    def test_detect_gpu_count_queries_runtime_visible_devices(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            demo = root / 'demo_nccl_e2e'
            demo.write_text('#!/usr/bin/env bash\n'
                            '[[ "$*" == "--print-gpu-count" ]] || exit 2\n'
                            'printf "%s\\n" "$MOCK_GPU_OUT"\n'
                            'exit "${MOCK_GPU_STATUS:-0}"\n')
            demo.chmod(0o755)
            script = 'set -eu\nROOT_DIR="$1"\n' + launcher_functions('detect_gpu_count') + '\ndetect_gpu_count\n'
            for mock_out, status, expected in (('1', '0', '1'), ('3', '0', '3'), ('0', '0', '0'), ('error', '1', '0')):
                res = subprocess.run(['bash', '-c', script, 'gpu-test', directory],
                                     env={'PATH': '/usr/bin:/bin', 'MOCK_GPU_OUT': mock_out, 'MOCK_GPU_STATUS': status},
                                     capture_output=True, text=True, timeout=3)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertEqual(res.stdout.strip(), expected)


class HostTbfFallbackTest(unittest.TestCase):
    def run_shell(self, script, path='/usr/bin:/bin', **env):
        return subprocess.run(['/bin/bash', '--noprofile', '--norc', '-c', 'set -euo pipefail\n' + script],
                              env={'PATH': path, **env}, capture_output=True, text=True, timeout=3)

    def test_tc_install_and_missing_tc(self):
        functions = launcher_functions('install_tbf_qdisc')
        result = self.run_shell(functions + '''
tc() { :; }
ip() { printf '%s\\n' "$*"; }
install_tbf_qdisc vxf_h0 eth0 1200
''')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('netns exec vxf_h0 tc qdisc replace dev eth0 root tbf rate 1200mbit burst 32kb limit 4mb', result.stdout)
        result = self.run_shell(functions + '''
ip() { echo unexpected; }
install_tbf_qdisc vxf_h0 eth0 1200
''', path='/nonexistent')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, '')

    def test_wire_host_tc_and_fallback_for_udp_and_rxe(self):
        script = '''
HOST_NIC_MBPS=1200
RXE_SHARED_NETNS=0
ROOT_DIR=/mock
WORK_TMP=/mock
NIC_COUNT=0
BG_PIDS=() NIC_PIDS=() TBF_LINKS=() created_namespaces=() created_rxe_devs=()
disable_link_offloads() { :; }
if [[ "$FAILURE" != missing ]]; then tc() { :; }; fi
ip() {
    printf 'ip:%s\\n' "$*"
    if [[ "$1 $2" == 'netns exec' && "$4" == tc ]]; then
        [[ "$FAILURE" != second || "$3" != vxf_leaf0 ]]
    fi
}
''' + launcher_functions('install_tbf_qdisc', 'wire_host', 'rxe_dev_for_host') + '''
wire_host 0 vxf_leaf0 0
wait
printf 'links=%s nic=%s devs=%s kind=%s\\n' "${#TBF_LINKS[@]}" "$NIC_COUNT" "${#created_rxe_devs[@]}" "$HOST_SHAPER_KIND"
'''
        for use_rxe in (0, 1):
            for failure in ('none', 'missing', 'second'):
                with self.subTest(use_rxe=use_rxe, failure=failure):
                    result = self.run_shell(script, path='/nonexistent', USE_RXE=str(use_rxe), FAILURE=failure)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('devs=' + str(use_rxe), result.stdout)
                    if failure == 'none':
                        self.assertIn('links=2 nic=0', result.stdout)
                        self.assertIn('kind=kernel sch_tbf', result.stdout)
                    else:
                        self.assertIn('links=0 nic=1', result.stdout)
                        self.assertIn('ip:-n vxf_h0 link del eth0', result.stdout)
                        self.assertIn('/mock/build/clos_switch switch n0_h n0_l', result.stdout)
                        self.assertIn('kind=L2 wire shaper', result.stdout)
                    if use_rxe:
                        self.assertIn('rdma link add rxe0 type rxe netdev eth0', result.stdout)

    def test_read_tbf_drops_aggregation_and_errors(self):
        script = '''
TBF_LINKS=(vxf_h0:eth0 vxf_leaf0:l_h0)
ip() {
    if [[ "$3" == vxf_h0 ]]; then
        printf 'qdisc %s 8001: root\\n Sent 100 bytes 2 pkt (dropped %s, overlimits 3 requeues 0)\\n' "$KIND" "$DROPS"
        return "$STATUS"
    fi
    printf 'qdisc tbf 8002: root\\n Sent 200 bytes 4 pkt (dropped 11, overlimits 1 requeues 0)\\n'
}
''' + launcher_functions('read_tbf_drops') + '\nread_tbf_drops\n'
        for kind, drops, status, expected in (
                ('tbf', '7', 0, '18'), ('tbf', '010', 0, '21'),
                ('tbf', '7oops', 0, 'invalid'), ('tbf', '', 0, 'invalid'),
                ('tbf', '7', 1, 'failed to read'), ('noqueue', '0', 0, 'invalid')):
            with self.subTest(kind=kind, drops=drops, status=status):
                result = self.run_shell(script, KIND=kind, DROPS=drops, STATUS=str(status))
                if expected.isdigit():
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), expected)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(expected + ' kernel sch_tbf drop counter', result.stderr)

    def test_no_kernel_links_need_no_tc(self):
        result = self.run_shell('TBF_LINKS=()\n' + launcher_functions('read_tbf_drops') + '\nread_tbf_drops', path='/nonexistent')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), '0')


if __name__ == '__main__': unittest.main()
