"""Exercise Clos setup and cleanup without changing host networking."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class RdmaRestoreTest(unittest.TestCase):
    def setup_section(self, output):
        preamble = '''set -eu
ORIG_RDMA_MODE=""
modprobe() { :; }
rdma() {
    if [[ "$*" == 'system show' ]]; then printf '%s\\n' "$1_OUTPUT"; else printf 'changed %s\\n' "$*"; fi
}
'''.replace('"$1_OUTPUT"', '"$RDMA_TEST_OUTPUT"')
        return subprocess.run(['bash', '-c', preamble + launcher_functions('enable_rxe') + '\nenable_rxe\nprintf "saved=%s\\n" "$ORIG_RDMA_MODE"'],
                              env={'PATH': '/usr/bin:/bin', 'RDMA_TEST_OUTPUT': output}, text=True, capture_output=True)

    def test_mode_is_independent_of_following_properties(self):
        for mode in ('shared', 'exclusive'):
            for suffix in ('', ' privileged-qkey off monitor on copy-on-fork on'):
                result = self.setup_section('netns ' + mode + suffix)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('saved=' + ('shared' if mode == 'shared' else '') + '\n', result.stdout)
                self.assertEqual('changed system set netns exclusive' in result.stdout, mode == 'shared')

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


if __name__ == '__main__': unittest.main()
