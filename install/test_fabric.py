# SPDX-License-Identifier: AGPL-3.0-only
"""CPU tests for peer selection and preflight without touching a real host."""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('fabric', ROOT/'fabric.py')
fabric = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fabric)
spec = importlib.util.spec_from_file_location('test_fabric_topology', ROOT/'tests/test_fabric_topology.py')
topology_fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(topology_fixtures)
RING = topology_fixtures.RING  # the bench's four-Spark ring
LEFT = 'left0 nic0 192.0.2.1/24\nleft1 nic1 198.51.100.1/24'
RIGHT = 'right7 net7 192.0.2.2/24\nright8 net8 198.51.100.2/24'


class Fabric(unittest.TestCase):
    def test_independent_names_and_ports(self):
        self.assertEqual(fabric.resolve(LEFT, RIGHT, 'left1', 'right8'),
                         ['left1', 'nic1', '198.51.100.1', 'right8', 'net8', '198.51.100.2'])
        self.assertEqual(fabric.resolve(LEFT, RIGHT, liface='nic1', riface='net8')[0], 'left1')

    def test_ambiguous_no_match_and_backchannel(self):
        for left, right, message in [(LEFT, RIGHT, 'ambiguous'),
                                    ('x n 203.0.113.1/24', RIGHT, 'no matching'),
                                    ('x n 192.0.2.1/24\ny m 192.0.2.3/24', RIGHT, 'ambiguous')]:
            with self.assertRaisesRegex(ValueError, message):
                fabric.resolve(left, right)
        self.assertEqual(fabric.resolve(LEFT, 'right8 net8 198.51.100.2/24')[0], 'left1')

    def test_ordered_rails_are_exact_and_each_reaches_peer(self):
        self.assertEqual(fabric.resolve(LEFT, RIGHT, 'left1,left0', 'right8,right7')[0], 'left1,left0')
        with self.assertRaisesRegex(ValueError, 'same number'):
            fabric.resolve(LEFT, RIGHT, 'left1,left0', 'right8')
        with self.assertRaisesRegex(ValueError, 'rail 2'):
            fabric.resolve(LEFT+'\nback b 203.0.113.1/24', RIGHT, 'left1,back', 'right8,right7')

    def test_invalid_and_missing_overrides(self):
        for bad in ['missing', 'left0,', 'left0,left0', 'left0;true', 'left0:1', ' left0']:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                fabric.resolve(LEFT, RIGHT, bad, 'right7')
        with self.assertRaises(ValueError):
            fabric.resolve(LEFT, RIGHT, 'left0', 'right7', 'nic1')
        with self.assertRaisesRegex(ValueError, 'LEADER_ADDRESS'):
            fabric.resolve(LEFT, RIGHT, 'left0', 'right7', leader_address='198.51.100.1')

    def test_extra_addresses_do_not_get_silently_ignored(self):
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            fabric.resolve(LEFT+'\nleft0 nic0 192.0.2.3/24', RIGHT, 'left0', 'right7')

    def test_same_cable_dual_rail_spark_pair_auto_discovers_both_rails(self):
        # GB10 ConnectX-7 dual PCIe-domain cable: two RDMA devices on the same
        # PCI bus:dev.fn slot on both Sparks auto-pair in subnet order.
        spark0 = ('roceP2p1s0f0 enP2p1s0f0np0 10.100.193.2/24 01:00.0\n'
                  'rocep1s0f0 enp1s0f0np0 10.100.192.2/24 01:00.0')
        spark1 = ('rocep1s0f0 enp1s0f0np0 10.100.192.1/24 01:00.0\n'
                  'roceP2p1s0f0 enP2p1s0f0np0 10.100.193.1/24 01:00.0')
        self.assertEqual(
            fabric.resolve(spark0, spark1),
            ['rocep1s0f0,roceP2p1s0f0', 'enp1s0f0np0', '10.100.192.2',
             'rocep1s0f0,roceP2p1s0f0', 'enp1s0f0np0', '10.100.192.1'])
        # Two distinct physical cables (different PCI slots) remain ambiguous.
        two_cables_0 = ('rocep1s0f0 enp1s0f0np0 10.100.192.2/24 01:00.0\n'
                        'rocep1s0f1 enp1s0f1np1 10.100.196.2/24 01:00.1')
        two_cables_1 = ('rocep1s0f0 enp1s0f0np0 10.100.192.1/24 01:00.0\n'
                        'rocep1s0f1 enp1s0f1np1 10.100.196.1/24 01:00.1')
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            fabric.resolve(two_cables_0, two_cables_1)

    def test_top_level_failure_precedes_docker_and_model_directories(self):
        # Override only inventory acquisition; run the real start.sh control flow.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = (ROOT/'start.sh').read_text()
            start = text.index('fabric_ports() {')
            end = text.index('\npick_fabric()', start)
            text = text[:start]+"fabric_ports() { printf '%s\\n' 'a eth0 192.0.2.1/24'; }\n"+text[end:]
            (root/'start.sh').write_text(text)
            shutil.copy(ROOT/'fabric.py', root/'fabric.py')
            shutil.copytree(ROOT/'install', root/'install')
            bindir = root/'bin'; bindir.mkdir()
            for name, body in [('ssh', "echo 'b eth1 198.51.100.2/24'"),
                               ('docker', f'touch {root}/DOCKER_CALLED')]:
                p=bindir/name;p.write_text('#!/bin/sh\n'+body+'\n');p.chmod(0o755)
            env = dict(os.environ, PATH=f'{bindir}:{os.environ["PATH"]}', WORKER='test-peer',
                       MODEL_ROOT=str(root/'models'), IMAGE='test-image')
            for key in list(env):
                if 'FABRIC' in key or key == 'LEADER_ADDRESS': env.pop(key)
            for command in ['up', 'fabric']:
                result=subprocess.run(['bash',str(root/'start.sh'),command],env=env,capture_output=True,text=True)
                self.assertNotEqual(result.returncode,0)
                self.assertIn('no matching',result.stderr)
                self.assertFalse((root/'DOCKER_CALLED').exists())
                self.assertFalse((root/'models').exists())

    def test_top_level_independent_overrides_take_precedence_over_shared_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = (ROOT/'start.sh').read_text()
            start = text.index('fabric_ports() {')
            end = text.index('\npick_fabric()', start)
            text = text[:start]+"fabric_ports() { printf '%s\\n' 'left0 nic0 192.0.2.1/24' 'left1 nic1 198.51.100.1/24'; }\n"+text[end:]
            (root/'start.sh').write_text(text)
            shutil.copy(ROOT/'fabric.py', root/'fabric.py')
            shutil.copytree(ROOT/'install', root/'install')
            bindir = root/'bin'; bindir.mkdir()
            ssh = bindir/'ssh'
            ssh.write_text("#!/bin/sh\nprintf '%s\\n' 'right7 net7 192.0.2.2/24' 'right8 net8 198.51.100.2/24'\n")
            ssh.chmod(0o755)
            env = dict(os.environ, PATH=f'{bindir}:{os.environ["PATH"]}', WORKER='test-peer',
                       MODEL_ROOT=str(root/'models'), FABRIC_HCA='invalid-shared', FABRIC_INTERFACE='invalid-shared',
                       LEADER_FABRIC_HCA='left1', WORKER_FABRIC_HCA='right8',
                       LEADER_FABRIC_INTERFACE='nic1', WORKER_FABRIC_INTERFACE='net8')
            env.pop('LEADER_ADDRESS', None)
            result = subprocess.run(['bash', str(root/'start.sh'), 'fabric'], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('left1 (nic1, 198.51.100.1)', result.stdout)
            self.assertIn('right8 (net8, 198.51.100.2)', result.stdout)
            self.assertFalse((root/'models').exists())

    def test_low_level_invalid_selection_never_calls_docker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bindir=root/'bin';bindir.mkdir()
            docker=bindir/'docker';docker.write_text(f'#!/bin/sh\ntouch {root}/DOCKER_CALLED\n');docker.chmod(0o755)
            sysfs=root/'sysfs'
            (sysfs/'dev0/device/net/net0').mkdir(parents=True)
            (sysfs/'dev0/ports/1').mkdir(parents=True)
            (sysfs/'dev0/ports/1/state').write_text('1: DOWN')
            env=dict(os.environ,PATH=f'{bindir}:{os.environ["PATH"]}',FABRIC_SYSFS=str(sysfs))
            result=subprocess.run(['bash',str(ROOT/'install/start-node.sh'),'--rank','0','--leader-address','192.0.2.1',
                 '--model-root',str(root),'--image','test','--fabric-hca','dev0','--fabric-interface','net0'],
                 env=env,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('missing or down',result.stderr)
            self.assertFalse((root/'DOCKER_CALLED').exists())


class CheckpointOverride(unittest.TestCase):
    """start.sh up with a fake inventory, transport, Docker and converter, keeping
    .env parsing, the convert decision and both real start-node.sh calls."""

    def run_start(self, env_text, repo, smoke_response=None, inventories=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT/'install', root/'install')
            shutil.copy(ROOT/'fabric.py', root/'fabric.py')
            text = (ROOT/'start.sh').read_text()
            start = text.index('fabric_ports() {')
            end = text.index('\npick_fabric()', start)
            text = text[:start]+'fabric_ports() { cat "$INVENTORY/here"; }\n'+text[end:]
            text = text.replace('case ${1:-up} in', 'build() { :; }\ndownload() { :; }\ncase ${1:-up} in')
            (root/'start.sh').write_text(text)
            # The converter writes the overlay's marker and says where it ran.
            (root/'install/convert.sh').write_text('#!/bin/bash\necho "convert $*" >> "$DOCKER_CALLS"\n'
                                                   'mkdir -p "$1/atlas-overlay" && touch "$1/atlas-overlay/sparkglm-verified.json"\n')
            (root/'.env').write_text(env_text)
            # A Hugging Face cache holding every pinned snapshot and the .env override.
            models = root/'models'
            pins = re.findall(r'([\w.-]+/[\w.-]+)@([0-9a-f]{40})', text)
            override = dict(re.findall(r'^CHECKPOINT_(REPO|REVISION)=(\S+)$', env_text, re.M))
            if len(override) == 2:
                pins.append((override['REPO'], override['REVISION']))
            for name, revision in pins:
                snapshot = models/f"models--{name.replace('/', '--')}"/'snapshots'/revision
                snapshot.mkdir(parents=True, exist_ok=True)
                (snapshot/'config.json').write_text('{}')
            # Each host's port inventory, keyed by its ssh destination; 'peer' answers the rest.
            inventories = inventories or {'here': 'left nic0 192.0.2.1/24', 'peer': 'right nic1 192.0.2.2/24'}
            (root/'inventory').mkdir()
            for host, text in inventories.items():
                (root/'inventory'/host).write_text(text+'\n')
            sysfs = root/'sysfs'
            for dev, nic in {tuple(line.split()[:2]) for text in inventories.values() for line in text.splitlines()}:
                (sysfs/dev/'device/net'/nic).mkdir(parents=True)
                (sysfs/dev/'ports/1').mkdir(parents=True)
                (sysfs/dev/'ports/1/state').write_text('4: ACTIVE')
            bindir = root/'bin'; bindir.mkdir()
            scripts = {
                # This fixture models a prepared host; clock-cap behavior has
                # its own tests in tests/test_clock_cap.py.
                'systemctl': '#!/bin/sh\nexit 0\n',
                'ssh': '#!/bin/bash\nhost=$3; shift 3\nif [[ "$*" == "bash -s" ]]; then cat >/dev/null; '
                       'cat "$INVENTORY/$host" 2>/dev/null || cat "$INVENTORY/peer"; '
                       # Like ssh, it reads all of stdin even when the command does not.
                       'else bash -c "$*"; status=$?; cat >/dev/null; exit $status; fi\n',
                'docker': '#!/bin/bash\nprintf "%s\\n" "$*" >> "$DOCKER_CALLS"\n',
                # Every socket address answers but those .env lists in UNREACHABLE.
                'ping': '#!/bin/bash\n[[ " ${UNREACHABLE:-} " != *" ${*: -1} "* ]]\n',
                # Never this machine's routing table: only those .env lists in ROUTED exist, and adds
                # succeed but those to an address .env lists in UNADDABLE.
                'sudo': '#!/bin/bash\n[[ $1 == -n ]] && shift\nexec "$@"\n',
                'ip': '#!/bin/bash\nif [[ "$*" == "-4 route show "* ]]; then '
                      '[[ " ${ROUTED:-} " != *" ${4%/32} "* ]] || echo "$4 via test"; '
                      'elif [[ $1 != route || $2 != add || " ${UNADDABLE:-} " == *" ${3%/32} "* ]]; then exit 1; fi\n',
                'curl': '#!/bin/sh\nprintf \'%s\\n\' \"$SMOKE_RESPONSE\"\n'}
            for name, body in scripts.items():
                path = bindir/name; path.write_text(body); path.chmod(0o755)
            env = {k: v for k, v in os.environ.items() if 'FABRIC' not in k and k != 'LEADER_ADDRESS'}
            env.update(PATH=f'{bindir}:{os.environ["PATH"]}', MODEL_ROOT=str(models), IMAGE='test-image',
                       FABRIC_SYSFS=str(sysfs), HOME=str(root), DOCKER_CALLS=str(root/'docker.log'),
                       INVENTORY=str(root/'inventory'),
                       SMOKE_RESPONSE=(smoke_response if isinstance(smoke_response, str) else
                           json.dumps(smoke_response if smoke_response is not None else {
                               'choices': [{'message': {'content': '391'}, 'finish_reason': 'stop'}]})))
            result = subprocess.run(['bash', str(root/'start.sh')], env=env, capture_output=True, text=True,
                                    stdin=subprocess.DEVNULL)
            log = root/'docker.log'
            lines = log.read_text().splitlines() if log.exists() else []
            return result, [l for l in lines if l.startswith('run ')], [l for l in lines if l.startswith('convert ')]

    def test_ready_requires_correct_normally_completed_inference(self):
        for content, finish, accepted in [('391', 'stop', True), ('392', 'stop', False),
                                          ('391', 'length', False), (None, 'stop', False)]:
            with self.subTest(content=content, finish=finish):
                response = {'choices': [{'message': {'content': content}, 'finish_reason': finish}]}
                result, calls, _ = self.run_start('WORKER=test-peer\n',
                    'nvidia/GLM-5.3-Flash-FP4-Local', response)
                self.assertEqual(len(calls), 2)
                self.assertEqual(result.returncode == 0, accepted, result.stderr)
                self.assertEqual('ready: ' in result.stdout, accepted, result.stdout)
                if not accepted:
                    self.assertIn('smoke failed:', result.stderr)

    def test_malformed_smoke_response_never_reports_ready(self):
        for response in ('{"choices":', {}, {'choices': []},
                         {'choices': [{'message': None, 'finish_reason': 'stop'}]}):
            with self.subTest(response=response):
                result, calls, _ = self.run_start('WORKER=test-peer\n',
                    'nvidia/GLM-5.3-Flash-FP4-Local', response)
                self.assertEqual(len(calls), 2)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn('ready: ', result.stdout)
                self.assertIn('smoke failed: invalid completion response', result.stderr)

    def test_fp4local_is_served_as_published(self):
        result, calls, converts = self.run_start('WORKER=you@worker.example\n', 'nvidia/GLM-5.3-Flash-FP4-Local')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(converts, [])
        self.assertEqual(len(calls), 2)
        for rank, call in zip(('1', '0'), calls):
            self.assertIn(f'NODE_RANK={rank}', call)
            self.assertRegex(call, r'MODEL_PATH=\S*/models/models--nvidia--GLM-5\.3-Flash-FP4-Local/snapshots/[0-9a-f]{40} ')
            self.assertRegex(call, r'DRAFTER_PATH=\S*/models/models--incoai--GLM-5\.3-Flash-DFlash2/snapshots/[0-9a-f]{40} ')
            self.assertNotIn('atlas-overlay', call)

    def test_env_can_serve_the_nvfp4_checkpoint_through_its_overlay(self):
        env = ('WORKER=you@worker.example\nCHECKPOINT_REPO=nvidia/GLM-5.3-Flash-NVFP4\n'
               'CHECKPOINT_REVISION=423acf37583782c51c142d145aef733d72943d93\n')
        result, calls, converts = self.run_start(env, 'nvidia/GLM-5.3-Flash-NVFP4')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(converts), 2)  # this node, then the worker
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertRegex(call, r'MODEL_PATH=\S*/models/atlas-overlay ')
            self.assertIn('nvidia--GLM-5.3-Flash-NVFP4', call)
            self.assertNotIn('FP4-Local', call)

    def test_three_workers_start_four_ranks_workers_first(self):
        # Hosts in any order: the cables decide the ranks, so d (wired to this host) is rank 1.
        ring = dict(zip(('here', 'b', 'c', 'd'), RING))
        result, calls, _ = self.run_start('WORKER="d b c"\n', 'nvidia/GLM-5.3-Flash-FP4-Local', inventories=ring)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([c.split('NODE_RANK=')[1].split()[0] for c in calls], ['3', '2', '1', '0'])
        for call in calls:
            for want in ('ATLAS_WORLD_SIZE=4', 'SPARKGLM_TOPOLOGY=ring', 'SPARKGLM_PROFILE=4x1m-tp4',
                         'SPARKGLM_KV_SHARD=1', 'MASTER_ADDR=10.100.197.1'):
                self.assertIn(want, call)
        self.assertIn('rank 1 on d', result.stdout)
        self.assertIn('rank 2 on c', result.stdout)
        self.assertIn('sockets: every rank reaches', result.stdout)

    def test_missing_host_routes_are_added_and_present_ones_kept(self):
        ring = dict(zip(('here', 'b', 'c', 'd'), RING))
        result, calls, _ = self.run_start('WORKER="d b c"\n', 'nvidia/GLM-5.3-Flash-FP4-Local', inventories=ring)
        self.assertEqual(result.returncode, 0, result.stderr)
        added = [l for l in result.stdout.splitlines() if l.strip().startswith('added ')]
        self.assertEqual(len(added), 8)  # two far addresses on each of four hosts
        self.assertIn('added 10.100.195.2/32 via 10.100.193.1 dev enP2p1s0f0np0 src 10.100.197.1 on here',
                      result.stdout)
        result, _, _ = self.run_start('WORKER="d b c"\nROUTED="10.100.195.1 10.100.195.2"\n',
                                      'nvidia/GLM-5.3-Flash-FP4-Local', inventories=ring)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('added 10.100.195.', result.stdout)
        self.assertEqual(result.stdout.count('added 10.100.197.'), 4)
        result, _, _ = self.run_start('WORKER="d b c"\nFABRIC_ROUTES=0\n',
                                      'nvidia/GLM-5.3-Flash-FP4-Local', inventories=ring)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('added ', result.stdout)

    def test_a_route_a_worker_cannot_add_stops_before_any_rank_starts(self):
        ring = dict(zip(('here', 'b', 'c', 'd'), RING))
        result, calls, _ = self.run_start('WORKER="d b c"\nUNADDABLE=10.100.197.1\n',
                                          'nvidia/GLM-5.3-Flash-FP4-Local', inventories=ring)
        self.assertEqual(result.returncode, 2, result.stderr)
        # A worker's failure comes back through ssh.
        self.assertIn('could not add the route to 10.100.197.1 on c', result.stderr)
        self.assertEqual(calls, [])

    def test_unreachable_socket_address_stops_before_any_rank_starts(self):
        ring = dict(zip(('here', 'b', 'c', 'd'), RING))
        result, calls, _ = self.run_start('WORKER="d b c"\nUNREACHABLE=10.100.197.1\n',
                                          'nvidia/GLM-5.3-Flash-FP4-Local', inventories=ring)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])
        for rank in ('1', '2', '3'):
            self.assertIn(f'rank {rank} (', result.stderr)
        self.assertIn('cannot reach 10.100.197.1', result.stderr)
        self.assertIn('add host routes', result.stderr)

    def test_api_bind_forwards_once_ready_and_only_when_set(self):
        result, calls, _ = self.run_start('WORKER=test-peer\nAPI_BIND=0.0.0.0\nAPI_PORT=8083\n',
                                          'nvidia/GLM-5.3-Flash-FP4-Local')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 3)
        self.assertIn('--name atlas-sparkglm-api', calls[-1])
        self.assertIn('TCP-LISTEN:8083,bind=0.0.0.0,fork,reuseaddr TCP:127.0.0.1:8893', calls[-1])
        self.assertIn('forwarding 0.0.0.0:8083', result.stdout)
        result, calls, _ = self.run_start('WORKER=test-peer\n', 'nvidia/GLM-5.3-Flash-FP4-Local')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any('atlas-sparkglm-api' in c for c in calls))

    def test_invalid_api_bind_or_port_is_refused(self):
        for env in ('API_BIND=all\n', 'API_BIND=0.0.0.0\nAPI_PORT=8893\n', 'API_BIND=0.0.0.0\nAPI_PORT=70000\n'):
            with self.subTest(env=env):
                result, calls, _ = self.run_start('WORKER=test-peer\n' + env, 'nvidia/GLM-5.3-Flash-FP4-Local')
                self.assertEqual(result.returncode, 2)
                self.assertEqual(calls, [])

    def test_half_an_override_is_refused(self):
        for env in ('WORKER=w\nCHECKPOINT_REPO=nvidia/GLM-5.3-Flash-NVFP4\n',
                    'WORKER=w\nCHECKPOINT_REVISION=423acf37583782c51c142d145aef733d72943d93\n',
                    'WORKER=w\nCHECKPOINT_REPO=../x\nCHECKPOINT_REVISION=423acf37583782c51c142d145aef733d72943d93\n'):
            result, calls, converts = self.run_start(env, 'nvidia/GLM-5.3-Flash-NVFP4')
            with self.subTest(env=env):
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('CHECKPOINT_REVISION', result.stderr)
                self.assertEqual((calls, converts), ([], []))
