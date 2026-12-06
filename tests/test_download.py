# SPDX-License-Identifier: AGPL-3.0-only
"""./start.sh download leaves each repository's cache directory self-contained."""
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
# hf 2.x keeps large files in a store shared by every repository, and links to it.
HF = r'''#!/bin/bash
repo=$HF_HUB_CACHE/models--${2/\//--}
mkdir -p "$HF_HUB_CACHE/blobs/ab" "$repo/blobs" "$repo/snapshots/$4"
echo weights > "$HF_HUB_CACHE/blobs/ab/abcd"
echo '{}' > "$repo/blobs/small"
ln -s ../../blobs/ab/abcd "$repo/blobs/large"
ln -s ../../blobs/small "$repo/snapshots/$4/config.json"
ln -s ../../blobs/large "$repo/snapshots/$4/model.safetensors"
'''
# Each "worker" receives only the directory it is sent.
RSYNC = '#!/bin/bash\n[[ $1 == -aR ]] || cp -a "${@: -2:1}" "$WORKER_ROOT/"\n'


class Download(unittest.TestCase):
    def test_weights_in_a_shared_blob_store_reach_the_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            shutil.copytree(ROOT/'install', root/'install')
            for name in ('start.sh', 'fabric.py'):
                shutil.copy(ROOT/name, root/name)
            (root/'.env').write_text('WORKER=w\n')
            (root/'worker').mkdir()
            (root/'bin').mkdir()
            for name, body in {'hf': HF, 'rsync': RSYNC, 'ssh': '#!/bin/sh\nexit 0\n'}.items():
                (root/'bin'/name).write_text(body)
                (root/'bin'/name).chmod(0o755)
            env = dict(os.environ, PATH=f'{root/"bin"}:{os.environ["PATH"]}', HOME=tmp, IMAGE='test-image',
                       MODEL_ROOT=str(root/'models'), WORKER_ROOT=str(root/'worker'))
            result = subprocess.run(['bash', str(root/'start.sh'), 'download'], env=env,
                                    capture_output=True, text=True, stdin=subprocess.DEVNULL)
            self.assertEqual(result.returncode, 0, result.stderr)
            weights = list((root/'worker').glob('models--*/snapshots/*/model.safetensors'))
            self.assertEqual(len(weights), 2)  # the checkpoint and the drafter
            for path in weights:
                self.assertTrue(path.is_file(), f'{path} is a dangling link')
                self.assertEqual(path.read_text(), 'weights\n')


if __name__ == '__main__':
    unittest.main()
