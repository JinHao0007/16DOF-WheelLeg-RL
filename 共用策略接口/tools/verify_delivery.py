"""Verify published delivery bytes without importing ROS, CUDA, or mjlab."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / 'MANIFEST.json').read_text(encoding='utf-8'))
    for item in manifest['files']:
        path = (ROOT / item['path']).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(f"Manifest path escapes package: {item['path']}")
        data = path.read_bytes()
        if len(data) != item['size_bytes'] or hashlib.sha256(data).hexdigest() != item['sha256']:
            raise ValueError(f"Delivery bytes changed: {item['path']}")
    print(f"Verified {len(manifest['files'])} delivery files; {manifest['obs_spec_id']}/{manifest['action_spec_id']}")


if __name__ == '__main__':
    main()
