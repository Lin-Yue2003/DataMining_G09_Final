"""Explicit custodian-only download/checksum; never parse corpus or evaluate a model."""
import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(path, expected):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError('Original 2018 corpus checksum mismatch; do not substitute another version.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--download-original', action='store_true')
    mode.add_argument('--verify-original', type=Path)
    parser.add_argument('--test-custodian', action='store_true')
    args = parser.parse_args()
    source = json.loads((ROOT / 'data/DATA_SOURCE.json').read_text())
    if args.verify_original:
        verify(args.verify_original, source['sha256'])
        print('Original 2018 source SHA256 verified; no corpus parsing or evaluation.')
        return
    if not args.test_custodian:
        parser.error('Full corpus contains locked test data. Requires --test-custodian after freeze/release.')
    folder = ROOT / 'private/raw'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'paired_conversations.json'
    if target.exists():
        verify(target, source['sha256'])
        print('Existing original source verified; unchanged.')
        return
    partial = target.with_suffix('.json.partial')
    # Exclusive creation prevents concurrent downloads from overwriting one another.
    try:
        with partial.open('xb') as output:
            os.chmod(partial, 0o600)
            with urllib.request.urlopen(source['url'], timeout=120) as response:
                for block in iter(lambda: response.read(1024 * 1024), b''):
                    output.write(block)
    except Exception:
        # Keep a partial file for review; a later invocation cannot silently overwrite it.
        raise
    try:
        verify(partial, source['sha256'])
    except Exception:
        partial.unlink()
        raise
    partial.replace(target)
    print('Original source downloaded and SHA256 verified in private/raw; no parsing or evaluation.')


if __name__ == '__main__':
    main()
