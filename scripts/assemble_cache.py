"""Restore the byte-identical development bank from versioned binary parts."""
import hashlib
import os
from pathlib import Path

BANK_SHA256 = '3311b5ba58a36482740527b694791a4a9d4f2b3025e0249b479d60cbf42a3c9b'
BANK_BYTES = 14726773


def ensure_bank(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    target = root / 'cache/development_bank.npz'
    if target.exists():
        if target.stat().st_size != BANK_BYTES or hashlib.sha256(target.read_bytes()).hexdigest() != BANK_SHA256:
            raise ValueError('Development bank checksum differs; do not overwrite or mix versions.')
        return target
    parts = [root / 'cache' / ('development_bank.npz.part%02d' % i) for i in range(2)]
    if not all(p.is_file() for p in parts):
        raise FileNotFoundError('Clone the complete repo, including cache/development_bank.npz.part00 and part01.')
    tmp = target.with_suffix('.npz.partial')
    h = hashlib.sha256()
    output = tmp.open('xb')
    try:
        with output:
            for part in parts:
                with part.open('rb') as source:
                    for block in iter(lambda: source.read(1024 * 1024), b''):
                        output.write(block)
                        h.update(block)
        if tmp.stat().st_size != BANK_BYTES or h.hexdigest() != BANK_SHA256:
            raise ValueError('Assembled development bank checksum mismatch; source parts unchanged.')
        os.replace(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


if __name__ == '__main__':
    print('Development bank verified:', ensure_bank())
