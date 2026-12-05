"""Restore checksum-verified assets without replacing changed local files."""
import argparse
import hashlib
import json
from pathlib import PurePosixPath
import zipfile
from _bootstrap import ROOT, extended


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', nargs='?', default=ROOT / 'gi_integrated_assets.zip')
    parser.add_argument('--destination', default=ROOT)
    args = parser.parse_args()
    archive = extended(args.archive)
    checksum = archive.with_suffix('.sha256')
    if hashlib.sha256(archive.read_bytes()).hexdigest() != checksum.read_text().split()[0]:
        raise ValueError('Asset archive checksum mismatch.')
    root = extended(args.destination)
    with zipfile.ZipFile(archive) as bundle:
        records = json.loads(bundle.read('assets_manifest.json'))
        for name, digest in records.items():
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name or path.parts[0] not in ('data', 'weights', 'tools'):
                raise ValueError('Unsafe archive path.')
            payload = bundle.read(name)
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f'Asset checksum mismatch: {name}')
            target = root.joinpath(*path.parts)
            if not target.resolve().is_relative_to(root.resolve()):
                raise ValueError('Existing links redirect an asset outside its destination.')
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                    raise FileExistsError(f'Changed local asset: {name}')
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
    print('Assets restored and verified.')


if __name__ == '__main__':
    main()
