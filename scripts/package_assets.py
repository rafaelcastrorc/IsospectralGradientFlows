"""Package data, selected weights and the native backend for transfer."""
import hashlib
import json
import zipfile
from _bootstrap import ROOT, extended


def main():
    root = extended(ROOT)
    target = root / 'gi_integrated_assets.zip'
    records = {}
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for folder in ('data', 'weights', 'tools/nauty'):
            for path in sorted((root / folder).rglob('*')):
                if path.is_file() and '__pycache__' not in path.parts:
                    name = path.relative_to(root).as_posix()
                    archive.write(path, name)
                    records[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        archive.writestr('assets_manifest.json', json.dumps(records, indent=2))
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    (root / 'gi_integrated_assets.sha256').write_text(digest + '  ' + target.name + '\n')
    print(f'{target.name}: {target.stat().st_size / 1024**2:.1f} MiB; {len(records)} files')


if __name__ == '__main__':
    main()
