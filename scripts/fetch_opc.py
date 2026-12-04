"""Fetch the released OPC data and record its checksum."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

URL = 'https://www.kaggle.com/api/v1/datasets/download/alexliu99/neurips-open-polymer-prediction-2025-test-data'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('data/raw/opc'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={'User-Agent': 'IEOR6617-data-adapter'})
    with urllib.request.urlopen(request, timeout=90) as response:
        raw = response.read()
    archive = args.output / 'opc-released.zip'
    if archive.exists() and archive.read_bytes() != raw:
        raise RuntimeError('Source changed; select a new output directory.')
    archive.write_bytes(raw)
    with zipfile.ZipFile(archive) as bundle:
        entries = [item for item in bundle.infolist() if item.filename.lower().endswith('.csv')]
        if not entries:
            raise ValueError('Released archive has no CSV.')
        files = []
        for item in entries:
            target = args.output / Path(item.filename).name
            payload = bundle.read(item)
            target.write_bytes(payload)
            files.append(dict(name=target.name, sha256=hashlib.sha256(payload).hexdigest()))
    manifest = dict(url=URL, archive_sha256=hashlib.sha256(raw).hexdigest(), files=files)
    (args.output / 'source.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
