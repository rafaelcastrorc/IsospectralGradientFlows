"""Install the pinned Windows Nauty native library inside the checkout."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path('\\\\?\\' + str(ROOT / '.deps'))))


def main():
    import zstandard
    url = 'https://mirror.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-nauty-2.9.3-1-any.pkg.tar.zst'
    expected = '22e049c343759ed77a5159cae7aeee8a487bde95f0c906fcd467e81012710d8f'
    raw = urllib.request.urlopen(url, timeout=90).read()
    assert hashlib.sha256(raw).hexdigest() == expected
    folder = ROOT / 'tools' / 'nauty'
    folder.mkdir(parents=True, exist_ok=True)
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)) as stream:
        with tarfile.open(fileobj=stream, mode='r|') as archive:
            for item in archive:
                name = Path(item.name).name
                if item.isfile() and name in ('libnauty-2-9-3.dll', 'nauty.h', 'LICENSE'):
                    (folder / name).write_bytes(archive.extractfile(item).read())
    (folder / 'source.json').write_text(json.dumps(dict(url=url, sha256=expected), indent=2))
    print('Installed pinned Nauty2.9.3 native library.')


if __name__ == '__main__':
    main()
