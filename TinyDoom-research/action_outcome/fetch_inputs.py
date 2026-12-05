"""Fetch the verified public pilot archive into an external cache. Standard library only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = 'DonIsmaelito/TinyDoom'
RELEASE = f'https://github.com/{REPO}/releases/download/action-outcome-inputs-v1/pilot-inputs.zip'


def fetch(url, output, headers=None):
    req = urllib.request.Request(url, headers={'User-Agent':'TinyDoom-action-outcome', **(headers or {})})
    with urllib.request.urlopen(req, timeout=60) as src:
        while chunk := src.read(262144):
            output.write(chunk)


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def download(target, pieces_only=False):
    manifest = json.loads((HERE/'input-archive.json').read_text())
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if digest(target) != manifest['sha256']:
            raise ValueError(f'Existing archive has a different checksum: {target}')
        return
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp)/'download'
        release_ok = False
        if not pieces_only:
            try:
                with staged.open('wb') as out:
                    fetch(RELEASE, out)
                release_ok = digest(staged) == manifest['sha256']
            except (urllib.error.URLError, TimeoutError):
                pass
        if not release_ok:
            headers = {'Accept':'application/vnd.github.raw+json'}
            if os.environ.get('GH_TOKEN'):
                headers['Authorization'] = 'Bearer ' + os.environ['GH_TOKEN']
            with staged.open('wb') as out:
                for chunk in manifest['parts']:
                    start = out.tell()
                    fetch(f"https://api.github.com/repos/{REPO}/git/blobs/{chunk['sha']}", out, headers)
                    if start != chunk['offset'] or out.tell() - start != chunk['size']:
                        raise ValueError('Incomplete archive part')
        if staged.stat().st_size != manifest['bytes'] or digest(staged) != manifest['sha256']:
            raise ValueError('Downloaded archive failed verification')
        staged.replace(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    parser.add_argument('--parts', action='store_true', help='Assemble from GitHub blob storage')
    args = parser.parse_args()
    download(args.target, args.parts)
    print('Verified archive', args.target)
