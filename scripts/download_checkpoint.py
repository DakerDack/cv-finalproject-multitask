"""Download a joint checkpoint or the complete handoff, and verify its SHA256."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',choices=['final','512','complete'],default='final')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    meta=json.loads((ROOT/'checkpoint_downloads.json').read_text())[args.variant]
    folder='downloads' if args.variant=='complete' else 'weights'
    out=(args.output or ROOT/folder/meta['filename']).resolve()
    if out.exists():
        if sha(out)!=meta['sha256']:raise FileExistsError(f'Existing file differs; use a new output: {out}')
        print('Already verified:',out);return
    out.parent.mkdir(parents=True,exist_ok=True)
    temporary=out.with_name(out.name+'.part')
    request=urllib.request.Request(meta['url'],headers={'User-Agent':'CV-FinalProject-model-download'})
    with temporary.open('xb') as target,urllib.request.urlopen(request,timeout=120) as response:
        while chunk:=response.read(1024*1024):target.write(chunk)
    if sha(temporary)!=meta['sha256']:raise ValueError(f'Download hash mismatch; inspect {temporary}')
    temporary.rename(out)
    print('Downloaded and SHA256 verified:',out)

if __name__=='__main__':main()
