"""Retry a known incomplete generated archive without changing shared manifests."""
import argparse, json
from backup_workspace import B, upload_asset, get_release
from github_api import GitHub

parser = argparse.ArgumentParser()
parser.add_argument('index', type=int)
args = parser.parse_args()
assert 1 <= args.index <= 43
path = B / f'project_objects_{args.index:03d}.zip'
assert path.is_file()
gh = GitHub()
asset = upload_asset(gh, get_release(gh), path)
(B / f'repaired_asset_{args.index:03d}.json').write_text(json.dumps(asset, indent=2), encoding='utf-8')
print(json.dumps({'status': 'PASS_REPAIRED_ASSET_SERVER_SHA256', 'asset': asset['name'], 'bytes': asset['bytes']}), flush=True)
