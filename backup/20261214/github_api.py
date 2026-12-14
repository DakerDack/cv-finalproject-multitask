"""GitHub API access using the existing credential manager; never logs secrets."""
import json, os, subprocess, urllib.request, urllib.error, time, http.client

API = 'https://api.github.com/repos/DakerDack/cv-finalproject-multitask'
PUBLIC = 'https://github.com/DakerDack/cv-finalproject-multitask'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

class GitHub:
    def __init__(self):
        result = subprocess.run(['git', 'credential', 'fill'],
            input='protocol=https\nhost=github.com\nusername=DakerDack\n\n',
            text=True, capture_output=True, check=True,
            env={**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GCM_INTERACTIVE': 'never'})
        secret = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)['password']
        self.headers = {'User-Agent': 'CV-FinalProject-user-authorized-backup',
            'Authorization': 'Bearer ' + secret, 'Accept': 'application/vnd.github+json',
            'X-GitHub-Api-Version': '2022-11-28'}

    def call(self, path, data=None, method=None, headers=None, anonymous=False):
        if isinstance(data, (dict, list)):
            data = json.dumps(data, ensure_ascii=False).encode()
            headers = {**(headers or {}), 'Content-Type': 'application/json'}
        request = urllib.request.Request(path if path.startswith('https:') else API + path,
            data=data, method=method,
            headers={**({'User-Agent': 'CV-FinalProject-anonymous-restore'} if anonymous else self.headers), **(headers or {})})
        for attempt in range(4):
            try:
                with OPENER.open(request, timeout=600 if hasattr(data, 'read') else 45) as response:
                    payload = response.read()
                    return json.loads(payload) if payload else None
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException):
                if method not in (None, 'GET') or attempt == 3:
                    raise
                time.sleep(2)

    def assets(self):
        result = []
        page = 1
        while True:
            releases = self.call('/releases?per_page=100&page=' + str(page))
            for release in releases:
                for asset in self.call('/releases/' + str(release['id']) + '/assets?per_page=100'):
                    result.append({**asset, 'release_tag': release['tag_name'], 'draft': release['draft']})
            if len(releases) < 100:
                break
            page += 1
        return result

if __name__ == '__main__':
    gh = GitHub()
    repo = gh.call('')
    assets = gh.assets()
    print(json.dumps({'repo': repo['html_url'], 'private': repo['private'],
        'main': gh.call('/git/ref/heads/main')['object']['sha'],
        'assets': [{'name': a['name'], 'tag': a['release_tag'], 'bytes': a['size'], 'sha256': a.get('digest')} for a in assets]}, ensure_ascii=False, indent=2))
