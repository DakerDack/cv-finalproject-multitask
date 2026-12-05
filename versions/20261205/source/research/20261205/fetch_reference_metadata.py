"""Read publisher/registry bibliographic metadata only; no datasets or weights."""
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urljoin
import requests

for name in ['HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy']:
    os.environ.pop(name, None)  # Process-local: approved direct public metadata reads.
sys.path.insert(0, 'C:/Users/DAKER/.codex/skills/citation-management/scripts')
from extract_metadata import MetadataExtractor
from _common import parse_bibtex, render_entry

OUT = Path('research/20261205/references_v2')
OUT.mkdir(exist_ok=False)
papers = [
    ('resnet', 'Deep Residual Learning for Image Recognition', 2016,
     'https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html'),
    ('fpn', 'Feature Pyramid Networks for Object Detection', 2017,
     'https://openaccess.thecvf.com/content_cvpr_2017/html/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.html'),
    ('fcos', 'FCOS: Fully Convolutional One-Stage Object Detection', 2019,
     'https://openaccess.thecvf.com/content_ICCV_2019/html/Tian_FCOS_Fully_Convolutional_One-Stage_Object_Detection_ICCV_2019_paper.html'),
    ('tood', 'TOOD: Task-aligned One-stage Object Detection', 2021,
     'https://openaccess.thecvf.com/content/ICCV2021/html/Feng_TOOD_Task-Aligned_One-Stage_Object_Detection_ICCV_2021_paper.html'),
    ('gfl', 'Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection', 2020,
     'https://proceedings.neurips.cc/paper/2020/hash/f0bda020d2470f2e74990a07a607ebd9-Abstract.html'),
    ('reproducibility', 'Unreproducible Research is Reproducible', 2019,
     'https://proceedings.mlr.press/v97/bouthillier19a.html')]
normalize = lambda text: re.sub(r'[^a-z0-9]', '', text.lower())
def paper_entries(content, title):
    # HTML styles contain @media; only matching scholarly titles/types qualify.
    return [entry for entry in parse_bibtex(content)
            if entry['type'].lower() in ['inproceedings', 'article', 'incollection']
            and normalize(entry['fields'].get('title', '')) == normalize(title)]
session = requests.Session(); session.trust_env = False
extractor = MetadataExtractor()
entries = []; audit = []
for name, title, year, url in papers:
    row = {'name': name, 'primary_url': url, 'title': title, 'retrieved_utc': datetime.now(timezone.utc).isoformat()}
    primary = []
    try:
        response = session.get(url, timeout=30); response.raise_for_status()
        content = response.text
        primary = paper_entries(html.unescape(re.sub(r'<[^>]+>', '', content)), title)
        if not primary:
            link = re.search(r'href=[\"\x27]([^\"\x27]*bibtex[^\"\x27]*)', content, re.I)
            if link:
                bib_url = urljoin(response.url, html.unescape(link.group(1)))
                bib_response = session.get(bib_url, timeout=30); bib_response.raise_for_status()
                primary = paper_entries(bib_response.text, title); row['publisher_bibtex_url'] = bib_url
        row['publisher_bibtex_found'] = bool(primary)
        if primary:
            row['publisher_fields'] = {k: v for k, v in primary[0]['fields'].items() if k != 'abstract'}
    except requests.RequestException as error:
        row['publisher_access_error'] = type(error).__name__
    chosen = None
    if name not in ['gfl', 'reproducibility']:
        response = session.get('https://api.crossref.org/works', params={'query.title': title, 'rows': 5,
            'filter': f'from-pub-date:{year}-01-01,until-pub-date:{year}-12-31'}, timeout=30)
        response.raise_for_status()
        matches = [m for m in response.json()['message']['items']
                   if normalize(m.get('title', [''])[0]) == normalize(title)]
        if matches:
            message = matches[0]; row['crossref_DOI'] = message['DOI']
            record = extractor.extract_record(message['DOI'])
            assert record, 'Registry extraction must succeed before citation'
            chosen = parse_bibtex(record['bibtex'])[0]
            if primary and primary[0]['fields'].get('pages') != chosen['fields'].get('pages'):
                row['page_version_note'] = 'CVF open-access and DOI proceedings pagination differ; bibliography uses DOI registry pages, both original values retained in audit.'
                row['doi_registry_pages'] = chosen['fields'].get('pages')
    if chosen is None and primary:
        chosen = primary[0]
        chosen['fields']['note'] = 'Official publisher BibTeX; DOI not listed there. This is the published proceedings record, not a substituted arXiv DOI.'
    assert chosen is not None, f'Cannot invent missing metadata for {name}'
    assert normalize(chosen['fields']['title']) == normalize(title)
    assert chosen['fields'].get('author') and chosen['fields'].get('pages')
    assert int(chosen['fields']['year']) == year
    chosen['fields'].pop('abstract', None)
    chosen['fields'].setdefault('url', url)
    entries.append(render_entry(chosen['type'], chosen['key'], chosen['fields']))
    row['selected_fields'] = chosen['fields']; audit.append(row)
    (OUT/'metadata_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT/'references_raw.bib').write_text('\n\n'.join(entries)+'\n', encoding='utf-8')
    print('VERIFIED', name, chosen['fields'].get('doi', 'DOI_NR_PUBLISHER_BIBTEX'), flush=True)
    time.sleep(.5)
