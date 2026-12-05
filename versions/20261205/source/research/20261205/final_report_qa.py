"""Record actual rendering review and check template, numbers and references."""
import hashlib
import json
from pathlib import Path
import re
import zipfile
from lxml import etree
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'delivery/research_20261205/documents_v3'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
freeze=read(ROOT/'artifacts/final_model_20261205_v2.json')
docx=next(OUT.glob('*.docx'));pdf=next(OUT.glob('*.pdf'));reader=PdfReader(pdf)
assert len(reader.pages)==24
text='\n'.join(page.extract_text() or '' for page in reader.pages)
compact=re.sub(r'\s+','',text)
for value in ['1.000000','0.968044','0.789336',freeze['sha256'],'César','SKIPPED_BY_USER','CANCELLED_BY_USER_BEFORE_TRAINING']:
    assert re.sub(r'\s+','',value) in compact,value
assert set(map(int,re.findall(r'图\s*(\d+)',text)))==set(range(1,13))
assert set(map(int,re.findall(r'表\s*(\d+)',text)))==set(range(1,18))
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
template=ROOT/'artifacts/teacher_sources/report_template.docx'
parse=lambda p:etree.fromstring(zipfile.ZipFile(p).read('word/document.xml'))
original=parse(template);current=parse(docx)
cover=lambda node:''.join(node.xpath('./w:body/*[position()<=4]//w:t/text()',namespaces=ns))
assert cover(current).replace('多任务计算机视觉智能分析平台设计与实现','')==cover(original)
geometry=lambda node:[(etree.QName(e).localname,dict(e.attrib)) for e in node.xpath('./w:body/w:sectPr/w:pgSz|./w:body/w:sectPr/w:pgMar',namespaces=ns)]
assert geometry(current)==geometry(original)
assert len(current.xpath('./w:body/w:sectPr',namespaces=ns))==1 and current.xpath('./w:body/w:sectPr/w:titlePg',namespaces=ns)
with zipfile.ZipFile(docx) as package:
    footer=package.read('word/footer1.xml').decode('utf-8')
    assert 'NUMPAGES' in footer and re.search(r'\bPAGE\b',footer)
images=sorted((OUT/'rendered_110dpi').glob('page-*.png'));assert len(images)==24
comparison=read(OUT/'render_comparison.json')
assert comparison['changed_pages']==[24] and comparison['pixel_identical_to_visually_reviewed_v2']==list(range(1,24))
report={'status':'PASS_RENDERED_LAYOUT_AND_CONTENT_METADATA_PENDING','pages':24,'renderer':'Microsoft Word COM export, bundled Poppler110dpi',
        'reviewed_pages':list(range(1,25)),
        'review_method':'All24 rendered pages covered: v1 pages1-16 visually inspected; v2 unchanged pages verified pixel-identical and revised11/14/15 plus17-24 inspected individually; final v3 pages1-23 pixel-identical to reviewed v2 and corrected24 inspected individually.',
        'docx_sha256':sha(docx),'pdf_sha256':sha(pdf),'checkpoint_sha256':freeze['sha256'],
        'template_sha256':sha(template),'cover_text_preserved_except_title':True,'section_geometry_matches_template':True,
        'page_fields_preserved':True,'figures':12,'tables':17,'core_metrics_and_frozen_sha_match':True,
        'presentation_and_platform_demo':'SKIPPED_BY_USER','student_metadata':'PENDING_USER_ANSWER_WAS_UNDETERMINED',
        'accepted_visual_limitations':['Dense detection case325 contains naturally crowded box-confidence labels; all boxes remain shown and full numeric records are retained.'],
        'renders':{p.name:sha(p) for p in images}}
(OUT/'report_qa.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
manifest_path=OUT/'report_build_manifest.json';manifest=read(manifest_path)
manifest.update(status='TECHNICAL_REPORT_VERIFIED_METADATA_PENDING',visual_qa='PASS',pages=24,qa_evidence=str(OUT/'report_qa.json'))
manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:report[k] for k in ['status','pages','figures','tables','docx_sha256','pdf_sha256']},ensure_ascii=False))
