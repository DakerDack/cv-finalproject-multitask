"""Explore, rehearse and record actual Gradio browser operation.

Run with the Python that has Playwright installed. Browser process launch may
require the same desktop permissions as other local browser automation.
Recordings contain real model outputs, with cursor/subtitle annotations only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ('airplane', 'ship', 'storage_tank', 'baseball_diamond', 'tennis_court',
               'basketball_court', 'ground_track_field', 'harbor', 'bridge', 'vehicle')


def explore_page(page, url):
    page.goto(url, wait_until='networkidle')
    page.wait_for_selector('button')
    return page.evaluate('''() => ({
      title: document.title,
      text: document.body.innerText,
      elements: Array.from(document.querySelectorAll(
        'input,select,textarea,button,a,[contenteditable],[role="table"],[role="grid"]'
      )).map(el => ({tag:el.tagName, type:el.type||'', role:el.getAttribute('role')||'',
        text:(el.textContent||'').trim().substring(0,120),
        label:el.getAttribute('aria-label')||'',
        placeholder:el.getAttribute('placeholder')||'',
        visible:!!el.offsetParent,
        options:el.tagName==='SELECT' ? Array.from(el.options).map(o=>({value:o.value,text:o.text})) : null
      }))
    })''')


def component(page, label):
    components = page.evaluate('window.gradio_config.components')
    ids = [c['id'] for c in components if c['props'].get('label') == label]
    if len(ids) != 1:
        raise AssertionError(f'Expected one actual component labelled {label!r}, found {ids}')
    return page.locator(f'#component-{ids[0]}')


def inject_annotations(page):
    # These annotations point to actual UI actions; they do not alter results.
    page.evaluate('''() => {
      const cursor=document.createElement('div');cursor.id='demo-cursor';
      cursor.innerHTML='<svg width="24" height="24" viewBox="0 0 24 24"><path d="M5 3L19 12L12 13L9 20L5 3Z" fill="white" stroke="black" stroke-width="1.5"/></svg>';
      cursor.style.cssText='position:fixed;left:12px;top:12px;z-index:999999;pointer-events:none;filter:drop-shadow(1px 1px 2px #555)';
      document.body.appendChild(cursor);
      document.addEventListener('mousemove',e=>{cursor.style.left=e.clientX+'px';cursor.style.top=e.clientY+'px'});
      const bar=document.createElement('div');bar.id='demo-subtitle';
      bar.style.cssText='position:fixed;bottom:0;left:0;right:0;z-index:999998;padding:12px 20px;background:#17202ae8;color:white;text-align:center;font:16px Segoe UI,sans-serif;pointer-events:none';
      bar.textContent='自动化真实浏览器操作演示';document.body.appendChild(bar);
    }''')


def subtitle(page, text, recording):
    print(text, flush=True)
    if recording:
        page.evaluate("text=>document.getElementById('demo-subtitle').textContent=text", text)
        page.wait_for_timeout(1000)


def click(page, locator, label, recording):
    locator.wait_for(state='visible')
    locator.scroll_into_view_if_needed()
    box = locator.bounding_box()
    if box is None:
        raise AssertionError(f'No visible bounds for {label}')
    page.mouse.move(box['x']+box['width']/2, box['y']+box['height']/2, steps=12)
    if recording:
        page.wait_for_timeout(400)
    locator.click()
    if recording:
        page.wait_for_timeout(1200)


def screenshot(page, path, *, full_page=True):
    # Keep report screenshots native; annotations appear only in the video.
    page.evaluate("() => document.querySelectorAll('#demo-cursor,#demo-subtitle').forEach(e=>e.style.visibility='hidden')")
    page.screenshot(path=str(path), full_page=full_page)
    page.evaluate("() => document.querySelectorAll('#demo-cursor,#demo-subtitle').forEach(e=>e.style.visibility='visible')")


def run_flow(page, args, out, recording):
    from playwright.sync_api import expect
    report = {'no_image_error': 'NOT_RUN', 'download': 'NOT_RUN'}
    components = page.evaluate('window.gradio_config.components')
    status_id = next(c['id'] for c in components
                     if c['type'] == 'markdown' and c['props'].get('value') == '等待上传图像。')
    status = page.locator(f'#component-{status_id}')
    button = page.get_by_role('button', name='统一推理', exact=True)
    image = component(page, '上传与预览')
    scores = component(page, '多标签分类 · 10类独立分数')
    detection = component(page, '目标检测 · 类别与置信度')
    segmentation = component(page, '语义分割 · 原图叠加')
    download = component(page, '下载结果与原图尺寸掩膜')
    if recording:
        inject_annotations(page)
    screenshot(page, out/'01_before_upload.png')
    # Failure behavior is tested in rehearsal; final recording follows the normal workflow.
    if not recording:
        click(page, button, 'empty-input inference', False)
        expect(status).to_contain_text('请先上传', timeout=args.timeout)
        report['no_image_error'] = 'PASS'
        report['no_image_message'] = status.inner_text()
        screenshot(page, out/'02_empty_input_error.png')
    subtitle(page, 'Step 1 - 选择设备并上传真实验证图像', recording)
    device = page.locator(f'input[type="radio"][value="{args.device}"]')
    click(page, device, 'device selection', recording)
    upload = image.locator('input[type="file"]')
    image.scroll_into_view_if_needed()
    box = image.bounding_box()
    page.mouse.move(box['x']+box['width']/2, box['y']+box['height']/2, steps=12)
    if recording:
        page.wait_for_timeout(800)
    upload.set_input_files(str(args.image))
    image.locator('img').wait_for(state='visible', timeout=args.timeout)
    expect(image.locator('img')).to_have_js_property('complete', True)
    if recording:
        page.wait_for_timeout(1800)
    screenshot(page, out/'03_uploaded_preview.png')
    subtitle(page, 'Step 2 - 点击统一推理，等待同一模型的三任务结果', recording)
    click(page, button, 'joint model inference', recording)
    expect(status).to_contain_text('推理完成', timeout=args.timeout)
    report['inference_status'] = status.inner_text()
    detection.locator('img').wait_for(state='visible', timeout=args.timeout)
    segmentation.locator('img').wait_for(state='visible', timeout=args.timeout)
    for picture in (detection.locator('img'), segmentation.locator('img')):
        expect(picture).to_have_js_property('complete', True)
        assert picture.evaluate('(im)=>im.naturalWidth>0 && im.naturalHeight>0')
    table_rows = scores.locator('tbody tr').evaluate_all(
        "rows=>rows.map(r=>Array.from(r.querySelectorAll('td')).map(c=>c.innerText.trim()))")
    logical_rows = {r[1]: r for r in table_rows if len(r) == 3 and r[1] in CLASS_NAMES}
    assert set(logical_rows) == set(CLASS_NAMES), f'Classification rows missing: {table_rows}'
    assert all(0 <= float(row[2]) <= 1 for row in logical_rows.values())
    report['classification_rows'] = [logical_rows[c] for c in CLASS_NAMES]
    report['classification_10_classes'] = 'PASS'
    report['detection_image'] = 'PASS'
    report['segmentation_image'] = 'PASS'
    legend_id = next(c['id'] for c in components if c['type'] == 'html')
    legend_text = page.locator(f'#component-{legend_id}').inner_text()
    assert all(name in legend_text for name in CLASS_NAMES)
    report['segmentation_legend'] = 'PASS'
    subtitle(page, 'Step 3 - 查看10类独立分数、检测框与原图分割叠加', recording)
    page.evaluate("window.scrollTo({top:0,behavior:'smooth'})")
    page.wait_for_timeout(1500 if recording else 300)
    screenshot(page, out/'04_results_full_page.png')
    if recording:
        page.wait_for_timeout(3000)
    top = detection.evaluate('(el)=>el.getBoundingClientRect().top+window.scrollY-70')
    page.evaluate("top=>window.scrollTo({top,behavior:'smooth'})", top)
    page.wait_for_timeout(1500 if recording else 300)
    screenshot(page, out/'05_detection_segmentation.png', full_page=False)
    if recording:
        page.wait_for_timeout(3000)
    details = page.get_by_role('button', name='检测结果明细 · 原图像素坐标', exact=False)
    click(page, details, 'detection detail rows', recording)
    report['detection_detail_expanded'] = 'PASS'
    subtitle(page, 'Step 4 - 下载真实推理结果、检测图和原图尺寸掩膜', recording)
    # Gradio 5 renders the filename as a sibling; the actual link shows file size.
    link = download.locator('a[href]').first
    with page.expect_download(timeout=args.timeout) as event:
        click(page, link, 'download real results', recording)
    downloaded = out/'downloaded_results.zip'
    event.value.save_as(str(downloaded))
    with zipfile.ZipFile(downloaded) as bundle:
        expected = {'results.json', 'class_mask.png', 'detection.png', 'segmentation.png'}
        assert expected <= set(bundle.namelist()), bundle.namelist()
        result = json.loads(bundle.read('results.json'))
        from io import BytesIO
        from PIL import Image
        original_size = Image.open(args.image).size
        sizes = {name: Image.open(BytesIO(bundle.read(name))).size
                 for name in ('class_mask.png', 'detection.png', 'segmentation.png')}
        assert all(size == original_size for size in sizes.values()), sizes
    report['download'] = 'PASS'
    report['served_checkpoint'] = result['checkpoint']
    if args.checkpoint:
        assert Path(result['checkpoint']).resolve() == Path(args.checkpoint).resolve(), result['checkpoint']
        report['served_checkpoint_path_matches'] = 'PASS'
    report['download_sha256'] = hashlib.sha256(downloaded.read_bytes()).hexdigest()
    report['download_result_keys'] = list(result)
    report['downloaded_image_sizes'] = sizes
    (out/'downloaded_results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    screenshot(page, out/'06_download_complete.png')
    if recording:
        subtitle(page, '演示完成 - 自动化真实浏览器操作；结果来自实际统一模型', True)
        page.wait_for_timeout(3000)
    return report


def transcode(webm, destination, executable=None):
    ffmpeg = executable or shutil.which('ffmpeg')
    if not ffmpeg:
        choices = list((ROOT/'.capture_vendor/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))
        if choices:
            ffmpeg = str(choices[0])
    if not ffmpeg:
        raise FileNotFoundError('Provide --ffmpeg, or install imageio-ffmpeg into .capture_vendor')
    command = [str(ffmpeg), '-n', '-i', str(webm), '-c:v', 'libx264', '-preset', 'medium',
               '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(destination)]
    completed = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace')
    (destination.parent/'transcode.log').write_text(completed.stdout+completed.stderr, encoding='utf-8')
    completed.check_returncode()
    checked = subprocess.run([str(ffmpeg), '-v', 'error', '-i', str(destination), '-f', 'null', '-'],
                             capture_output=True, text=True, encoding='utf-8', errors='replace')
    (destination.parent/'mp4_decode_check.log').write_text(checked.stdout+checked.stderr, encoding='utf-8')
    checked.check_returncode()
    return {'command': command, 'mp4_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
            'mp4_decode_check': 'PASS'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:7860')
    parser.add_argument('--phase', choices=['explore', 'rehearse', 'record'], default='explore')
    parser.add_argument('--output', help='New evidence directory; existing directories are refused')
    parser.add_argument('--browser-executable', help='Optional installed Chrome/Edge executable')
    parser.add_argument('--checkpoint', help='Expected server checkpoint, hashed for provenance')
    parser.add_argument('--image', type=Path, help='Real validation image uploaded through the actual browser')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cpu')
    parser.add_argument('--timeout', type=int, default=180000)
    parser.add_argument('--rehearsal', type=Path, help='Successful rehearsal provenance.json; required for record')
    parser.add_argument('--ffmpeg', help='Full ffmpeg executable supporting libx264, for MP4 conversion')
    args = parser.parse_args()
    if args.phase != 'explore' and (args.image is None or not args.image.is_file()):
        parser.error('--image must point to a real image for rehearsal/recording')
    if args.phase == 'record':
        if args.rehearsal is None or not args.rehearsal.is_file():
            parser.error('--phase record requires --rehearsal pointing to successful rehearsal provenance.json')
        rehearsal = json.loads(args.rehearsal.read_text(encoding='utf-8'))
        if rehearsal.get('status') != 'PASS' or rehearsal.get('phase') != 'rehearse':
            parser.error('Referenced rehearsal did not pass')
    out = Path(args.output or ('artifacts/platform_explore_' + datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    out.mkdir(parents=True, exist_ok=False)
    from playwright.sync_api import sync_playwright
    metadata = {'phase': args.phase, 'url': args.url,
                'utc': datetime.now(timezone.utc).isoformat(),
                'capture_type': 'actual local browser page; no simulated model outputs',
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.image:
        metadata['input_image'] = str(args.image.resolve())
        metadata['input_image_sha256'] = hashlib.sha256(args.image.read_bytes()).hexdigest()
    if args.checkpoint:
        path = Path(args.checkpoint).resolve()
        metadata['expected_checkpoint'] = str(path)
        metadata['expected_checkpoint_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata['checkpoint_note'] = 'Expected checkpoint; confirm served checkpoint against platform launch log.'
    with sync_playwright() as pw:
        launch = {'headless': True}
        if args.browser_executable:
            launch['executable_path'] = args.browser_executable
        browser = pw.chromium.launch(**launch)
        metadata['browser_version'] = browser.version
        context_args = {'viewport': {'width': 1280, 'height': 720}, 'accept_downloads': True}
        if args.phase == 'record':
            context_args.update(record_video_dir=str(out/'raw_browser_recording'),
                                record_video_size={'width': 1280, 'height': 720})
            metadata['recording_note'] = 'Playwright captured actual browser frames; native cursor/subtitle annotations only. WebM transcodes to MP4 without replacing model outputs.'
        context = browser.new_context(**context_args)
        page = context.new_page()
        page.set_default_timeout(args.timeout)
        console_errors = []
        page.on('pageerror', lambda error: console_errors.append(str(error)))
        try:
            mapping = explore_page(page, args.url)
            (out/'page_map.json').write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding='utf-8')
            screenshot(page, out/'actual_initial_page.png')
            if args.phase != 'explore':
                metadata['checks'] = run_flow(page, args, out, args.phase == 'record')
            metadata['status'] = 'PASS'
            if args.phase == 'explore':
                print(json.dumps(mapping, ensure_ascii=False, indent=2))
            else:
                print(json.dumps(metadata['checks'], ensure_ascii=False, indent=2))
        except Exception as error:
            metadata['status'] = 'FAIL'
            metadata['error'] = str(error)
            raise
        finally:
            metadata['browser_page_errors'] = console_errors
            context.close()
            try:
                if args.phase == 'record' and metadata.get('status') == 'PASS':
                    raw = Path(page.video.path())
                    metadata['raw_webm'] = str(raw)
                    metadata['raw_webm_sha256'] = hashlib.sha256(raw.read_bytes()).hexdigest()
                    metadata['transcode'] = transcode(raw, out/'actual_platform_demo.mp4', args.ffmpeg)
            except Exception as error:
                metadata['status'] = 'FAIL'
                metadata['error'] = str(error)
                raise
            finally:
                (out/'provenance.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
                browser.close()
    print('Actual page evidence:', out)


if __name__ == '__main__':
    main()
