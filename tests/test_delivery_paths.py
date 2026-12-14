"""Portable startup failure and runtime-settings directory regression checks."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    result = subprocess.run([sys.executable, str(ROOT/'app.py'), '--checkpoint',
                             str(ROOT/'artifacts/nonexistent_delivery_weights.pt')],
                            capture_output=True, text=True, encoding='utf-8', errors='replace')
    assert result.returncode == 2
    assert '找不到共享模型权重' in result.stderr and '--checkpoint' in result.stderr
    with tempfile.TemporaryDirectory(prefix='cv_settings_test_') as temporary:
        settings = Path(temporary)/'independent_settings'
        env = {**os.environ, 'YOLO_CONFIG_DIR': str(settings)}
        check = subprocess.run([sys.executable, '-c',
                                'import src.yolo_joint; import os; from pathlib import Path; '
                                'assert Path(os.environ["YOLO_CONFIG_DIR"]).is_dir()'],
                               cwd=ROOT, env=env, capture_output=True, text=True,
                               encoding='utf-8', errors='replace')
        assert check.returncode == 0, check.stderr
        assert settings.is_dir()
        default_temp = Path(temporary)/'default_temp'
        default_temp.mkdir()
        env = {**os.environ, 'TEMP': str(default_temp), 'TMP': str(default_temp)}
        env.pop('YOLO_CONFIG_DIR', None)
        check = subprocess.run([sys.executable, '-c',
                                'import src.yolo_joint; import os,tempfile; from pathlib import Path; '
                                'expected=Path(tempfile.gettempdir())/"cv_finalproject/ultralytics"; '
                                'assert Path(os.environ["YOLO_CONFIG_DIR"])==expected and expected.is_dir()'],
                               cwd=ROOT, env=env, capture_output=True, text=True,
                               encoding='utf-8', errors='replace')
        assert check.returncode == 0, check.stderr
    print('PASS clear missing-weight startup error and auto-created independent settings directory')

if __name__ == '__main__':
    main()
