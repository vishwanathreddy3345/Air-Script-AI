"""Stage complete source and real EMNIST data outside the checkout (no dependencies)."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--dataset-zip', type=Path, required=True)
    parser.add_argument('--onnx', type=Path, required=True)
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination.exists() or destination.is_relative_to(ROOT):
        raise ValueError('Use a new staging directory outside the project.')
    for path, expected in [(args.dataset_zip, 'fb9bb67e33772a9cc0b895e4ecf36d2cf35be8b709693c3564cea2a019fcda8e'),
                           (args.onnx, '383f7773e5badf7d12ac644124e4a40af80695de639e95b00fbcfb245fddb7da')]:
        with path.open('rb') as file:
            actual = hashlib.file_digest(file, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'Integrity check failed: {path.name}')
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    for name in filter(None, files):
        relative = Path(name)
        if any(part in {'.git', '.jj', '.lovable', '.workspace', '.oj-cache', 'node_modules', '__pycache__', 'dist', '.output', '.venv'} for part in relative.parts):
            continue
        source = ROOT / relative
        if source.is_file():
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    # Include this packaging utility before it has been committed.
    target = destination / 'scripts/package-complete.py'
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), target)
    shutil.copy2(ROOT / 'COMPLETE_DOWNLOAD.md', destination / 'COMPLETE_DOWNLOAD.md')
    raw = destination / 'ml/data/raw/emnist_byclass'
    raw.mkdir(parents=True)
    shutil.copy2(args.dataset_zip, raw / 'gzip.zip')
    (destination / 'models').mkdir()
    shutil.copy2(args.onnx, destination / 'models/character_cnn.onnx')
    shutil.copy2(args.onnx, destination / 'public/character_cnn.onnx')
    (destination / '.env.local').write_text('VITE_CHARACTER_MODEL_URL=/character_cnn.onnx\n')
    subprocess.run(['python3', 'ml/prepare_dataset.py'], cwd=destination, check=True)
    print(f'Complete project staged: {destination}')


if __name__ == '__main__':
    main()