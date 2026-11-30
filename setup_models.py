"""Online setup only. Downloads public model weights; never reads input documents."""
import argparse
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, default=Path(__file__).resolve().parent/'models')
    p.add_argument('--no-diagrams', action='store_true')
    a = p.parse_args()
    from huggingface_hub import snapshot_download, hf_hub_download
    root = a.models.resolve(); root.mkdir(parents=True, exist_ok=True)
    subprocess.run(['docling-tools','models','download','layout','tableformer','rapidocr','--output-dir',str(root)],check=True)
    subprocess.run(['rapidocr','check'],check=True)
    snapshot_download('docling-project/DocumentFigureClassifier', local_dir=root/'figure-classifier')
    if not a.no_diagrams:
        for name in ('tadpole-0.8b-Q4_K_M.gguf','mmproj-tadpole-0.8b-f16.gguf'):
            hf_hub_download('Srinjoy99/tadpole-0.8b-GGUF',filename=name,local_dir=root)
    print('Models downloaded:', root)
    print('Install a compatible llama.cpp CPU release separately (see README).')

if __name__ == '__main__':
    main()
