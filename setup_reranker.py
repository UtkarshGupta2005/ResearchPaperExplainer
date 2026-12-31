import argparse
import os
import shutil
import subprocess
from pathlib import Path

BASE_DIR=Path(__file__).resolve().parent
MODEL_ID="cross-encoder/ms-marco-MiniLM-L6-v2" 

def model_path(value):
    path=Path(value).expanduser()
    return path if path.is_absolute() else BASE_DIR / path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=os.environ.get("OV_RERANK_DIR","ov_models/reranker"))
    args=parser.parse_args()
    path=model_path(args.output)

    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        parser.error(f"Refusing to overwrite {path}; choose a different --output.")

    cli=shutil.which("optimum-cli")
    
    if not cli:
        parser.error("Install export dependencies in this environment :python -m pip install 'optimum[openvino,nncf]'")

    path.parent.mkdir(parent=True, exist_ok=True)
    print(f"Exporting {MODEL_ID} to {path}", flush=True)
    subprocess.run([cli, "export","openvino","--model",MODEL_ID,"--task","text-classification",str(path)],check=True)
    print(f"Reranker exported: {path}")

if __name__=="__main__":
    main()