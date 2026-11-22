"""fetch the public UBFC-rPPG-Faces mirror from Hugging Face
into ./data/.
"""
import os, sys
from huggingface_hub import snapshot_download

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def main():
    print(f"downloading UBFC-rPPG-Faces (Horusprg mirror) -> {DEST}")
    snapshot_download(
        repo_id="Horusprg/UBFC-rPPG-Faces",
        repo_type="dataset",
        local_dir=DEST,
    )
    n = len([f for f in os.listdir(DEST) if f.endswith(".avi")])
    print(f"done: {n} clip files under {DEST}")

if __name__ == "__main__":
    sys.exit(main())
