"""Download only the gt.txt files of DanceTrack train/val from Hugging Face.

Uses HTTP range requests (remotezip) so it doesn't pull the video frames; falls back
to downloading full zips if that fails.   pip install remotezip huggingface_hub

  python tools/motion/download_dancetrack_gt.py --out dancetrack_gt
"""
import argparse
import zipfile
from pathlib import Path

REPO = "noahcao/dancetrack"


def fetch(zipname, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{zipname}"

    def save(names, read):
        n = 0
        for m in names:
            if m.endswith("gt/gt.txt"):
                (out_dir / f"{m.split('/')[-3]}.txt").write_bytes(read(m)); n += 1
        return n
    try:
        from remotezip import RemoteZip
        with RemoteZip(url) as z:
            n = save(z.namelist(), z.read)
        print(f"{zipname}: {n} sequences (partial download)")
    except Exception as e:
        print(f"{zipname}: remotezip failed ({e}); downloading full zip...")
        from huggingface_hub import hf_hub_download
        with zipfile.ZipFile(hf_hub_download(REPO, zipname, repo_type="dataset")) as z:
            n = save(z.namelist(), z.read)
        print(f"{zipname}: {n} sequences (full download)")


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", default="dancetrack_gt")
    out = Path(p.parse_args().out)
    from huggingface_hub import list_repo_files
    for z in [f for f in list_repo_files(REPO, repo_type="dataset") if f.endswith(".zip")]:
        if "train" in z:
            fetch(z, out / "train")
        elif "val" in z:
            fetch(z, out / "val")
    print("train:", len(list((out / "train").glob("*.txt"))), "| val:", len(list((out / "val").glob("*.txt"))))


if __name__ == "__main__":
    main()
