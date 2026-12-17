"""Download and unpack the ChromoScaf weights into models/.

python download_weights.py                    # download from the Zenodo data record (ZENODO_RECORD below)
python download_weights.py --url URL          # another location holding the archive (URL of the folder, without file name)
python download_weights.py --from-dir FOLDER  # archive already downloaded into FOLDER
The archive and every unpacked file are checked against weights_md5.json.
"""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

# Record number of the Zenodo data record that holds ChromoScaf_weights_v1.0.0.zip (the number after /records/ in the record URL).
# It is set when the record is published; until then use --from-dir or --url.
ZENODO_RECORD = "25017398"  # https://doi.org/10.5281/zenodo.25017398
ROOT = Path(__file__).resolve().parent


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def url_of(name, base):
    if base:
        return f"{base.rstrip('/')}/{name}"
    if ZENODO_RECORD == "TO_BE_FILLED":
        sys.exit("ZENODO_RECORD is not set in download_weights.py; use --url or --from-dir.")
    return f"https://zenodo.org/records/{ZENODO_RECORD}/files/{name}?download=1"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="folder URL holding the archive (default: the Zenodo data record)")
    ap.add_argument("--from-dir", help="folder holding the downloaded archive")
    ap.add_argument("--dest", default=str(ROOT), help="folder into which models/ is unpacked (default: the repository folder)")
    a = ap.parse_args()
    table = json.load(open(ROOT / "weights_md5.json", encoding="utf-8"))
    dest = Path(a.dest)
    tmp = dest / "models" / "_download"
    tmp.mkdir(parents=True, exist_ok=True)
    for name, info in table["files"].items():
        if a.from_dir:
            p = Path(a.from_dir) / name
        else:
            p = tmp / name
            if not p.exists() or md5(p) != info["md5"]:
                print(f"downloading {name} ({info['size'] / 1e6:.0f} MB)...")
                urllib.request.urlretrieve(url_of(name, a.url), p)
        if md5(p) != info["md5"]:
            sys.exit(f"{name}: MD5 mismatch ({md5(p)} != {info['md5']}); download again.")
        with zipfile.ZipFile(p) as z:
            z.extractall(dest)
        print(f"{name}: MD5 OK, unpacked into {dest / 'models'}")
    shutil.rmtree(tmp, ignore_errors=True)
    for name, files in table["contents"].items():
        for rel, h in files.items():
            if md5(dest / rel) != h:
                sys.exit(f"{rel}: MD5 mismatch after unpacking")
    print("Done. Test the installation with: python self_test.py")


if __name__ == "__main__":
    main()
