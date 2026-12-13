"""Upload private datasets to Kaggle, start the training notebook, check on it.

Standard library and curl only. The API key is read from a private file
(``data/.kaggle_header``) and never printed. Datasets and notebook are private.

    python3 tools/kaggle_run.py upload data/kaggle_upload/anpr_code.zip anpr-code
    python3 tools/kaggle_run.py push | status | output
    python3 tools/kaggle_run.py push --run check   # tests, style and vehicle score only
    python3 tools/kaggle_run.py push --run video   # the video engine and its speed
    python3 tools/kaggle_run.py push --run reader  # the reader, retrained on misplaced corners
    python3 tools/kaggle_run.py push --run ui      # photos and videos, command line and page
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://www.kaggle.com/api/v1"
PUBLIC_DATA = (  # real Indian plates, see anpr.data.indian_real
    "suprabhosaha/indian-vehicle-number-plate-detection-dataset",
    "ankitbarai507/indian-vehicle-license-plates",
    "kp00011/indian-vehical-number-plate-ocr-labeled-dataset",
    "deepak242424/iitmhetra",  # vehicles on Indian CCTV, see anpr.train.vehicles
)
OPTIONAL_PRIVATE = ("anpr-extra", "anpr-run2")  # attached only once uploaded
# Each run is the private notebook anpr-<run>, made from notebooks/<run>_kaggle.ipynb.
RUNS = ("train", "check", "video", "reader", "ui")


def key() -> str:
    """The API key from the private header file."""
    return (ROOT / "data" / ".kaggle_header").read_text("utf-8").split("Bearer ")[1].strip()


def call(method: str, path: str, body: dict | None = None) -> tuple[int, object]:
    """One API request; return (HTTP status, parsed JSON or text)."""
    request = urllib.request.Request(
        f"{API}/{path}",
        None if body is None else json.dumps(body).encode(),
        method=method,
        headers={
            "Authorization": f"Bearer {key()}",
            "User-Agent": "anpr-edge",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            status, text = response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        status, text = error.code, error.read().decode("utf-8", "replace")
    try:
        return status, json.loads(text)
    except ValueError:
        return status, text[:400]


def username() -> str:
    """The account the key belongs to."""
    status, reply = call("GET", "hello")
    if status != 200 or not isinstance(reply, dict):
        raise SystemExit(f"the key was not accepted: HTTP {status}")
    return reply["userName"]


def upload(path: Path, slug: str, title: str) -> int:
    """Create (or add a version to) a private dataset holding one file."""
    owner = username()
    status, start = call(
        "POST",
        "blobs/upload",
        {
            "type": "dataset",
            "name": path.name,
            "contentLength": path.stat().st_size,
            "lastModifiedEpochSeconds": int(path.stat().st_mtime),
        },
    )
    if status != 200 or not isinstance(start, dict) or "createUrl" not in start:
        print(f"could not start the upload: HTTP {status} {start}", file=sys.stderr)
        return 1
    sent = subprocess.run(
        [
            "curl",
            "-sS",
            "--fail",
            "-o",
            "/dev/null",
            "-T",
            str(path),
            "-H",
            "Content-Type: application/octet-stream",
            "-w",
            "%{http_code} %{speed_upload}\\n",
            start["createUrl"],
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    print("sent:", sent.stdout.strip(), sent.stderr.strip()[-200:])
    if sent.returncode:
        return 1
    files = [{"token": start["token"]}]
    exists, _ = call("GET", f"datasets/status/{owner}/{slug}")
    if exists == 200:
        status, reply = call(
            "POST",
            f"datasets/create/version/{owner}/{slug}",
            {
                "versionNotes": time.strftime("update %Y-%m-%d %H:%M"),
                "files": files,
                "convertToCsv": False,
                "deleteOldVersions": False,
            },
        )
    else:
        status, reply = call(
            "POST",
            "datasets/create/new",
            {
                "title": title,
                "slug": slug,
                "ownerSlug": owner,
                "licenseName": "other",
                "isPrivate": True,
                "convertToCsv": False,
                "files": files,
            },
        )
    print(f"dataset {owner}/{slug}: HTTP {status} {reply}")
    failed = status != 200 or (isinstance(reply, dict) and reply.get("error"))
    return 1 if failed else 0


def push(run: str = "train") -> int:
    """Start a private GPU run of one of the notebooks."""
    owner = username()
    if run == "check":
        sources = [f"{owner}/anpr-code", f"{owner}/anpr-run3", "deepak242424/iitmhetra"]
    elif run in ("video", "ui"):
        sources = [f"{owner}/anpr-code", f"{owner}/anpr-models", *PUBLIC_DATA[:3]]
    elif run == "reader":
        sources = [f"{owner}/{s}" for s in ("anpr-data", "anpr-code", "anpr-models")]
        sources += PUBLIC_DATA[:3]
    else:
        extra = [
            f"{owner}/{slug}"
            for slug in OPTIONAL_PRIVATE
            if call("GET", f"datasets/status/{owner}/{slug}")[0] == 200
        ]
        print("optional datasets attached:", extra or "none")
        sources = [f"{owner}/anpr-data", f"{owner}/anpr-code", *extra, *PUBLIC_DATA]
    kernel = f"anpr-{run}"
    text = (ROOT / "notebooks" / f"{run}_kaggle.ipynb").read_text("utf-8")
    status, reply = call(
        "POST",
        "kernels/push",
        {
            "slug": f"{owner}/{kernel}",
            "newTitle": kernel,
            "text": text,
            "language": "python",
            "kernelType": "notebook",
            "isPrivate": True,
            "enableGpu": True,
            "enableTpu": False,
            "enableInternet": True,
            "machineShape": "NvidiaTeslaT4",
            "datasetDataSources": sources,
            "competitionDataSources": [],
            "kernelDataSources": [],
            "modelDataSources": [],
            "categoryIds": [],
        },
    )
    print(f"push: HTTP {status} {reply}")
    return 0 if status == 200 and isinstance(reply, dict) and not reply.get("error") else 1


def main() -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    up = commands.add_parser("upload")
    up.add_argument("path", type=Path)
    up.add_argument("slug")
    ready = commands.add_parser("dataset-status")
    ready.add_argument("slug")
    for name in ("push", "status", "output"):
        commands.add_parser(name).add_argument(
            "--run", choices=RUNS, default="train", help="which notebook"
        )
    args = parser.parse_args()
    if args.command == "upload":
        return upload(args.path, args.slug, args.slug)
    if args.command == "push":
        return push(args.run)
    owner = username()
    if args.command == "dataset-status":
        print(*call("GET", f"datasets/status/{owner}/{args.slug}"))
        return 0
    query = f"userName={owner}&kernelSlug=anpr-{args.run}"
    print(*call("GET", f"kernels/{args.command}?{query}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
