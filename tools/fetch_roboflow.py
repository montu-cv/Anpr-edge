"""Download Roboflow Universe datasets in YOLOv8 format (standard library only).

Usage::

    echo 'YOUR_PRIVATE_API_KEY' > data/.roboflow_key     # never commit or paste it
    python3 tools/fetch_roboflow.py workspace/project[/version] ...

For each project the script reads the project details, picks the requested or
latest version, asks Roboflow for a YOLOv8 export, downloads the zip into
``data/roboflow/<workspace>__<project>__v<version>/`` and writes
``manifest.json`` there with the source URL, version, image count and the
licence Roboflow reports. Projects whose reported licence is not in
``--allow-licences`` are skipped, so nothing with an unknown or restrictive
licence lands in training data by accident.

The key is read from the file and never printed; URLs are logged without it.
Archives are treated as untrusted: every member path is checked before
extraction so nothing is written outside the target folder.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

API = "https://api.roboflow.com"
DEFAULT_LICENCES = ("CC BY 4.0", "Public Domain", "CC0 1.0", "MIT")


def _get_json(url: str, key: str) -> dict:
    query = urllib.parse.urlencode({"api_key": key})
    request = urllib.request.Request(f"{url}?{query}", headers={"User-Agent": "anpr-edge"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 429:  # rate limited: wait and try once more
            time.sleep(30)
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        raise RuntimeError(f"{url}: HTTP {error.code}") from None


def _licence(details: dict) -> str:
    """The licence string Roboflow reports, wherever it appears."""
    project = details.get("project", {})
    for holder in (project, details):
        for field in ("license", "licence"):
            if isinstance(holder.get(field), str) and holder[field]:
                return holder[field]
    return "unknown"


def augmentation_cost(version: dict) -> tuple[int, int, int]:
    """Lower is closer to the original photos: (copies per image, flips, stretched)."""
    augmentation = version.get("augmentation") or {}
    copies = int((augmentation.get("image") or {}).get("versions") or 1)
    flips = int(bool(augmentation.get("flip")))
    resize = (version.get("preprocessing") or {}).get("resize") or {}
    stretched = int(str(resize.get("format", "")).lower().startswith("stretch"))
    return copies, flips, stretched


def least_augmented(versions: list[dict]) -> dict:
    """The version with the fewest augmented copies (then the latest one)."""
    return min(
        versions, key=lambda v: (augmentation_cost(v), -int(str(v["id"]).rsplit("/", 1)[-1]))
    )


def safe_extract(archive: Path, target: Path) -> int:
    """Extract ``archive`` into ``target``, refusing paths that escape it."""
    root = target.resolve()
    count = 0
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            destination = (target / member.filename).resolve()
            if root != destination and root not in destination.parents:
                raise RuntimeError(f"unsafe path in archive: {member.filename!r}")
        for member in bundle.infolist():
            bundle.extract(member, target)
            count += 1
    return count


def fetch(spec: str, key: str, out_root: Path, licences: tuple[str, ...]) -> Path | None:
    """Download one ``workspace/project[/version]``; return its folder or None if skipped."""
    parts = spec.strip("/").split("/")
    if len(parts) not in (2, 3):
        raise ValueError(f"expected workspace/project[/version], got {spec!r}")
    workspace, project = parts[0], parts[1]
    details = _get_json(f"{API}/{workspace}/{project}", key)
    licence = _licence(details)
    versions = details.get("versions", [])
    if len(parts) == 3:
        version = parts[2]
    elif versions:
        version = str(least_augmented(versions)["id"]).rsplit("/", 1)[-1]
    else:
        print(f"skip {spec}: no versions", file=sys.stderr)
        return None
    if licence not in licences:
        print(f"skip {spec}: licence {licence!r} is not in {list(licences)}", file=sys.stderr)
        return None
    export_url = f"{API}/{workspace}/{project}/{version}/yolov8"
    for _ in range(30):  # Roboflow may need time to generate the export
        export = _get_json(export_url, key).get("export", {})
        if export.get("link"):
            break
        time.sleep(10)
    else:
        raise RuntimeError(f"{export_url}: export not ready after 5 minutes")
    target = out_root / f"{workspace}__{project}__v{version}"
    target.mkdir(parents=True, exist_ok=False)
    archive = target / "export.zip"
    request = urllib.request.Request(export["link"], headers={"User-Agent": "anpr-edge"})
    with urllib.request.urlopen(request, timeout=600) as response, archive.open("wb") as sink:
        while chunk := response.read(1 << 20):
            sink.write(chunk)
    files = safe_extract(archive, target / "yolov8")
    archive.unlink()
    version_info = next((v for v in versions if str(v.get("id", "")).endswith(f"/{version}")), {})
    manifest = {
        "source": f"https://universe.roboflow.com/{workspace}/{project}/dataset/{version}",
        "workspace": workspace,
        "project": project,
        "version": version,
        "licence": licence,
        "images": version_info.get("images"),
        "classes": details.get("project", {}).get("classes"),
        "version_info": {
            k: version_info.get(k) for k in ("preprocessing", "augmentation", "splits", "created")
        },
        "files": files,
        "downloaded": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{spec}: version {version}, licence {licence}, {files} files -> {target}")
    return target


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("projects", nargs="+", help="workspace/project[/version]")
    parser.add_argument("--key-file", type=Path, default=Path("data/.roboflow_key"))
    parser.add_argument("--out", type=Path, default=Path("data/roboflow"))
    parser.add_argument("--allow-licences", nargs="+", default=list(DEFAULT_LICENCES))
    args = parser.parse_args(argv)
    if not args.key_file.is_file():
        print(f"error: put your Roboflow API key in {args.key_file}", file=sys.stderr)
        return 2
    key = args.key_file.read_text(encoding="utf-8").strip()
    failures = 0
    for spec in args.projects:
        try:
            fetch(spec, key, args.out, tuple(args.allow_licences))
        except (RuntimeError, ValueError, OSError) as error:
            failures += 1
            print(f"error: {spec}: {error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
