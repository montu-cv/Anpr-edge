#!/usr/bin/env bash
# Download the public datasets into ./data, in the layout docker/eda.sh and the
# bundle builders expect. Needs curl, unzip, tar and xz, and a Kaggle API token:
#   export KAGGLE_API_TOKEN=...          (Kaggle > Settings > API > Generate New Token)
#   or ~/.kaggle/kaggle.json             ({"username": ..., "key": ...})
# Optional: data/.roboflow_key (your Roboflow key) adds the extra plate photos.
#
#   tools/get_data.sh            # everything (CCPD is 13 GB, ~30 GB extracted)
#   tools/get_data.sh --no-ccpd  # only the Indian sets and IITM-HeTra (~1 GB)
#
# DCL (evaluation only, CC BY-NC-ND) is not fetched here: see the README.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=data
RAW=$DATA/indian_real/raw
mkdir -p "$RAW"

auth=()
if [[ -n "${KAGGLE_API_TOKEN:-}" ]]; then
    auth=(-H "Authorization: Bearer $KAGGLE_API_TOKEN")
elif [[ -f ~/.kaggle/kaggle.json ]]; then
    user=$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])')
    key=$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["key"])')
    auth=(-u "$user:$key")
else
    echo "Set KAGGLE_API_TOKEN or create ~/.kaggle/kaggle.json first." >&2
    exit 1
fi

# kaggle OWNER/SLUG TARGET: download and unzip one dataset into TARGET/x.
kaggle() {
    local ref=$1 target=$2
    if [[ -d "$target/x" ]]; then
        echo "have $ref"
        return
    fi
    echo "downloading $ref"
    mkdir -p "$target"
    curl -fL --retry 3 "${auth[@]}" -o "$target.zip" \
        "https://www.kaggle.com/api/v1/datasets/download/$ref"
    unzip -q "$target.zip" -d "$target/x"
    rm "$target.zip"
}

kaggle suprabhosaha/indian-vehicle-number-plate-detection-dataset \
    "$RAW/indian-vehicle-number-plate-detection-dataset"
kaggle ankitbarai507/indian-vehicle-license-plates "$RAW/indian-vehicle-license-plates"
kaggle kp00011/indian-vehical-number-plate-ocr-labeled-dataset \
    "$RAW/indian-vehical-number-plate-ocr-labeled-dataset"
kaggle deepakat002/indian-vehicle-number-plate-yolo-annotation \
    "$RAW/indian-vehicle-number-plate-yolo-annotation"
kaggle paneraghanshyam/gujarat-vehicle-number-plates-yolo-ready \
    "$RAW/gujarat-vehicle-number-plates-yolo-ready"
kaggle deepak242424/iitmhetra "$RAW/iitmhetra"

if [[ "${1:-}" != "--no-ccpd" && ! -d $DATA/ccpd/CCPD2019 ]]; then
    kaggle hrishirajdevsarmah/ccpd2019 "$DATA/ccpd_download"   # MIT, the official archive
    mkdir -p $DATA/ccpd
    tar -xJf "$DATA/ccpd_download/x/CCPD2019.tar.xz" -C $DATA/ccpd
    rm -rf "$DATA/ccpd_download"
fi

if [[ -f $DATA/.roboflow_key ]]; then
    grep -v '^#' configs/roboflow_projects.txt | while read -r project; do
        python3 tools/fetch_roboflow.py "$project" || echo "skipped $project"
    done
    PYTHONPATH=src python3 -m anpr.data.extra_plates collect --out $DATA/extra \
        --roboflow $DATA/roboflow \
        --yolo "deepakat002=$RAW/indian-vehicle-number-plate-yolo-annotation/x" \
               "gujarat=$RAW/gujarat-vehicle-number-plates-yolo-ready/x/Gujarat_Vehicle_Dataset" \
        --ban "$RAW/indian-vehicle-number-plate-detection-dataset/x/dataset/input_images" \
              "$RAW/indian-vehicle-license-plates/x/images"
fi
echo "Data ready in $DATA. Next: docker compose run --rm eda"
