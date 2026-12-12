#!/bin/sh
# Report on every dataset found under /data (./data on the host); reports go to /reports.
#   /data/ccpd/CCPD2019                    CCPD (with its splits/ folder if present)
#   /data/indian_real/raw/<kaggle slug>/x  the three real Indian sets (tools/get_data.sh)
#   /data/indian_real/raw/iitmhetra/x      IITM-HeTra (vehicles)
#   /data/extra                            output of `anpr.data.extra_plates collect`
# With none of them, a 20-image generated fixture shows that the pipeline works.
# Pass arguments to run `"$PY" -m anpr.data.eda ...` directly instead.
set -eu
PY=${PYTHON:-python}
# In the container, carry on as the owner of ./reports: any user can then run this
# without settings, and the reports belong to them rather than to root.
if [ "$(id -u)" = 0 ] && [ -d "${OUT:-/reports}" ] && command -v setpriv >/dev/null; then
    owner=$(stat -c %u "${OUT:-/reports}")
    group=$(stat -c %g "${OUT:-/reports}")
    if [ "$owner" != 0 ]; then
        exec setpriv --reuid "$owner" --regid "$group" --clear-groups sh "$0" "$@"
    fi
fi
if [ "$#" -gt 0 ]; then
    exec "$PY" -m anpr.data.eda "$@"
fi
DATA=${DATA:-/data}
OUT=${OUT:-/reports}
RAW=$DATA/indian_real/raw
found=0

base=$(find "$DATA/ccpd" -maxdepth 4 -type d -name ccpd_base 2>/dev/null | head -1 || true)
if [ -n "$base" ]; then
    root=$(dirname "$base")
    set -- ccpd --root "$root" --out "$OUT/eda-ccpd.html"
    [ -d "$root/splits" ] && set -- "$@" --split-dir "$root/splits"
    "$PY" -m anpr.data.eda "$@"
    found=1
fi

set --
if [ -d "$RAW/indian-vehicle-number-plate-detection-dataset/x" ] &&
   [ -d "$RAW/indian-vehicle-license-plates/x" ] &&
   [ -d "$RAW/indian-vehical-number-plate-ocr-labeled-dataset/x" ]; then
    dcl=""
    [ -d "$DATA/dcl_indian/Annotations" ] && dcl="--dcl $DATA/dcl_indian"
    # shellcheck disable=SC2086
    "$PY" -m anpr.data.indian_real --bundle "${BUNDLE:-/tmp/bundle}" \
        --suprabhosaha "$RAW/indian-vehicle-number-plate-detection-dataset/x" \
        --ankitbarai507 "$RAW/indian-vehicle-license-plates/x" \
        --kp00011 "$RAW/indian-vehical-number-plate-ocr-labeled-dataset/x" $dcl
    set -- --bundle "${BUNDLE:-/tmp/bundle}"
fi
[ -d "$RAW/iitmhetra/x" ] && set -- "$@" --hetra "$RAW/iitmhetra/x"
[ -f "$DATA/extra/boxes.tsv" ] && set -- "$@" --extra "$DATA/extra"
if [ "$#" -gt 0 ]; then
    "$PY" -m anpr.data.eda indian "$@" --out "$OUT/eda-indian.html"
    found=1
fi

if [ "$found" = 0 ]; then
    echo "No dataset under /data: reporting on a generated fixture (run tools/get_data.sh first)."
    "$PY" -m anpr.data.eda fixture --root /tmp/fixture
    "$PY" -m anpr.data.eda ccpd --root /tmp/fixture --out "$OUT/eda-fixture.html"
fi
