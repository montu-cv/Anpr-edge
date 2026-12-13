# Running videos and photos

Two ways to run the pipeline on your own files:

- **the web page**, for trying it out: add files, press Start, watch the events;
- **the command line**, for batches: the same results written to a folder.

Both use the same models and give the same events.

## 1. Start the page

Choose one of these. Both serve the page at **http://127.0.0.1:8000**, on this machine only.

**With Docker (no setup; CPU only, so slower than real time).** From the repository root:

```bash
docker compose up --build demo      # the first build downloads PyTorch, a few minutes
```

Stop it with Ctrl+C. Use `DEMO_PORT=8080 docker compose up demo` if port 8000 is taken.

Only the first build needs the internet (PyTorch and the other libraries, a few hundred MB, and the COCO
model). After that, `--build` after a code change reuses them, and the running page
needs no internet at all.

**With Python (uses an NVIDIA GPU when there is one).** From the repository root:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu  # or the CUDA build
pip install "ultralytics>=8.3,<9" "av>=12"   # av: PyAV, for videos OpenCV cannot read
export PYTHONPATH=src
python -m anpr.video.ui              # --port 8080 to change the port
```

The first run downloads the COCO vehicle detector (`yolov8n.pt`, 6 MB). Once a run
starts, the page shows where the models run, for example "GPU: Tesla T4, FP16" or
"CPU, 8 threads".

## 2. Use the page

1. **Add files.** Click *Videos or photos* and pick one or more files. You can add more
   files before you press Start:
   - up to **4 videos**, each treated as its own camera, of **any length and format**
     that FFmpeg can decode, such as `.mp4 .avi .mkv .mov .ts .flv`, in upper or lower
     case. OpenCV reads the video; if it cannot open it, or decodes no frame in the first
     30 seconds (some recorders' AVI exports), PyAV, with its own FFmpeg, reads it instead;
   - up to **100 photos** (`.jpg .jpeg .png .bmp .webp .tif`);
   - videos and photos can be mixed;
   - the only size limit is free disk space: 1 GB is always kept free.

   A file that cannot be opened (cut short, or a codec FFmpeg does not know) gets one
   *Needs review* row, "cannot open", and the other files carry on.

   No files to hand? Press **Use the sample video**: a short clip made from held-out
   test photos whose plates are known (see [`samples/README.md`](../samples/README.md)).
2. **Optional: Watchlist.** Plates to alert on, separated by commas, for example
   `MH12AB1234, DL3CAB1234`. Spaces and lower case don't matter.
3. **Optional: Frames.** *Every 2nd* or *Every 5th* frame runs faster; use one of them
   on a CPU. Photos are always read in full.
4. **Press Start.** Photos are read first and all appear under one tile, *all photos*.
   The videos then run together, one tile per camera, with the live picture, the
   frame rate and how far it has got, for example "3:10 of 20:00".
5. **Read the events.** Each row has the picture saved as evidence, the plate, the camera
   or file name, when it was seen, the vehicle type, a score and the reason.
   **Download CSV** saves the table.
6. **Stop** ends a run early and keeps the events found so far. **Clear** removes the
   files and events to start again.

Uploaded files are kept in a temporary folder, which is deleted when the page's server
stops. The page has no login, so don't open its port to a network.

## 3. What the events mean

| Event | Video (one per vehicle, once it has left the picture) | Photo (one per plate) |
|---|---|---|
| `plate_read` | At least 3 reads, 60% of them agree, and the plate fits an Indian plate format | The plate fits an Indian plate format |
| `watchlist_match` | The plate is on the watchlist | The same |
| `needs_review` | Plates were read, but the rule above was not met | The plate does not fit a format, or could not be read |
| `no_plate_read` | A large enough vehicle passed and no plate was read | No plate was found in the photo |

**Score.** For a video, the share of frames that agree on the plate. For a photo, the
reader's own confidence. A photo is read only once, with no other frames to compare, so
it is accepted only if it fits a plate format; check `needs_review` photos by eye.

A `no_plate_read` can be a missed plate, not only a vehicle without one, so look at
its picture.

## 4. The same from the command line

```bash
python -m anpr.video --input gate1.mp4 gate2.mp4 car1.jpg car2.jpg --out out/run \
    --watchlist MH12AB1234 --every 2
python -m anpr.video --input photos/*.jpg --out out/photos --no-video   # photos only
```

Each video is one camera; photos are read first. The output folder holds:

- `events.csv`: one row per vehicle in a video and one per plate in a photo, the same
  columns as the page's CSV;
- `evidence/`: one picture per event;
- `<camera>.mp4`: one annotated video per camera, and `<photo>.jpg`, an annotated copy
  of each photo, both left out with `--no-video`;
- `speed.json`: frames processed, frame rate and time per stage.

In Docker, mount your files and run the same command:

```bash
docker compose run --rm -v "$PWD/my_files:/in:ro" -v "$PWD/out:/out" demo \
    python -m anpr.video --input /in/gate1.mp4 /in/car1.jpg --out /out/run
```

`out/` must be writable by anyone, as the container runs as user `nobody`
(`chmod 777 out` before the first run).

## 5. What to expect

- **Long videos.** Frames are decoded as they are needed, so memory does not grow with
  length; only the time does. On a CPU, choose *Every 5th* frame for long files.
- **Speed.** The page and the command line use the PyTorch models and decode the
  videos on the CPU. On a Tesla T4 with 4 CPU threads, decoding is the limit: about
  4 cameras at 25 fps, as measured with TensorRT; the PyTorch models alone keep up
  with 8 ([report §7.4](report.md#74-how-many-cameras-tesla-t4)). Without a GPU it is
  much slower (not measured here; the page shows the frame rate), which is what
  *Every 5th* is for.
- **Accuracy.** On the known-plates clip, 74% of vehicles get the right plate, and 98%
  of accepted plates are right (measured with the run 3 reader; [report §6.6](report.md#66-video)).
  On 52 held-out real photos (run 4 reader), 75% are read right, and 81% of the
  plates accepted from a photo are right ([report §6.6](report.md#66-video)): a
  single read is less certain than a vote over many frames, so check photo reads
  against their picture, starting with the lowest scores. Plates that are small, at
  a steep angle or blurred are the usual failures
  ([report §6.4](report.md#64-failure-analysis)).
- **Vehicle detector.** Vehicles are found with the general COCO model, not the one
  fine-tuned on a single camera, which fails on other views (report §6.6).

## 6. If something goes wrong

| What you see | What to do |
|---|---|
| `no configuration file provided` from Docker | Run the command from the repository root, where `docker-compose.yml` is |
| The page has no photo option, or says "Agreement" in place of "Score" | The image is older than the photo support: rebuild with `docker compose up --build demo` |
| "The server did not answer. Is it still running?" | The server stopped: look at the terminal where you started it, then start it again |
| A *Needs review* row, "cannot open: an incomplete file or a format that cannot be read" | The file is cut short (often an interrupted download), or neither OpenCV nor PyAV can decode it: check that it plays in a video player, download it again, or convert it, e.g. `ffmpeg -i in.dav -c:v libx264 out.mp4` |
| "not enough disk space for …" | Free some space, or use the command line, which reads the file where it is |
| Port 8000 already in use | `DEMO_PORT=8080 docker compose up demo`, or `python -m anpr.video.ui --port 8080` |
| Very slow on a CPU | Choose *Every 5th* frame, or use a machine with an NVIDIA GPU |
