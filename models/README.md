# Trained models (run 4, the submitted model)

| File | What | Input → output |
|---|---|---|
| `plate_detector.pt` | YOLOv8n-pose plate detector (Ultralytics checkpoint) | 640 px frame → boxes, class `plate_1row` / `plate_2row`, 4 corners |
| `plate_detector.onnx` | the same, ONNX opset 17, for TensorRT (`tools/orin_bench.sh`) | `images` 1×3×640×640 |
| `reader.pt` | CNN+CTC plate reader (`anpr.models.PlateRecognizer`, 1.66 M parameters) | 1×32×256 grey crop → 64 steps × 37 classes |
| `reader.onnx` | the same, ONNX, dynamic batch, for TensorRT | `image` N×1×32×256 → `logits` N×64×37 |
| `vehicle_detector.pt` | **Experiment, not used by the pipeline.** YOLOv8n fine-tuned on IITM-HeTra: car, two-wheeler, three-wheeler, bus. It fails on cameras other than the one it learned from ([report, §6.5](../docs/report.md#65-vehicle-detector-on-indian-cctv)); the pipeline uses the COCO `yolov8n.pt`, which Ultralytics downloads | 640 px frame → boxes |

The plate detector is run 3's; the reader is run 4's, run 3's reader retrained on
crops cut with misplaced corners (report, §6.2). Test results are in
[`docs/results.md`](../docs/results.md). Training logs and metric files are in
[`runs/run3/`](../runs/run3) and [`runs/run4/`](../runs/run4).

How they were trained: [`docs/report.md`](../docs/report.md) §5, using
`notebooks/train_kaggle.ipynb` and, for the reader, `notebooks/reader_kaggle.ipynb`,
on a Tesla T4.

Training data: CCPD, synthetic and pasted Indian plates, the Kaggle and
Roboflow sets listed in the main README, and IITM-HeTra for the vehicle model.
The DCL set was not used. The YOLOv8 weights derive from Ultralytics models
(AGPL-3.0).
