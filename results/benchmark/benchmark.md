Host: macOS-26.5.2-arm64-arm-64bit | CPU: arm | imgsz 640 | 60 iters

| Model | Device | Size (MB) | gzip (MB) | Inference (ms) | End-to-end (ms) | FPS (e2e) |
|---|---|---:|---:|---:|---:|---:|
| yolo11n.pt | cpu | 5.6 | 5.0 | 33.8 | 34.9 | 28.7 |
| yolo11n.pt | mps | 5.6 | 5.0 | 12.0 | 14.2 | 70.6 |
| yolo11n.onnx | cpu | 10.7 | 9.3 | 34.4 | 37.3 | 26.8 |
| yolo11n_int8_static.onnx | cpu | 3.3 | 2.3 | 23.5 | 26.3 | 38.1 |
| yolo11n_int8_dynamic.onnx | cpu | 3.1 | 1.9 | 40.3 | 43.2 | 23.2 |
| yolo11n_pruned30.pt | cpu | 5.6 | 4.3 | 30.8 | 31.8 | 31.4 |
| yolo11n_pruned30.pt | mps | 5.6 | 4.3 | 12.4 | 14.8 | 67.7 |
| yolov8n.pt | cpu | 6.5 | 6.0 | 32.3 | 33.3 | 30.0 |
| yolov8n.pt | mps | 6.5 | 6.0 | 15.5 | 18.5 | 54.2 |
| yolo11s.pt | cpu | 19.3 | 17.7 | 66.7 | 67.8 | 14.8 |
| yolo11s.pt | mps | 19.3 | 17.7 | 19.2 | 21.2 | 47.1 |
