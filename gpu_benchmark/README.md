# CPU vs GPU benchmark: open person detector on the same 6-stream workload

The main project measures how many streams an Intel CPU can handle with DL Streamer.
This folder runs the same kind of test on **CPU vs GPU** for an open model, on hardware
where DL Streamer isn't available (here an Apple M5 laptop, GPU through PyTorch MPS).

- **Model:** SSDLite320 MobileNetV3-Large, COCO weights (torchvision, BSD-3), person class, score threshold 0.5
- **Input:** the four videos in `../videos`, spread over **6 parallel streams**, decoded to 320×320 with ffmpeg
- **Swept:** inference batch size (1–16, frames batched across streams) and inference interval
  (detect every k-th frame, like `gvadetect inference-interval=k`)
- **Measured:** inference FPS, total FPS across streams, per-stream FPS (decode excluded)

## Results (Apple M5, torch 2.15, 5 s per point)

| Setup | Best batch | Inference FPS | Per-stream FPS (6 streams, every frame) |
|---|---|---|---|
| CPU | 4 | 41.6 | 6.9 |
| **GPU (MPS)** | 16 | **184.3** | **30.7** |

- **GPU is 4.4× faster than CPU** at the best batch size for each.
- With detection on every frame, the GPU keeps all 6 streams at ~30 FPS (real time). The CPU manages ~7 FPS per stream.
- Batching helps the GPU a lot (41 → 184 FPS from batch 1 → 16). The CPU peaks at batch 4–8 and drops at 16.
- At inference interval 3, the GPU serves 553 FPS across the 6 streams (92 FPS per stream).
  As in DL Streamer, the frames in between reuse the last boxes.

![CPU vs GPU](results/cpu_vs_gpu.png)

### The bottleneck wasn't the model

With torchvision's stock post-processing, the GPU only reached **17.6 FPS**. That's 1.6× the CPU,
even though the network alone runs at ~210 FPS on the GPU. The stock code loops over all 91 COCO
classes in Python and syncs with the CPU for every image. A person pipeline only needs one class,
so `PersonDetector` does top-k, box decoding and the threshold on the GPU, then runs NMS.
Detections per frame are the same in both modes (~0.33 persons/frame on these videos),
and GPU throughput goes up **10.5×** (17.6 → 184 FPS).

Raw numbers for both modes are in [`results/cpu_vs_gpu.json`](results/cpu_vs_gpu.json).

## Run it

```bash
pip install torch torchvision numpy matplotlib   # plus ffmpeg on PATH
python gpu_benchmark/cpu_vs_gpu_benchmark.py --streams 6 --seconds 5
```

It uses Apple MPS or CUDA when one is available and falls back to CPU-only otherwise.
