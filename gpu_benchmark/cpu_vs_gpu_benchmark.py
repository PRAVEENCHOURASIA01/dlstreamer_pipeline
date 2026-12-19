"""CPU vs GPU throughput benchmark for an open person detector, on this repo's videos.

Extends the DL Streamer CPU study (multistream_runner.py) to GPU, on hardware where
DL Streamer is unavailable (e.g. Apple Silicon). The method mirrors the original:

  * N parallel streams (default 6), frames from the videos in ../videos
  * sweep inference batch size  (frames from different streams batched together)
  * sweep inference interval    (detector runs on every k-th frame, like
                                 gvadetect inference-interval=k)
  * report inference FPS, total FPS across streams and per-stream FPS

Model: torchvision SSDLite320 MobileNetV3-Large, COCO weights (open, BSD-3),
       person class only, score threshold 0.5. Two post-processing modes are
       measured: torchvision's generic 91-class one, and a person-only one
       that stays on the device (PersonDetector).
GPU:   Apple MPS if available, else CUDA. Decode is done up front with ffmpeg,
       so the numbers are model throughput (pre-process + network + NMS).

Usage:  python gpu_benchmark/cpu_vs_gpu_benchmark.py [--streams 6] [--seconds 5]
"""
import argparse, json, platform, subprocess, time
from pathlib import Path

import numpy as np
import torch, torchvision
from torchvision.models.detection import (ssdlite320_mobilenet_v3_large,
                                          SSDLite320_MobileNet_V3_Large_Weights)

ROOT = Path(__file__).resolve().parent.parent
VIDEOS = sorted((ROOT / "videos").glob("*.mp4"))
OUT = Path(__file__).resolve().parent / "results"
SIZE = 320
PERSON = 1
LABEL = {"cpu": "CPU", "mps": "GPU (Apple MPS)", "cuda": "GPU (CUDA)"}


def decode(path, n_frames, offset_s=0.0):
    """Decode n_frames RGB frames at SIZExSIZE with ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-ss", str(offset_s), "-i", str(path),
           "-vf", f"scale={SIZE}:{SIZE}", "-frames:v", str(n_frames),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    arr = np.frombuffer(raw, np.uint8).reshape(-1, SIZE, SIZE, 3)
    return torch.from_numpy(arr.copy()).permute(0, 3, 1, 2).float().div_(255)


def load_streams(n_streams, n_frames):
    streams = []
    for i in range(n_streams):
        video = VIDEOS[i % len(VIDEOS)]
        offset = 5.0 * (i // len(VIDEOS))  # reused videos start at a different point
        streams.append(decode(video, n_frames, offset))
    return streams


class PersonDetector(torch.nn.Module):
    """SSDLite network + person-only post-processing that stays on the device.

    torchvision's generic SSD post-processing loops over all 91 COCO classes in
    Python and syncs with the host per image, which caps GPU throughput. A person
    pipeline (like person-detection-retail-0013 in DL Streamer) only needs one class.
    """

    def __init__(self, ssd, score_thresh=0.5, nms_thresh=0.55, top_k=200):
        super().__init__()
        self.ssd, self.score_thresh, self.nms_thresh, self.top_k = ssd, score_thresh, nms_thresh, top_k
        self.anchors = None

    def forward(self, images):
        x = (torch.stack(images) - 0.5) / 0.5            # SSDLite normalisation, input already 320x320
        feats = list(self.ssd.backbone(x).values())
        head = self.ssd.head(feats)
        if self.anchors is None:
            from torchvision.models.detection.image_list import ImageList
            il = ImageList(x[:1], [(SIZE, SIZE)])
            self.anchors = self.ssd.anchor_generator(il, [f[:1] for f in feats])[0]
        scores = head["cls_logits"].softmax(-1)[..., PERSON]          # (B, A)
        top_s, top_i = scores.topk(self.top_k, dim=1)                 # fixed size, no host sync
        reg = torch.gather(head["bbox_regression"], 1, top_i[..., None].expand(-1, -1, 4))
        boxes = self.ssd.box_coder.decode_single(reg.reshape(-1, 4), self.anchors[top_i.reshape(-1)])
        boxes = boxes.reshape(len(images), self.top_k, 4).clamp(0, SIZE)
        out = []
        for b in range(len(images)):
            keep = top_s[b] > self.score_thresh
            bx, sc = boxes[b][keep], top_s[b][keep]
            k = torchvision.ops.nms(bx, sc, self.nms_thresh)
            out.append({"boxes": bx[k], "scores": sc[k], "labels": torch.full_like(k, PERSON)})
        return out


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def bench(model, dev, streams, batch, seconds):
    frames = [s.to(dev) for s in streams]
    n_streams, n_frames = len(frames), min(len(s) for s in frames)
    cursor = 0

    def next_batch():
        nonlocal cursor
        out = []
        for _ in range(batch):  # round-robin across streams, like a batching server
            s, f = cursor % n_streams, (cursor // n_streams) % n_frames
            out.append(frames[s][f])
            cursor += 1
        return out

    persons = 0
    with torch.inference_mode():
        for _ in range(3):
            model(next_batch())
        sync(dev)
        done, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            dets = model(next_batch())
            persons += sum(int((d["labels"] == PERSON).sum()) for d in dets)
            done += batch
        sync(dev)
        dt = time.perf_counter() - t0
    return done / dt, persons / max(done, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--batches", default="1,2,4,8,16")
    ap.add_argument("--intervals", default="1,2,3")
    args = ap.parse_args()
    batches = [int(b) for b in args.batches.split(",")]
    intervals = [int(k) for k in args.intervals.split(",")]

    gpu = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else None
    devices = ["cpu"] + ([gpu] if gpu else [])
    print(f"videos: {[v.name for v in VIDEOS]}  devices: {devices}")
    streams = load_streams(args.streams, 120)

    runs = []
    for mode in ["person", "generic"]:
      for dev in devices:
        ssd = ssdlite320_mobilenet_v3_large(
            weights=SSDLite320_MobileNet_V3_Large_Weights.COCO_V1, score_thresh=0.5).eval()
        model = (PersonDetector(ssd) if mode == "person" else ssd).to(dev).eval()
        for b in batches:
            fps, ppf = bench(model, dev, streams, b, args.seconds)
            print(f"{mode:7s} {dev:4s} batch={b:3d} infer_fps={fps:7.1f} persons/frame={ppf:.2f}", flush=True)
            for k in intervals:
                total = fps * k
                runs.append({"postprocess": mode, "device": dev, "batch": b, "interval": k, "infer_fps": round(fps, 1),
                             "total_fps": round(total, 1),
                             "per_stream_fps": round(total / args.streams, 1),
                             "persons_per_frame": round(ppf, 2)})

    meta = {"model": "SSDLite320 MobileNetV3-Large (COCO, torchvision)", "streams": args.streams,
            "videos": [v.name for v in VIDEOS], "torch": torch.__version__,
            "torchvision": torchvision.__version__, "machine": platform.platform(),
            "processor": platform.processor(), "gpu": gpu, "seconds_per_point": args.seconds}
    OUT.mkdir(exist_ok=True)
    (OUT / "cpu_vs_gpu.json").write_text(json.dumps({"meta": meta, "runs": runs}, indent=1))
    person = [r for r in runs if r["postprocess"] == "person"]
    generic = [r for r in runs if r["postprocess"] == "generic"]
    plot(person, devices, batches, args.streams)
    print("\n== torchvision generic post-processing (91 classes) ==")
    summary(generic, devices)
    print("\n== person-only on-device post-processing ==")
    summary(person, devices)


def best(runs, dev, interval):
    return max((r for r in runs if r["device"] == dev and r["interval"] == interval),
               key=lambda r: r["infer_fps"])


def summary(runs, devices):
    print("\nBest configuration per device (interval=1):")
    for dev in devices:
        r = best(runs, dev, 1)
        print(f"  {dev}: batch={r['batch']} infer_fps={r['infer_fps']} per_stream={r['per_stream_fps']}")
    if len(devices) == 2:
        c, g = best(runs, "cpu", 1), best(runs, devices[1], 1)
        print(f"  GPU vs CPU speed-up (best vs best): {g['infer_fps'] / c['infer_fps']:.1f}x")
        kmax = max(r["interval"] for r in runs)
        gk = best(runs, devices[1], kmax)
        print(f"  GPU total at interval={kmax}: {gk['total_fps']} FPS over the streams "
              f"({gk['per_stream_fps']} FPS per stream)")


def plot(runs, devices, batches, n_streams):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for dev in devices:
        ys = [next(r["infer_fps"] for r in runs if r["device"] == dev and r["batch"] == b and r["interval"] == 1)
              for b in batches]
        ax[0].plot(batches, ys, marker="o", label=LABEL.get(dev, dev))
    ax[0].set(xscale="log", xticks=batches, xticklabels=batches, xlabel="batch size",
              ylabel="inference FPS", title="Throughput vs batch size")
    ax[0].legend()
    ks = sorted({r["interval"] for r in runs})
    w = 0.8 / len(devices)
    for i, dev in enumerate(devices):
        ys = [best(runs, dev, k)["per_stream_fps"] for k in ks]
        ax[1].bar([k + (i - (len(devices) - 1) / 2) * w for k in ks], ys, w, label=LABEL.get(dev, dev))
    ax[1].set(xticks=ks, xlabel="inference interval (detect every k-th frame)",
              ylabel=f"per-stream FPS ({n_streams} streams)", title="Per-stream FPS, best batch")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "cpu_vs_gpu.png", dpi=130)


if __name__ == "__main__":
    main()
