# 🎯 Object Detection & Tracking — CodeAlpha Task 4

> CodeAlpha AI Internship · Task 4  
> Real-time object detection and tracking using YOLO26 + ByteTrack

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/YOLO26-Ultralytics-FF6B35?logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PC9zdmc+)](https://ultralytics.com)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)

---

## Demo

> 🎬 **Supports:** webcam · video file · HTTP/RTSP stream · YouTube URL

---

## Overview

Real-time object detection and multi-object tracking pipeline built on **YOLO26** (Ultralytics, January 2026) and **ByteTrack**.

Each detected object receives a persistent **tracking ID** that stays consistent across frames, with a **motion trail** drawn to visualize its path. The terminal displays a live stats table (classes, counts, active IDs, FPS) using **Rich**.

---

## How it works

```
Video frame (webcam / file / stream)
        │
        ▼
YOLO26 detection
(single forward pass → bounding boxes + class labels + confidence)
        │
        ▼
ByteTrack
(IoU matching + Kalman filter → persistent track IDs across frames)
        │
        ▼
draw_detections()
(bounding box + label + #ID + motion trail per object)
        │
        ▼
OpenCV window (real-time display) + optional .mp4 save
```

### YOLO26

YOLO26 (released January 2026) is the latest Ultralytics model. It introduces:
- **NMS-free end-to-end inference** — no Non-Maximum Suppression post-processing
- **DFL-free head** — lighter detection head, faster on CPU and edge devices
- **43% faster CPU inference** vs YOLO11 nano

### ByteTrack

ByteTrack associates YOLO detections across frames using IoU (Intersection over Union) and a Kalman filter for position prediction. It uses both high- and low-confidence detections for matching, recovering tracks during partial occlusions.

### Motion trails

Each tracked object leaves a colored trail showing its last 30 positions. The trail fades from bright (recent) to dim (older), giving an immediate visual sense of direction and speed.

---

## Project Structure

```
CodeAlpha_Object_Detection/
├── detect.py          ← main CLI script
├── requirements.txt
├── .gitignore
└── README.md
```

Model weights (`.pt`) are **not committed** — they download automatically from Ultralytics on first run.

---

## Quickstart

### Install

```bash
git clone https://github.com/Tahsine/CodeAlpha_Object_Detection
cd CodeAlpha_Object_Detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Run

```bash
# Webcam (default)
python detect.py --source 0

# Video file + save annotated output
python detect.py --source video.mp4 --save

# HTTP / RTSP stream
python detect.py --source rtsp://192.168.1.1/stream

# YouTube URL (requires yt-dlp — already in requirements.txt)
python detect.py --source "https://youtu.be/..." --youtube

# Switch tracker
python detect.py --source 0 --tracker botsort
```

---

## Options

| Argument | Default | Description |
|---|---|---|
| `--source` | `0` | Input: webcam index, video path, HTTP/RTSP URL |
| `--model` | `yolo26s.pt` | YOLO26 model size: n → s → m → l → x |
| `--tracker` | `bytetrack` | Tracker: `bytetrack` (fast) or `botsort` (robust) |
| `--conf` | `0.25` | Detection confidence threshold |
| `--iou` | `0.45` | IoU threshold |
| `--device` | `cpu` | Device: `cpu`, `0` (GPU), `0,1` (multi-GPU) |
| `--save` | `False` | Save annotated video to `output/detected.mp4` |
| `--output` | `output/detected.mp4` | Output path (used with `--save`) |
| `--youtube` | `False` | Extract stream URL from YouTube (requires yt-dlp) |

---

## Model sizes

| Model | Size | mAP COCO | Speed CPU | Use case |
|---|---|---|---|---|
| `yolo26n.pt` | 5MB | 40.9 | Fastest | Edge / demo |
| `yolo26s.pt` | 19MB | 48.2 | Fast | **Default** |
| `yolo26m.pt` | 50MB | 52.1 | Moderate | Better accuracy |
| `yolo26l.pt` | 90MB | 54.8 | Slow | High accuracy |
| `yolo26x.pt` | 130MB | 57.5 | Slowest | Maximum accuracy |

---

## Tracker comparison

| | ByteTrack | BoT-SORT |
|---|---|---|
| **Speed** | ✅ Faster | ⚠️ ~30% slower |
| **Occlusion handling** | Good | Better (appearance features) |
| **Best for** | Open scenes, traffic | Crowds, overlapping objects |

---

## Terminal UI

The terminal displays a live Rich panel updated every frame:

```
╭──────────────────────────────────────╮
│  🎯 YOLO26 Object Detection & Tracking │
│  Model   : yolo26s.pt                │
│  Source  : video.mp4                 │
│  Tracker : bytetrack                 │
╰──────────────────────────────────────╯

┌──────────┬───────┬────────────────────┐
│ Class    │ Count │ Track IDs          │
├──────────┼───────┼────────────────────┤
│ car      │   9   │ #1, #2, #3 ... +6  │
│ person   │   2   │ #10, #11           │
└──────────┴───────┴────────────────────┘
 Frame:   388  │  FPS:  7.5  │  Active tracks: 11
```

---

## Dependencies

| Package | Role |
|---|---|
| `ultralytics` | YOLO26 model + ByteTrack/BoT-SORT tracking |
| `opencv-python` | Video capture, frame processing, display |
| `rich` | Live terminal stats table and panels |
| `yt-dlp` | Extract direct stream URL from YouTube |
| `torch` / `torchvision` | Deep learning backend |

---

## License

MIT
