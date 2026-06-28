"""
Real-Time Object Detection & Tracking
CodeAlpha Task 4 — Object Detection and Tracking

Uses YOLO26 (Ultralytics) + ByteTrack for detection and tracking.

Usage:
    # Webcam
    python detect.py --source 0

    # Video file
    python detect.py --source video.mp4

    # HTTP/RTSP stream
    python detect.py --source rtsp://192.168.1.1/stream
    python detect.py --source http://camera.example.com/stream

    # YouTube URL (requires yt-dlp)
    python detect.py --source "https://youtu.be/..." --youtube

    # Save output video
    python detect.py --source video.mp4 --save

    # Custom options
    python detect.py --source 0 --model yolo26s.pt --tracker bytetrack --conf 0.3 --save
"""

import argparse
import sys
import time
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.live import Live
from rich.layout import Layout
from rich.text import Text
from rich import box

# ── Console ───────────────────────────────────────────────────────────────────
console = Console()

# ── Constants ─────────────────────────────────────────────────────────────────
TRACKER_MAP = {
    "bytetrack": "bytetrack.yaml",
    "botsort":   "botsort.yaml",
}

# Colors per class index (BGR for OpenCV)
PALETTE = [
    (255, 56,  56),  (255, 157, 151), (255, 112, 31),  (255, 178, 29),
    (207, 210, 49),  (72,  249, 10),  (146, 204, 23),  (61,  219, 134),
    (26,  147, 52),  (0,   212, 187), (44,  153, 168), (0,   194, 255),
    (52,  69,  147), (100, 115, 255), (0,   24,  236), (132, 56,  255),
    (82,  0,   133), (203, 56,  255), (255, 149, 200), (255, 55,  199),
]


def get_color(class_id: int) -> tuple[int, int, int]:
    return PALETTE[class_id % len(PALETTE)]


# ── YouTube URL extraction ─────────────────────────────────────────────────────

def extract_youtube_url(youtube_url: str) -> str:
    """Extract direct stream URL from a YouTube link using yt-dlp."""
    console.print(f"[cyan]Extracting stream URL from YouTube...[/cyan]")
    try:
        result = subprocess.run(
            ["yt-dlp", "-f", "best[ext=mp4]/best", "--get-url", "--no-playlist", youtube_url],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode != 0:
            console.print(f"[red]yt-dlp error:[/red] {result.stderr.strip()}")
            sys.exit(1)
        urls = [u for u in result.stdout.strip().split("\n") if u.startswith("http")]
        if not urls:
            console.print("[red]yt-dlp returned no URL.[/red]")
            sys.exit(1)
        url = urls[0]
        console.print(f"[green]Stream URL extracted.[/green]")
        return url
    except FileNotFoundError:
        console.print("[red]yt-dlp not found.[/red] Install with: pip install yt-dlp")
        sys.exit(1)
    except subprocess.TimeoutExpired:
        console.print("[red]yt-dlp timed out.[/red]")
        sys.exit(1)


# ── Rich UI builders ──────────────────────────────────────────────────────────

def make_startup_panel(args) -> Panel:
    """Display config summary at startup."""
    lines = [
        f"[bold cyan]Model[/bold cyan]    : {args.model}",
        f"[bold cyan]Source[/bold cyan]   : {args.source}",
        f"[bold cyan]Tracker[/bold cyan]  : {args.tracker}",
        f"[bold cyan]Confidence[/bold cyan]: {args.conf}",
        f"[bold cyan]Device[/bold cyan]   : {args.device}",
        f"[bold cyan]Save[/bold cyan]     : {'Yes → ' + str(args.output) if args.save else 'No'}",
    ]
    return Panel(
        "\n".join(lines),
        title="[bold yellow]🎯 YOLO26 Object Detection & Tracking[/bold yellow]",
        border_style="yellow",
        padding=(1, 2),
    )


def make_stats_table(
    frame_idx: int,
    fps: float,
    class_counts: dict[str, list[int]],
    total_tracks: int,
) -> Table:
    """Build the per-class detection table."""
    table = Table(
        box=box.ROUNDED,
        border_style="cyan",
        show_header=True,
        header_style="bold magenta",
        padding=(0, 1),
    )
    table.add_column("Class",      style="bold white",  min_width=14)
    table.add_column("Count",      style="bold green",  justify="center", min_width=6)
    table.add_column("Track IDs",  style="yellow",      min_width=20)

    if class_counts:
        for cls_name, ids in sorted(class_counts.items()):
            id_str = ", ".join(f"#{i}" for i in sorted(ids)[:8])
            if len(ids) > 8:
                id_str += f" +{len(ids)-8}"
            table.add_row(cls_name, str(len(ids)), id_str)
    else:
        table.add_row("[dim]No detections[/dim]", "0", "—")

    return table


def make_footer(frame_idx: int, fps: float, total_tracks: int) -> Text:
    text = Text()
    text.append(f" Frame: {frame_idx:6d}", style="white")
    text.append("  │  ", style="dim")
    text.append(f"FPS: {fps:5.1f}", style="bold green" if fps > 20 else "bold red")
    text.append("  │  ", style="dim")
    text.append(f"Active tracks: {total_tracks}", style="bold cyan")
    text.append("  │  ", style="dim")
    text.append("Press Q to quit", style="dim")
    return text


# ── Draw on frame ─────────────────────────────────────────────────────────────

def draw_detections(
    frame: np.ndarray,
    result,
    names: dict,
    track_history: dict,
    max_trail: int = 30,
) -> np.ndarray:
    """
    Draw bounding boxes, class labels, tracking IDs and motion trails on the frame.

    track_history : dict mapping track_id → list of (cx, cy) center points
    max_trail     : how many past positions to draw as trajectory line
    """
    if result.boxes is None:
        return frame

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_id   = int(box.cls[0])
        conf     = float(box.conf[0])
        cls_name = names.get(cls_id, f"cls{cls_id}")
        track_id = int(box.id[0]) if box.id is not None else None

        color = get_color(cls_id)

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background + text
        label = f"#{track_id} {cls_name} {conf:.2f}" if track_id is not None \
                else f"{cls_name} {conf:.2f}"
        (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - lh - baseline - 4), (x1 + lw, y1), color, -1)
        cv2.putText(
            frame, label,
            (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (255, 255, 255), 1, cv2.LINE_AA,
        )

        # Trajectory trail
        if track_id is not None:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            track_history[track_id].append((cx, cy))
            # Keep only the last max_trail positions
            if len(track_history[track_id]) > max_trail:
                track_history[track_id] = track_history[track_id][-max_trail:]

            points = track_history[track_id]
            # Draw fading trail — older points more transparent
            for j in range(1, len(points)):
                alpha = j / len(points)  # 0→1 (older→newer)
                thickness = max(1, int(alpha * 3))
                # Blend color toward white for older segments
                trail_color = tuple(int(c * alpha + 255 * (1 - alpha)) for c in color)
                cv2.line(frame, points[j - 1], points[j],
                         trail_color, thickness, cv2.LINE_AA)

    return frame


# ── Main detection loop ────────────────────────────────────────────────────────

def run(args):
    # ── Startup panel ──────────────────────────────────────────────────────────
    console.print(make_startup_panel(args))

    # ── YouTube extraction ─────────────────────────────────────────────────────
    source = args.source
    if args.youtube:
        source = extract_youtube_url(args.source)

    # ── Parse source ──────────────────────────────────────────────────────────
    # "0", "1" etc. → integer webcam index
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass

    # ── Load model ────────────────────────────────────────────────────────────
    console.print(f"[cyan]Loading model[/cyan] [bold]{args.model}[/bold]...")
    model = YOLO(args.model)
    names = model.names
    console.print(f"[green]Model loaded.[/green] {len(names)} classes on COCO.")

    # ── Open video source ─────────────────────────────────────────────────────
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        console.print(f"[red]Cannot open source:[/red] {source}")
        sys.exit(1)

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    console.print(f"[green]Source opened.[/green] {width}×{height} @ {fps_in:.1f} FPS")

    # ── Video writer ──────────────────────────────────────────────────────────
    writer = None
    if args.save:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_in, (width, height))
        console.print(f"[cyan]Saving output to[/cyan] [bold]{out_path}[/bold]")

    tracker_cfg = TRACKER_MAP.get(args.tracker, "bytetrack.yaml")
    frame_idx    = 0
    fps          = 0.0
    fps_times    = []
    track_history: dict = defaultdict(list)  # track_id → list of (cx, cy)

    console.print("\n[bold green]Starting detection loop...[/bold green] (press Q in the video window to quit)\n")

    # ── Live rich display ──────────────────────────────────────────────────────
    with Live(console=console, refresh_per_second=10, screen=False) as live:
        while True:
            ret, frame = cap.read()
            if not ret:
                console.print("[yellow]End of stream or cannot read frame.[/yellow]")
                break

            t0 = time.perf_counter()

            # ── YOLO26 track ──────────────────────────────────────────────────
            results = model.track(
                source=frame,
                persist=True,
                tracker=tracker_cfg,
                conf=args.conf,
                iou=args.iou,
                device=args.device,
                verbose=False,
            )
            result = results[0]

            # ── Draw ──────────────────────────────────────────────────────────
            annotated = draw_detections(frame.copy(), result, names, track_history)

            # ── Stats ─────────────────────────────────────────────────────────
            class_counts: dict[str, list[int]] = defaultdict(list)
            if result.boxes is not None:
                for box in result.boxes:
                    cls_name = names.get(int(box.cls[0]), "unknown")
                    tid = int(box.id[0]) if box.id is not None else -1
                    class_counts[cls_name].append(tid)

            total_tracks = sum(len(v) for v in class_counts.values())

            # ── FPS ───────────────────────────────────────────────────────────
            elapsed = time.perf_counter() - t0
            fps_times.append(elapsed)
            if len(fps_times) > 30:
                fps_times.pop(0)
            fps = 1.0 / (sum(fps_times) / len(fps_times))

            # ── Update rich UI ────────────────────────────────────────────────
            layout = Layout()
            layout.split_column(
                Layout(make_stats_table(frame_idx, fps, class_counts, total_tracks), name="table"),
                Layout(make_footer(frame_idx, fps, total_tracks), name="footer", size=1),
            )
            live.update(layout)

            # ── Show frame ────────────────────────────────────────────────────
            cv2.imshow("YOLO26 Detection & Tracking", annotated)

            # ── Save frame ────────────────────────────────────────────────────
            if writer is not None:
                writer.write(annotated)

            frame_idx += 1

            # ── Quit on Q ─────────────────────────────────────────────────────
            if cv2.waitKey(1) & 0xFF == ord("q"):
                console.print("[yellow]Q pressed — stopping.[/yellow]")
                break

    # ── Cleanup ────────────────────────────────────────────────────────────────
    cap.release()
    if writer is not None:
        writer.release()
        console.print(f"[green]Output saved:[/green] {args.output}")
    cv2.destroyAllWindows()

    console.print(Panel(
        f"[bold green]Done![/bold green]\n"
        f"Processed [bold]{frame_idx}[/bold] frames  │  "
        f"Avg FPS: [bold]{fps:.1f}[/bold]",
        border_style="green",
    ))


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLO26 Real-Time Object Detection & Tracking",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source",  default="0",
                        help="Input source: 0 (webcam), path/to/video.mp4, http://..., rtsp://...")
    parser.add_argument("--model",   default="yolo26s.pt",
                        help="YOLO26 model: yolo26n.pt (fastest) → yolo26x.pt (most accurate)")
    parser.add_argument("--tracker", default="bytetrack",
                        choices=["bytetrack", "botsort"],
                        help="Tracking algorithm. bytetrack=fast, botsort=robust to occlusion")
    parser.add_argument("--conf",    type=float, default=0.25,
                        help="Detection confidence threshold (0-1)")
    parser.add_argument("--iou",     type=float, default=0.45,
                        help="IoU threshold for NMS")
    parser.add_argument("--device",  default="cpu",
                        help="Device: 'cpu' (default), '0' (GPU 0), '0,1' (multi-GPU), '' (auto)")
    parser.add_argument("--save",    action="store_true",
                        help="Save annotated output video")
    parser.add_argument("--output",  default="output/detected.mp4",
                        help="Output video path (used with --save)")
    parser.add_argument("--youtube", action="store_true",
                        help="Extract stream URL from YouTube link (requires yt-dlp)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
