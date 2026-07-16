# person-detector

Real-time person detection from a USB or built-in webcam. Tracks each person with a unique ID,
counts how many cross a virtual line (in / out), and automatically records video clips when
someone appears.

## Requirements

- Python 3.10+ (developed and tested on 3.12)
- Windows / macOS / Linux

## Install

```bash
pip install -r requirements.txt
```

The YOLOv8 weights (`yolov8n.pt`, ~6MB) are downloaded automatically on first run.

## Usage

### 1. Verify your camera

```bash
python camera_test.py
```

Lists available camera indices and opens a preview window for the first one. Press `q` to quit.

### 2. Single-frame YOLO detection

```bash
python detect_yolo.py
```

Draws boxes around every person and prints "N person(s) detected" once per second.

### 3. Full monitor (tracking + line counting + event recording)

```bash
python monitor.py
```

- Multi-object tracking via Ultralytics' built-in ByteTrack — each person gets a stable ID
- Line counting: a vertical line at frame center by default. Right→left = `IN`, left→right = `OUT`
- Event recording: when a person appears, a clip starts in `captures/`. Recording stops 3 s after
  the last person disappears
- Keys: `q` quits, `r` resets counts
- A per-ID 2 s cooldown stops a single person from being counted multiple times when the bbox
  center jitters across the line

Options:

```bash
python monitor.py --line 0,240,640,240          # custom counting line
python monitor.py --no-record                   # don't record
python monitor.py --conf 0.5                    # higher confidence threshold
python monitor.py --post-seconds 10             # keep recording 10 s after last person
python monitor.py --cross-cooldown 3            # 3 s anti-jitter cooldown per ID (default 2)
python monitor.py --record-annotated            # bake boxes and HUD into the video
python monitor.py --notify                      # also send Telegram alerts (see below)
python monitor.py --no-line                     # presence-only mode (no in/out counting)
python monitor.py --max-clip-seconds 600        # split clips every 10 min (default 300)
python monitor.py --max-clip-seconds 0          # don't split clips
python monitor.py --event-cooldown 60           # ignore re-triggers for 60 s after an event ends (default 30)
python monitor.py --event-cooldown 0            # no debounce — every disappear+reappear becomes a new event
python monitor.py --detect-lights               # also alert on sudden room brightness changes
python monitor.py --detect-lights --light-threshold 50   # less sensitive lights-on/off detection
python monitor.py --notify --location dorm      # prefix every Telegram message with [dorm]
```

### Telegram notifications (optional)

`monitor.py --notify` sends a short text message when an event starts and uploads the recorded
clip when it ends. Clips above Telegram's 50 MB upload limit fall back to a text-only notice.

1. Talk to [@BotFather](https://t.me/BotFather) on Telegram and create a bot. Save the token.
2. Start a chat with your new bot, send it any message, then visit
   `https://api.telegram.org/bot<TOKEN>/getUpdates` and copy your `chat.id`.
3. Copy `.env.example` to `.env` and fill in `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.
4. Verify:
   ```bash
   python test_telegram.py
   ```
5. Run the monitor with `--notify`.

### 4. Fallback (no model file)

```bash
python detect.py
```

Uses OpenCV's built-in HOG descriptor. No model download required, but much less accurate than YOLO.

## Build a Windows .exe

To run on another Windows PC without installing Python:

```bash
pip install pyinstaller
build.bat
```

This produces `dist\person-monitor\person-monitor.exe`. Copy the entire `dist\person-monitor\`
folder to the target machine — the model file is bundled. First launch may take a few seconds
because PyTorch unpacks itself. The final folder is large (~500 MB to 1 GB) because PyTorch and
its CUDA stubs are included.

## Files

| File | Purpose |
|------|---------|
| `camera_test.py` | List cameras and preview |
| `detect.py` | OpenCV HOG detection (fallback) |
| `detect_yolo.py` | YOLOv8 single-frame detection |
| `monitor.py` | Tracking + line counting + event recording (main entry point) |
| `notifier.py` | Telegram notifier (used by `monitor.py --notify`) |
| `test_telegram.py` | Smoke test for the Telegram notifier |
| `build.bat` | PyInstaller one-click build |
| `.env.example` | Template for Telegram credentials (copy to `.env`) |
| `requirements.txt` | Python dependencies |
| `captures/` | Event recording output (gitignored) |

## License

MIT — see [LICENSE](LICENSE).

## Roadmap

- [x] Line crossing count
- [x] Event-triggered recording
- [x] Multi-object tracking
- [x] Push notifications (Telegram)
- [ ] GPU acceleration (CUDA)
- [ ] Mouse-drag to set the counting line
