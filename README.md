# AdaptiveVisionMirror

**A hands-free smart mirror that helps low-vision users see small facial details during grooming.**

A full-screen webcam "mirror" with a movable magnifier lens. The lens can be steered by hand position, head/gaze, or locked onto a facial region (eyes, nose, mouth), and zoom is controlled with pinch gestures or Korean/English voice commands — so users never have to lean in or touch a screen with wet or busy hands.

> HCI course team project (team PPIYONG, 3 members), Korea University, Spring 2026.
> **My role — Vision AI:** hand / face / gaze tracking pipeline, coordinate smoothing, and pinch-to-zoom gesture recognition (`tracker/`, `zoom/`, vision thread in `main.py`).

<!-- TODO: add a screenshot or GIF of the mirror here, e.g. ![demo](docs/demo.gif) -->
<!-- TODO: add the demo video link -->

---

## Features

| Mode | How the magnifier moves |
|---|---|
| **Manual** | Drag the lens with the mouse; scroll to zoom (1.0×–5.0×) |
| **Hand tracking** | Lens follows the midpoint of the thumb and index fingertips (MediaPipe Hand Landmarker) |
| **Gaze / head tracking** | Lens follows where the user looks (EyeGestures v3) |
| **Eye / Nose / Mouth** | Lens locks onto a facial region (MediaPipe Face Landmarker) while the view follows the head |

- **Pinch-to-zoom:** thumb–index "strokes" zoom in or out step by step; returning the fingers to the start pose is ignored so the zoom level stays put.
- **Voice commands:** e.g. "눈 확대", "zoom in", "hand mode", "freeze", "종료" (Google Speech Recognition, `ko-KR`).
- **Jitter reduction:** moving-average smoothing over recent landmark positions and a dead zone for small finger tremors.

## Architecture

```
            ┌──────────────┐   frames    ┌──────────────────────────┐
 Webcam ──► │ CaptureThread│ ──────────► │ Vision thread            │
            └──────────────┘             │  HandTracker             │
                                         │  GestureZoomTracker      │──┐
 Mic ─────► Voice thread ──► queue.Queue │  FaceRegionTracker       │  │ shared_state
            (SpeechRecognition)    │     │  GazeController          │  │
                                   ▼     └──────────────────────────┘  │
                         QTimer poller (~60 FPS) ◄─────────────────────┘
                                   │
                                   ▼
                         PyQt5 UI (mirror_ui.py)
```

Three threads (UI, vision, voice) communicate through a `queue.Queue` for discrete commands and a shared state dict for continuous tracking coordinates; the UI thread polls both on a `QTimer`.

| File | Purpose |
|---|---|
| `main.py` | Starts the UI, vision and voice threads and routes events |
| `mirror_ui.py` | PyQt5 full-screen mirror, magnifier box, sidebar (see [`MIRROR_UI.md`](MIRROR_UI.md)) |
| `tracker/hand_tracker.py` | Thumb–index fingertip tracking with moving-average smoothing |
| `tracker/face_region_tracker.py` | Eye / nose / mouth bounding boxes from face landmarks |
| `tracker/gaze_controller.py` | Gaze estimation with EyeGestures v3 + smoothing |
| `zoom/gesture_zoom_tracker.py` | Stroke-based pinch gesture → zoom delta |
| `voice_listener.py` | Speech-to-command mapping (Korean + English synonyms) |

## Tech stack

Python · PyQt5 · OpenCV 4.11 · MediaPipe 0.10 · EyeGestures v3 · SpeechRecognition / PyAudio · `threading` + `queue`

## Run

Tested on Windows 11 with a built-in webcam and microphone.

```bash
pip install -r requirements.txt
python main.py
```

Keyboard: `E` / `N` / `M` eye / nose / mouth zoom · `Z` reset zoom · `T` pin the lens · `Esc` quit.

## User study & insights

<!-- TODO: summarize the user study (participants, tasks, key findings) and the design improvements that came out of it
     (e.g. microphone status indicator, separate Reset vs. Unlock, visible zoom ratio). -->
