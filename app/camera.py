"""Local camera capture, latest-frame inference, and a latest-frame JPEG preview."""
from collections import Counter, deque
from urllib.parse import urlsplit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import sys
import json
from secrets import token_urlsafe
from threading import Condition, Event, Lock, Thread
from time import monotonic, perf_counter

import cv2
import numpy as np
from PIL import Image

from src.manifest_dataset import CLASS_NAMES

CAMERA_LOCK = Lock()
OBJECT_WINDOW = (20, 5, 80, 95)  # Left, top, right, bottom percentages.


def crop_object(image):
    left, top, right, bottom = OBJECT_WINDOW
    width, height = image.size
    return image.crop((width * left // 100, height * top // 100,
                       max(width * left // 100 + 1, width * right // 100),
                       max(height * top // 100 + 1, height * bottom // 100)))


def open_camera(index):
    if sys.platform == "win32":
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if capture.isOpened():
            return capture
        capture.release()
    return cv2.VideoCapture(index)


def display_summary(recent):
    """Average across class changes and flag a divided window."""
    scores = np.asarray([scores for _, scores in recent])
    average = scores.mean(axis=0)
    winner = int(average.argmax())
    votes = Counter(scores.argmax(axis=1).tolist())
    agreement = votes[winner] / len(scores)
    margin = float(average[winner] - np.partition(average, -2)[-2])
    return winner, float(average[winner]), agreement, len(scores) < 3 or agreement < .7 or margin < .15


def frame_rate(times):
    return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.


class Camera:
    def __init__(self, index, engine, capture_factory=open_camera, lease_seconds=6, *, preview=False, guided=False):
        self.index, self.engine, self.capture_factory = index, engine, capture_factory
        self.lease_seconds, self.preview, self.guided = lease_seconds, preview, guided
        self.stop_event = Event()
        self.lock = Condition()
        self.latest = self.frame = self.jpeg = self.error = None
        self.last_poll = monotonic()
        self.sequence = self.capture_fps = 0
        self.backend = None
        self.server = self.server_thread = self.preview_url = None
        self.thread = Thread(target=self.run, daemon=True, name="wastesorter-camera")

    def start(self):
        if self.preview:
            self.start_preview()
        self.thread.start()

    def signal_stop(self):
        self.stop_event.set()
        with self.lock:
            self.lock.notify_all()

    def stop(self, timeout=2):
        self.signal_stop()
        if self.thread.is_alive():
            self.thread.join(timeout)
        return not self.thread.is_alive()

    def poll(self):
        with self.lock:
            self.last_poll = monotonic()
            return self.latest, self.error, self.thread.is_alive()

    def start_preview(self):
        camera = self
        token = "/" + token_urlsafe(24)
        viewers = Lock()

        class Preview(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                path = urlsplit(self.path).path
                if path == token + "/status":
                    packet, error, running = camera.poll()
                    status = {"error": error, "running": running, "camera_fps": camera.capture_fps}
                    if packet is not None:
                        result = packet["result"]
                        status.update(age_ms=(perf_counter() - packet["captured_at"]) * 1000,
                                      label=result["predicted_class"], confidence=result["confidence"],
                                      accepted=result["accepted"], fps=packet["fps"],
                                      latency=result["timing_ms"]["end_to_end"],
                                      smooth=packet["smoothed_confidence"],
                                      smooth_label=CLASS_NAMES[packet["smoothed_index"]], mixed=packet["mixed"],
                                      stability=packet["stability"],
                                      backend=camera.backend or "default")
                    body = json.dumps(status).encode()
                    try:
                        self.connection.settimeout(1)
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    except OSError:
                        pass
                    return
                if path != token:
                    self.send_error(404)
                    return
                if not viewers.acquire(blocking=False):
                    self.send_error(503)
                    return
                try:
                    self.connection.settimeout(1)
                    with camera.lock:
                        packet = camera.jpeg
                    if packet is None or camera.stop_event.is_set():
                        self.send_error(503)
                        return
                    _, jpeg = packet
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpeg)
                except OSError:
                    pass
                finally:
                    viewers.release()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Preview)
        self.preview_url = f"http://127.0.0.1:{self.server.server_port}{token}"
        self.server_thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": .1}, daemon=True)
        self.server_thread.start()

    def run(self):
        if not CAMERA_LOCK.acquire(blocking=False):
            self.finish("Another local camera session is active.")
            return
        capture = processor = None
        error = None
        captured = deque(maxlen=30)
        try:
            capture = self.capture_factory(self.index)
            if not capture.isOpened():
                raise RuntimeError(f"Camera {self.index} could not be opened.")
            if hasattr(capture, 'getBackendName'):
                self.backend = capture.getBackendName()
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            capture.set(cv2.CAP_PROP_FPS, 30)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            processor = Thread(target=self.process_frames, daemon=True)
            processor.start()
            while not self.stop_event.is_set():
                with self.lock:
                    if monotonic() - self.last_poll > self.lease_seconds:
                        break
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("The camera stopped delivering frames.")
                captured.append(perf_counter())
                success, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78]) if self.preview else (False, None)
                with self.lock:
                    self.sequence += 1
                    self.capture_fps = frame_rate(captured)
                    self.frame = (self.sequence, captured[-1], frame)
                    if success:
                        self.jpeg = (self.sequence, jpeg.tobytes())
                    self.lock.notify_all()
        except Exception as exc:
            error = str(exc)
        finally:
            self.signal_stop()
            try:
                if capture is not None:
                    capture.release()
                if processor is not None:
                    processor.join()
            finally:
                CAMERA_LOCK.release()
                self.finish(error)

    def finish(self, error):
        self.signal_stop()
        if error:
            with self.lock:
                self.error = error
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()

    def process_frames(self):
        finished = deque(maxlen=30)
        recent = deque(maxlen=60)
        sequence = 0
        try:
            prepare = getattr(self.engine, 'prepare_worker', None)
            if prepare is not None:
                prepare()
            while not self.stop_event.is_set():
                with self.lock:
                    self.lock.wait_for(lambda: self.stop_event.is_set() or self.frame is not None
                                       and self.frame[0] != sequence)
                    if self.stop_event.is_set():
                        return
                    sequence, captured_at, frame = self.frame
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                result = self.engine.classify(crop_object(image) if self.guided else image)
                finished.append(perf_counter())
                recent.append((finished[-1], result["calibrated_probabilities"] or result["raw_probabilities"]))
                while finished[-1] - recent[0][0] > .6:
                    recent.popleft()
                winner, confidence, agreement, mixed = display_summary(recent)
                with self.lock:
                    self.latest = {"frame": rgb, "result": result, "fps": frame_rate(finished),
                                   "sequence": sequence, "captured_at": captured_at,
                                   "stability": agreement, "mixed": mixed,
                                   "smoothed_index": winner, "smoothed_confidence": confidence}
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
            self.signal_stop()
