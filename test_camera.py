import cv2
import time
import threading
import traceback

from src.config import (
    DEVICE,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CAMERA_FPS,
    DETECTION_INTERVAL,
    MAX_RESULT_AGE,
    WINDOW_NAME
)

from src.detector import WasteDetector

from src.tracker import ObjectTracker

from src.visualization import (
    draw_detections,
    draw_statistics
)


class CameraApplication:

    def __init__(self):

        print(
            "[APP] Initialising hybrid detector...",
            flush=True
        )

        self.detector = WasteDetector()

        self.tracker = ObjectTracker()

        self.lock = threading.Lock()

        self.stop_event = threading.Event()

        self.latest_frame = None

        self.latest_result = None

        self.frame_id = 0

        self.processed_frame_id = -1

        self.generation = 0

        self.paused = False

        self.show_statistics = True

        self.error = None

        self.camera_fps = 0.0

        self.ai_fps = 0.0

        self.latency = 0.0

        self.yolo_latency = 0.0

        self.classification_latency = 0.0

        self.candidate_count = 0

        self.rejected_count = 0

        self.last_result_time = None

        self.status = "Waiting for camera"

        print(
            "[APP] Both models loaded",
            flush=True
        )


    # ==========================================
    # INFERENCE THREAD
    # ==========================================

    def inference_worker(self):

        previous_completion = None

        print(
            "[AI] Inference worker started",
            flush=True
        )

        try:

            while not self.stop_event.is_set():

                with self.lock:

                    generation = self.generation

                    frame_id = self.frame_id

                    if (

                        self.latest_frame is None

                        or self.paused

                        or frame_id == self.processed_frame_id
                    ):

                        frame = None

                    else:

                        frame, captured_at = (
                            self.latest_frame
                        )

                        frame = frame.copy()

                if frame is None:

                    self.stop_event.wait(0.005)

                    continue

                self.processed_frame_id = frame_id

                start = time.perf_counter()

                detections = self.detector.detect(
                    frame
                )

                completed = time.perf_counter()

                latency = completed - start

                if previous_completion is None:

                    ai_fps = (
                        1.0 / max(latency, 0.001)
                    )

                else:

                    ai_fps = (

                        1.0

                        / max(
                            completed
                            - previous_completion,

                            0.001
                        )
                    )

                previous_completion = completed

                result = {

                    "detections": detections,

                    "captured_at": captured_at,

                    "completed_at": completed,

                    "latency": latency,

                    "ai_fps": ai_fps,

                    "candidates":
                        self.detector.last_window_count,

                    "rejected":
                        self.detector.last_rejected_count,

                    "timings":
                        self.detector.timings.copy()
                }

                with self.lock:

                    if (

                        generation == self.generation

                        and not self.paused
                    ):

                        self.latest_result = result

                remaining = max(

                    0,

                    DETECTION_INTERVAL - latency
                )

                self.stop_event.wait(remaining)

        except Exception:

            self.error = traceback.format_exc()

            print(
                self.error,
                flush=True
            )

            self.stop_event.set()

        finally:

            print(
                "[AI] Inference worker stopped",
                flush=True
            )


    # ==========================================
    # PROCESS AI RESULT
    # ==========================================

    def process_result(self, result):

        if result is None:
            return

        self.ai_fps = (
            0.75 * self.ai_fps
            + 0.25 * result["ai_fps"]
        ) if self.ai_fps > 0 else result["ai_fps"]

        self.latency = (
            result["latency"] * 1000
        )

        self.candidate_count = result["candidates"]

        self.rejected_count = result["rejected"]

        self.yolo_latency = result["timings"].get(
            "yolo_inference_ms",
            0.0
        )

        self.classification_latency = result["timings"].get(
            "classification_ms",
            0.0
        )

        now = time.perf_counter()

        age = now - result["captured_at"]

        if age > MAX_RESULT_AGE:

            self.status = "Waiting for fresh AI"

            return

        # Update tracker even if detections are empty.
        # Existing objects expire automatically.
        self.tracker.update(
            result["detections"],
            result["captured_at"]
        )

        self.last_result_time = (
            result["captured_at"]
        )

        tracks = self.tracker.get_tracks()

        if tracks:

            self.status = (
                f"Tracking {len(tracks)} object(s)"
            )

        elif result["detections"]:

            self.status = "Confirming objects"

        else:

            self.status = "No waste detected"


    # ==========================================
    # RESET / PAUSE
    # ==========================================

    def reset(self, toggle_pause=False):

        with self.lock:

            self.generation += 1

            self.latest_result = None

            if toggle_pause:

                self.paused = not self.paused

        self.tracker.reset()

        self.last_result_time = None

        self.candidate_count = 0

        self.rejected_count = 0

        self.status = (

            "Paused"

            if self.paused

            else "Waiting for AI"
        )


    # ==========================================
    # CHECK WINDOW STATUS
    # ==========================================

    def window_is_open(self):

        try:

            return cv2.getWindowProperty(

                WINDOW_NAME,

                cv2.WND_PROP_VISIBLE

            ) >= 1

        except cv2.error:

            return False


    # ==========================================
    # OPEN CAMERA
    # ==========================================

    def open_camera(self):

        camera = cv2.VideoCapture(

            CAMERA_INDEX,

            cv2.CAP_DSHOW
        )

        if not camera.isOpened():

            camera.release()

            camera = cv2.VideoCapture(
                CAMERA_INDEX
            )

        if not camera.isOpened():

            camera.release()

            raise RuntimeError(
                "Unable to open camera"
            )

        camera.set(

            cv2.CAP_PROP_FRAME_WIDTH,

            CAMERA_WIDTH
        )

        camera.set(

            cv2.CAP_PROP_FRAME_HEIGHT,

            CAMERA_HEIGHT
        )

        camera.set(

            cv2.CAP_PROP_FPS,

            CAMERA_FPS
        )

        return camera


    # ==========================================
    # DRAW CAMERA OUTPUT
    # ==========================================

    def render(self, frame):

        tracks = self.tracker.get_tracks()

        if (
            not tracks
            and not self.paused
            and self.status.startswith("Tracking")
        ):

            self.status = "No waste detected"

        now = time.perf_counter()

        if self.paused:

            tracks = []

        elif self.last_result_time is not None:

            if (

                now - self.last_result_time
                > MAX_RESULT_AGE
            ):

                tracks = []

                self.tracker.tracks.clear()

                self.status = "Waiting for fresh AI"

        output = draw_detections(
            frame,
            tracks
        )

        if self.show_statistics:

            statistics = {

                "Status": self.status,

                "Device": str(DEVICE),

                "Camera FPS":
                    f"{self.camera_fps:.1f}",

                "AI FPS":
                    f"{self.ai_fps:.2f}",

                "YOLO":
                    f"{self.yolo_latency:.1f} ms",

                "MobileNetV3":
                    f"{self.classification_latency:.1f} ms",

                "Total":
                    f"{self.latency:.1f} ms",

                "Candidates":
                    self.candidate_count,

                "Rejected":
                    self.rejected_count,

                "Objects":
                    len(tracks)
            }

            output = draw_statistics(
                output,
                statistics
            )

        cv2.putText(

            output,

            "Q/ESC: Exit | P: Pause | R: Reset | H: Stats",

            (
                10,

                output.shape[0] - 15
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.45,

            (255, 255, 255),

            1,

            cv2.LINE_AA
        )

        return output


    # ==========================================
    # MAIN CAMERA APPLICATION
    # ==========================================

    def run(self):

        camera = None

        worker = None

        try:

            camera = self.open_camera()

            cv2.namedWindow(

                WINDOW_NAME,

                cv2.WINDOW_NORMAL
            )

            worker = threading.Thread(

                target=self.inference_worker,

                daemon=True
            )

            worker.start()

            self.status = "Waiting for AI"

            previous_frame_time = (
                time.perf_counter()
            )

            window_started = False

            while not self.stop_event.is_set():

                if window_started:

                    if not self.window_is_open():

                        break

                success, frame = camera.read()

                if not success:

                    print(
                        "[CAMERA] Frame capture failed"
                    )

                    break

                now = time.perf_counter()

                elapsed = (
                    now - previous_frame_time
                )

                previous_frame_time = now

                current_fps = (

                    1.0 / max(elapsed, 0.001)
                )

                self.camera_fps = (

                    0.90 * self.camera_fps

                    + 0.10 * current_fps
                )

                # Publish only the latest frame
                with self.lock:

                    self.frame_id += 1

                    self.latest_frame = (

                        frame.copy(),

                        now
                    )

                    result = self.latest_result

                    self.latest_result = None

                self.process_result(result)

                output = self.render(frame)

                cv2.imshow(

                    WINDOW_NAME,

                    output
                )

                window_started = True

                key = cv2.waitKey(1) & 0xFF

                if key in (

                    ord("q"),

                    ord("Q"),

                    27
                ):

                    break

                elif key in (ord("p"), ord("P")):

                    self.reset(
                        toggle_pause=True
                    )

                elif key in (ord("r"), ord("R")):

                    self.reset()

                elif key in (ord("h"), ord("H")):

                    self.show_statistics = (
                        not self.show_statistics
                    )

                if not self.window_is_open():

                    break

        except KeyboardInterrupt:

            print("[APP] Interrupted")

        finally:

            print(
                "[APP] Closing camera...",
                flush=True
            )

            self.stop_event.set()

            if camera is not None:

                camera.release()

            cv2.destroyAllWindows()

            if worker is not None:

                worker.join(timeout=2.0)

                if worker.is_alive():

                    print(
                        "[AI] Current inference "
                        "is still finishing"
                    )

            print(
                "[APP] Camera released",
                flush=True
            )

        if self.error is not None:

            raise RuntimeError(self.error)


if __name__ == "__main__":

    cv2.setNumThreads(1)

    app = CameraApplication()

    app.run()