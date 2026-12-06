from datetime import datetime

from ultralytics import YOLO

from monitoring_taxi.vision.detector import PersonDetector
from monitoring_taxi.vision.tracker import SimpleTracker, GlobalTracker
from monitoring_taxi.vision.pipeline import VisionPipeline
from monitoring_taxi.vision.visualization import generate_tracking_video

from monitoring_taxi.vision.embedding import OSNetEmbedder
from monitoring_taxi.vision.tracker import GlobalTrackerReID


def generate_track_video_v3():
    str_current_datetime = str(datetime.now().strftime("%Y-%m-%d %H-%M-%S"))
    VIDEO_SOURCE = "data/videos/taxi_v0.mp4"
    VIDEO_OUTPUT = f"data/videos/tracking_output_v3_{str_current_datetime}.mp4"
    TRACKING_OUTPUT = f"data/tracking/tracking_output_v3_{str_current_datetime}.jsonl"

    detector = PersonDetector(
        model=YOLO("yolo11n.pt"),
        confidence_threshold=0.5,
        device="cpu"
    )

    embedder = OSNetEmbedder()

    # tracker = SimpleTracker(
    #    max_distance=0.15,
    #   max_missed_frames=1
    # )

    tracker = GlobalTrackerReID(
        alpha=0.001,
        beta=0.1,
        association_threshold=0.8
    )
    pipeline = VisionPipeline(
        detector=detector,
        tracker=tracker,
        embedder=embedder,
        target_size=(640, 640),
        frame_skip=0
    )

    return generate_tracking_video(
        source=VIDEO_SOURCE,
        output=VIDEO_OUTPUT,
        pipeline=pipeline,
        tracking_output=TRACKING_OUTPUT
    )


def generate_track_video_v2():
    str_current_datetime = str(datetime.now().strftime("%Y-%m-%d %H-%M-%S"))
    VIDEO_SOURCE = "data/videos/taxi_v0.mp4"
    VIDEO_OUTPUT = f"data/videos/tracking_output_v2_{str_current_datetime}.mp4"
    TRACKING_OUTPUT = f"data/tracking/tracking_output_v2_{str_current_datetime}.jsonl"

    detector = PersonDetector(
        model=YOLO("yolo11n.pt"),
        confidence_threshold=0.5,
        device="cpu"
    )

    # tracker = SimpleTracker(
    #    max_distance=0.15,
    #   max_missed_frames=1
    # )

    tracker = GlobalTracker(max_missed_frames=1)
    pipeline = VisionPipeline(
        detector=detector,
        tracker=tracker,
        target_size=(640, 640),
        frame_skip=0
    )

    return generate_tracking_video(
        source=VIDEO_SOURCE,
        output=VIDEO_OUTPUT,
        pipeline=pipeline,
        tracking_output=TRACKING_OUTPUT
    )


if __name__ == "__main__":
    metrics = generate_track_video_v3()
