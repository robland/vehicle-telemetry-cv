from unittest.mock import patch

import numpy as np
import pytest

from src.monitoring_taxi.vision import tracking_utils
from src.monitoring_taxi.vision.tracker import GlobalTrackerReID, PersonDetection
from src.monitoring_taxi.vision.utils import Track


def make_detection(embedding: tuple[float, float]):
    detection = PersonDetection(
        class_id=0,
        class_name="person",
        confidence=0.95,
        bbox={
            "x_min": 0.1,
            "y_min": 0.1,
            "x_max": 0.3,
            "y_max": 0.5
        }
    )
    detection.embedding = np.asarray(embedding, dtype=np.float32)
    return detection


def test_update_records_all_association_statuses():
    tracker = GlobalTrackerReID(
        max_missed_frames=2,
        alpha=0.5,
        beta=0.5,
        association_threshold=0.5,
    )

    detections = [
        make_detection(embedding=(1.0, 0.0)),
        make_detection(embedding=(0.0, 1.0)),
    ]
    # Deux tracks déjà existants
    track_1 = Track(
        track_id=1,
        detection=detections[0],
        frames_since_update=0,
    )
    track_2 = Track(
        track_id=2,
        detection=detections[1],
        frames_since_update=0,
    )

    tracker.tracks = [track_1, track_2]
    tracker.next_track_id = 3
    tracker.track_frames = {1: 5, 2: 5}
    tracker.association_history = []

    cost_matrix = [
        (0.10, 0.80),
        (0.90, 0.70)
    ]

    with patch("src.monitoring_taxi.vision.tracking_utils.build_cost_matrix_with_embedding",
               return_value=cost_matrix):
        tracker.update(detections)

    history = tracker.association_history
    assert len(history) == 4

    def get_rejection_reason(rejection_reason: str | None):
        if rejection_reason == "association_hungarian":
            return "not_selected_by_hungarian"

        if rejection_reason == "association_threshold":
            return "rejected_by_threshold"

        if rejection_reason is None:
            return "matched"
    statuses = {
        (item["track_id"], item["detection_index"]): get_rejection_reason(item["rejection_reason"])
        for item in history
    }

    assert statuses == {
        (1, 0): "matched",
        (1, 1): "not_selected_by_hungarian",
        (2, 0): "not_selected_by_hungarian",
        (2, 1): "rejected_by_threshold",
    }

    assert tracker.tracks_created == 1
    # Track 1 : association acceptée
    assert any(
        track.track_id == 1 and track.frames_since_update == 0
        for track in tracker.tracks
    )

    # Track 2 : association rejetée, track conservé
    assert any(
        track.track_id == 2 and track.frames_since_update == 1
        for track in tracker.tracks
    )

    # Track 3 : nouveau track créé avec la détection non associée
    assert any(
        track.track_id == 3
        and track.detection is detections[1]
        and track.frames_since_update == 0
        for track in tracker.tracks
    )


def test_filter_matches_rejected_pair_becomes_unmatched():
    matches = [(0, 0), (1, 1)]

    cost_matrix = [
        [0.10, 0.80],
        [0.90, 0.70],
    ]

    accepted, unmatched_tracks, unmatched_detections = (
        tracking_utils.filter_matches(
            matches,
            cost_matrix,
            association_threshold=0.5,
        )
    )

    assert accepted == [(0, 0)]
    assert unmatched_tracks == [1]
    assert unmatched_detections == [1]


def make_track(track_id, embedding):
    return Track(
        track_id=track_id,
        detection=make_detection(
            embedding=(0.8, 0.6),
        ),
        embedding=embedding
    )


def test_cost_matrix_matches_association_components():
    track = make_track(
        track_id=1,
        embedding=(1.0, 0.0),
    )

    detection = make_detection(
        embedding=(0.8, 0.6),
    )

    matrix = tracking_utils.build_cost_matrix_with_embedding(
        [track],
        [detection],
        alpha=0.5,
        beta=0.5,
    )

    components = tracking_utils.calculate_association_components_with_embedding(
        detection,
        track,
        alpha=0.5,
        beta=0.5,
    )

    assert matrix[0][0] == pytest.approx(
        components["combined_cost"]
    )
