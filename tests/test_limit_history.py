import json

import numpy as np
from PIL import Image

from app.limit_history import save_limit_change
from core.config import load_config
from core.engine import Engine
from core.messages import Detection, DetectionMsg, from_json_line, to_json_line


def test_pending_sign_preserves_effective_limit_until_confirmed():
    engine = Engine(load_config(), "test-pending", ":memory:")
    try:
        sixty = Detection("P.127*60", 60, 0.9, (0, 0, 60, 60))
        forty = Detection("P.127*40", 40, 0.9, (0, 0, 60, 60))
        for frame_id in range(3):
            engine.on_detection(DetectionMsg(frame_id, frame_id, [sixty]))
        engine.on_detection(DetectionMsg(3, 3, [forty]))
        state = engine.state()
        assert state.limit == 60
        assert state.pending_sign == forty
        engine.on_detection(DetectionMsg(4, 4, []))
        assert engine.state().pending_sign is None
        for frame_id in (5, 6):
            engine.on_detection(DetectionMsg(frame_id, frame_id, [forty]))
        state = engine.state()
        assert state.limit == 40
        assert state.pending_sign is None
    finally:
        engine._log.close()


def test_history_persists_predictions_frame_and_image(tmp_path):
    detection = Detection("P.127*40", 40, 0.86, (4, 32, 44, 72),
                          yolo_prediction=("P.127*60", 0.78),
                          speednet_prediction=("P.127*40", 0.92))
    message = DetectionMsg(2.5, 25, [detection])
    assert from_json_line(to_json_line(message)) == message

    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    save_limit_change(tmp_path, "demo.mp4", "/demo.mp4", 2.5, 60, 40, frame, message)
    path, = tmp_path.glob("*.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert (data["previous"], data["current"], data["frame_id"], data["seconds"]) == (60, 40, 25, 2.5)
    assert data["video_path"] == "/demo.mp4"
    assert data["predictions"][0]["yolo_prediction"] == ["P.127*60", 0.78]
    assert data["predictions"][0]["speednet_prediction"] == ["P.127*40", 0.92]
    with Image.open(path.with_suffix(".jpg")) as picture:
        assert picture.size == (100, 80)
    assert not frame.any()
