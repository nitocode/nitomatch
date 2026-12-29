"""Still images in a data folder whose name OpenCV may not be able to open on Windows."""

import cv2
import numpy as np

from nitomatch.images import read_image, write_image


def test_jpeg_cache_keeps_the_requested_quality_and_bgr_order(tmp_path, monkeypatch):
    folder = tmp_path / "比賽"
    folder.mkdir()
    path = folder / "arrière-plan.jpg"
    image = np.arange(32 * 48 * 3, dtype=np.uint8).reshape(32, 48, 3)
    expected = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
    assert write_image(path, image, quality=88)
    assert path.read_bytes() == expected.tobytes()
    monkeypatch.setattr(cv2, "imread", lambda *args, **kwargs: None)
    np.testing.assert_array_equal(read_image(path), cv2.imdecode(expected, cv2.IMREAD_COLOR))


def test_png_round_trip_is_lossless(tmp_path):
    image = np.full((8, 12, 3), (25, 80, 190), np.uint8)
    path = tmp_path / "熱圖.png"
    assert write_image(path, image)
    np.testing.assert_array_equal(read_image(path), image)


def test_missing_empty_or_invalid_cache_can_be_rebuilt(tmp_path):
    path = tmp_path / "場地.jpg"
    assert read_image(path) is None
    for data in (b"", b"not an image"):
        path.write_bytes(data)
        assert read_image(path) is None
