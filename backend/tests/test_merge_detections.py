"""The people of the zooms put with those of the whole picture: one by one or all at once, the same."""

import numpy as np
import pytest

from nitobad.detect import Detection
from nitobad.tracker import _iou, _ious, merge_detections


def person(box):
    return Detection(np.asarray(box, dtype=np.float64), np.float32(0.8), np.zeros((17, 3), np.float32), np.zeros(2))


def one_by_one(first, zooms):
    out = list(first)
    for z in zooms:
        ious = [_iou(z.bbox, c.bbox) for c in out]
        k = int(np.argmax(ious)) if ious else -1
        if k >= 0 and ious[k] > 0.5:
            out[k] = z
        else:
            out.append(z)
    return out


@pytest.mark.parametrize("seed", range(20))
def test_a_crowd_is_merged_as_it_was_one_by_one(seed):
    rng = np.random.default_rng(seed)
    corner, size = rng.uniform(0, 400, (60, 2)), rng.uniform(20, 120, (60, 2))
    boxes = np.hstack([corner, corner + size])
    first = [person(b) for b in boxes[:40]]
    zooms = [person(b + rng.normal(0, 6, 4)) for b in boxes[20:]] + [person([5, 5, 5, 5])]
    for z in zooms:
        assert _ious(z.bbox, np.array([d.bbox for d in first])).tolist() == [_iou(z.bbox, d.bbox) for d in first]
    assert merge_detections([first], {0: zooms})[0] == one_by_one(first, zooms)
    assert len(first) == 40  # the first pass is left as it was


def test_a_picture_where_only_the_zoom_saw_somebody():
    alone = person([10, 10, 60, 160])
    assert merge_detections([[], []], {1: [alone]}) == [[], [alone]]
