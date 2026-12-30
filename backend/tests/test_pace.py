"""The time an analysis still takes (pace.py): from its own speed, then from the last analysis made on the computer."""

import pytest

from nitobad.pace import Pace, StepPace, pixels

META = {"duration_s": 100.0, "fps": 50.0, "width": 2000, "height": 1000}  # 10 billion pixels


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


def analysis(pace, clock, detect=100.0, track=20.0, render=40.0, loading=8.0, job="a"):
    """A whole analysis, stopping at every moment something is told."""
    pace.begin(job, pixels(META))
    clock.now += loading
    for stage, length in (("detect", detect), ("track", track), ("render", render)):
        for k in range(101):
            if k:
                clock.now += length / 100
            if stage != "track" or k in (0, 80, 100):  # the board is read in one go, nothing is told meanwhile
                pace.told(stage, k / 100)
            yield stage, k
    pace.end(True)


def test_the_size_of_the_part_analysed():
    assert pixels(META) == 10.0
    assert pixels(META, [25, 75]) == 5.0
    assert pixels(META, [90, 200]) == 1.0


def test_a_first_analysis_tells_a_least_time(tmp_path, clock):
    pace = Pace(tmp_path / "pace.json", clock)
    said = {step: pace.left("a") for step in analysis(pace, clock)}
    assert said["detect", 1] == {"s": None, "sure": False}  # too early to say
    assert said["detect", 50] == {"s": 50, "sure": False}
    assert said["track", 50] == {"s": None, "sure": False}
    assert said["render", 50] == {"s": 20, "sure": True}
    assert pace.left("a") is None  # over


def test_the_next_one_knows_the_stages_to_come(tmp_path, clock):
    for _ in analysis(Pace(tmp_path / "pace.json", clock), clock):
        pass
    pace = Pace(tmp_path / "pace.json", clock)  # the app was started again
    said = {step: pace.left("b") for step in analysis(pace, clock, detect=50.0, job="b")}
    assert said["detect", 50] == {"s": 85, "sure": True}  # twice as fast now: 25 + 20 + 40
    assert said["track", 50] == {"s": 50, "sure": True}
    assert pace.left("a") is None


def test_a_slow_start_is_not_believed_at_once(tmp_path, clock):
    pace = Pace(tmp_path / "pace.json", clock)
    for _ in analysis(pace, clock):
        pass
    pace.begin("a", 10.0)
    pace.told("detect", 0.001)
    clock.now += 13.0
    pace.told("detect", 0.101)  # 130 s at this speed, 100 s the last time
    assert 100 - 13 + 60 < pace.left("a")["s"] < 105 - 13 + 60 + 5


def test_the_time_goes_down_while_nothing_is_told(tmp_path, clock):
    pace = Pace(tmp_path / "pace.json", clock)
    pace.begin("a", 10.0)
    pace.told("render", 0.0)
    clock.now = 50.0
    pace.told("render", 0.5)
    clock.now = 60.0
    assert pace.left("a")["s"] == 40
    clock.now = 500.0
    assert pace.left("a")["s"] == 0


def test_what_was_kept_from_before_is_not_a_speed(tmp_path, clock):
    pace = Pace(tmp_path / "pace.json", clock)
    for _ in analysis(pace, clock):
        pass
    before = dict(pace.rates)
    pace.begin("a", 10.0)  # the video drawn again: nothing is read
    pace.told("detect", 1.0)
    clock.now += 0.1
    pace.told("track", 1.0)
    pace.told("render", 0.0)
    clock.now += 60.0
    pace.told("render", 1.0)
    pace.end(True)
    assert pace.rates == {**before, "render": 6.0}


def test_a_cancelled_analysis_teaches_nothing_more(tmp_path, clock):
    pace = Pace(tmp_path / "pace.json", clock)
    pace.begin("a", 10.0)
    pace.told("detect", 0.0)
    pace.told("detect", 0.5)
    pace.end(False)
    assert pace.left("a") is None and not pace.path.exists()


@pytest.mark.parametrize("kept", ["", "[]", '{"render": null}', "{"])
def test_a_damaged_file_is_as_no_file(tmp_path, kept):
    (tmp_path / "pace.json").write_text(kept, encoding="utf-8")
    assert Pace(tmp_path / "pace.json").rates == {}


class Step:
    def __init__(self, kind, video_s, state="waiting", progress=None, duration_s=None):
        self.kind, self.video_s, self.state, self.progress, self.duration_s = kind, video_s, state, progress, duration_s


def test_steps_are_timed_on_the_running_one_and_on_what_was_learnt(tmp_path):
    pace = StepPace(tmp_path / "pace.json")
    first = [Step("detect", 100.0, "running", 0.5, 60.0), Step("results", None)]
    assert pace.left(first) == {"s": 60, "sure": False}  # the results were never timed here
    pace.learn(Step("detect", 100.0, "done", 1.0, 120.0))
    pace.learn(Step("results", None, "done", 1.0, 5.0))
    again = StepPace(tmp_path / "pace.json")  # the app was started again
    assert again.left([Step("detect", 50.0), Step("results", None)]) == {"s": 65, "sure": True}


def test_a_long_step_never_timed_says_nothing(tmp_path):
    steps = [Step("scan", 100.0, "running", None, 30.0), Step("detect", 100.0)]
    assert StepPace(tmp_path / "pace.json").left(steps) == {"s": None, "sure": False}
