# Third-party notices

NitoMatch is licensed under the GNU AGPL-3.0 (see [LICENSE](LICENSE)). It uses the
following third-party software and models. Model weights are downloaded at install or
first use and are not stored in this repository.

## Models

| Component | Use | Licence | Source |
|---|---|---|---|
| Ultralytics YOLO11 (code and `yolo11m-pose.pt` weights) | player pose | AGPL-3.0 | https://github.com/ultralytics/ultralytics |
| Ultralytics YOLO11 (`yolo11n.pt`, `yolo11s.pt`, `yolo11m.pt` weights) and its ByteTrack tracker | football: players and ball, tracking | AGPL-3.0 | https://github.com/ultralytics/ultralytics |
| TrackNetV3 + InpaintNet (architecture adapted in `backend/nitobad/shuttle.py`, checkpoints) | shuttle tracking | MIT | https://github.com/qaz812345/TrackNetV3 |

## Main libraries

| Library | Licence |
|---|---|
| PyTorch, torchvision | BSD-3-Clause |
| OpenCV (opencv-python-headless) | Apache-2.0 |
| NumPy, SciPy | BSD-3-Clause |
| Pillow | MIT-CMU (HPND) |
| PyYAML | MIT |
| lap (linear assignment, used by the tracker) | BSD-2-Clause |
| FastAPI, Starlette, Pydantic, Uvicorn | MIT / BSD-3-Clause |
| FFmpeg (external program, not bundled; in the Docker image from Debian) | LGPL-2.1+ / GPL-2.0+ depending on the build |
| Vue, Vue Router, vue-i18n, Vite | MIT |

## TrackNetV3 licence

```
MIT License

Copyright (c) 2024 qaz812345

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Research credits

- Chen et al., *TrackNetV3: Enhancing ShuttleCock Tracking with Augmentations and
  Trajectory Rectification* (2023).
- Liu & Wang, *MonoTrack: Shuttle trajectory reconstruction from monocular badminton
  video* (CVPR Workshops 2022) — inspiration for the 3D flight fitting.
