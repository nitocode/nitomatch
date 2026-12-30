# Third-party notices

NitoMatch is licensed under the GNU AGPL-3.0 (see [LICENSE](LICENSE)). It uses the
following third-party software and models. Model weights are downloaded at install or
first use and are not stored in this repository. The detectors come from one of two families,
chosen at install (`requirements-yolo.txt`, the default, or `requirements-rfdetr.txt`): an
install or image with RF-DETR holds no Ultralytics code or weights.

## Models

| Component | Use | Licence | Source |
|---|---|---|---|
| Ultralytics YOLO11 (code and `yolo11m-pose.pt` weights; the default detector family) | player pose (badminton, goalkeeper, shirt numbers) | AGPL-3.0 | https://github.com/ultralytics/ultralytics |
| Ultralytics YOLO11 (`yolo11n.pt`, `yolo11s.pt`, `yolo11m.pt` weights) | football: players and ball (default detector) | AGPL-3.0 | https://github.com/ultralytics/ultralytics |
| RF-DETR (code, and the Nano, Medium, Large and Keypoint Preview weights; the other detector family, installed with `requirements-rfdetr.txt`) | football: players and ball; player pose (badminton, goalkeeper, shirt numbers) | Apache-2.0 | https://github.com/roboflow/rf-detr |
| DINOv2 (the backbone inside RF-DETR) | (part of RF-DETR) | Apache-2.0 | https://github.com/facebookresearch/dinov2 |
| ByteTrack (method and code, ported in `backend/nitomatch/sports/football/bytetrack.py`) | football: tracking | MIT | https://github.com/ifzhang/ByteTrack |
| TrackNetV3 + InpaintNet (architecture adapted in `backend/nitobad/shuttle.py`, checkpoints) | shuttle tracking | MIT | https://github.com/qaz812345/TrackNetV3 |
| TrackNetV3 fine-tuned on beach volleyball (`tracknet_best.pt`, downloaded only with `--beach-volleyball`)¹ | volleyball vA: ball | MIT | https://huggingface.co/deadfast/beach-volley-vision-models |
| WASB-SBDT (HRNet ball detector, network copied in `backend/nitobad/wasb_net.py`, `wasb_tennis_best.pth.tar` tennis weights) | tennis: ball; the network of table tennis's | MIT | https://github.com/nttcom/WASB-SBDT |
| UpliftingTableTennis (`wasb/model.pt`, the WASB network trained on table tennis by Kienzle et al., University of Augsburg) | table tennis: ball | GPL-3.0 | https://github.com/KieDani/UpliftingTableTennis |
| Table finder (`table.pt`: `inference_tabledetection/hrnet/model.pt` of UpliftingTableTennis, taught further for NitoMatch by `backend/nitomatch/sports/table_tennis/find_table_train.py`)³ | table tennis: the corners of the table | GPL-3.0 | https://github.com/yluom/nitomatch/releases |
| Reader of the umpire's board (`board.npz`, taught for NitoMatch from scratch by `backend/nitomatch/sports/table_tennis/board_train.py`)² | table tennis: the score on the board | AGPL-3.0 | https://github.com/yluom/nitomatch/releases |
| HRNet (the network inside WASB-SBDT) | (part of WASB-SBDT) | MIT | https://github.com/HRNet/deep-high-resolution-net.pytorch |

¹ Fine-tuned from TrackNetV3 on 12 hand-annotated beach volleyball rally clips. The model card
does not say where those clips come from, and they have no stated licence; the weights are
published under the MIT licence, carried forward from TrackNetV3 (licence below).

² Taught on drawn numbers only, no picture or video. They are drawn as seven segments and in twelve fonts under the SIL
Open Font License 1.1, which `board_train.py` fetches from https://github.com/google/fonts: Oswald, Bebas Neue, Anton,
Archivo Narrow, Archivo Black, Roboto Condensed, Barlow Condensed, League Gothic, Fjalla One, Saira Condensed, Arimo,
Overpass. Neither NitoMatch nor the model holds a font.

³ Taught on tables drawn over free photos of other things, and on 15 free photos of tables. All are listed with their
author and licence in `backend/nitomatch/sports/table_tennis/table_photos.json`, and fetched from Wikimedia Commons and
Flickr by those who train or check the finder. Neither NitoMatch nor the model holds a photo.

## Pictures and shapes

| Component | Use | Licence | Source |
|---|---|---|---|
| MakeHuman: base body, skeleton, targets, and system assets (skin, eyes, hair, clothes, shoes); © Data Collection AB, Joel Palmius, Jonas Hauquier, Manuel Bastioni | badminton and table tennis: the players of the 3D replay (`frontend/src/lib/figure/player.glb`, made by `frontend/scripts/player.mjs`) | CC0-1.0 | https://github.com/makehumancommunity/makehuman, https://static.makehumancommunity.org |

## Main libraries

| Library | Licence |
|---|---|
| PyTorch, torchvision | BSD-3-Clause |
| OpenCV (opencv-python-headless) | Apache-2.0 |
| PyAV (`av`: reads the frames of a video for the football engine; its wheels carry FFmpeg's libraries, built LGPL-3.0+) | BSD-3-Clause |
| NumPy, SciPy | BSD-3-Clause |
| Pillow | MIT-CMU (HPND) |
| PyYAML | MIT |
| lap (linear assignment, used by the tracker) | BSD-2-Clause |
| supervision (results of RF-DETR, only with `NITOMATCH_DETECTOR=rfdetr`) | MIT |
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

## ByteTrack licence

```
MIT License

Copyright (c) 2021 Yifu Zhang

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

## WASB-SBDT licence

```
MIT License

Copyright (c) 2023 NTT Communications Corporation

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

The HRNet code it carries (and `wasb_net.py` with it) is "Copyright (c) Microsoft, licensed under the MIT License" (written by Bin Xiao, modified by Bowen Cheng).

## Research credits

- Tarashima et al., *Widely Applicable Strong Baseline for Sports Ball Detection and
  Tracking* (BMVC 2023).
- Kienzle et al., *Uplifting Table Tennis* (WACV 2026), whose table tennis ball and table weights are used.
- Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*
  (ECCV 2022).
- Robinson et al., *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*
  (2025).
- Chen et al., *TrackNetV3: Enhancing ShuttleCock Tracking with Augmentations and
  Trajectory Rectification* (2023).
- Liu & Wang, *MonoTrack: Shuttle trajectory reconstruction from monocular badminton
  video* (CVPR Workshops 2022) — inspiration for the 3D flight fitting.
