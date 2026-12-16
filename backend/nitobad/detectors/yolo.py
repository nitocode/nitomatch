"""Ultralytics YOLO: the pieces the sports share to run it (imported only when a YOLO model is used)."""

from __future__ import annotations


def device_name(device) -> int | str:
    """A device of nitobad.device in the spelling Ultralytics expects: an index for CUDA, a string for the others."""
    if device.kind == "cuda":
        return device.index
    return f"xpu:{device.index}" if device.kind == "xpu" else device.spec


def precision(half: bool) -> dict:
    """Half precision option: `quantize=16` in recent Ultralytics, `half=True` in older ones."""
    if not half:
        return {}
    from ultralytics.cfg import DEFAULT_CFG_DICT

    return {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}


def on_card_predictor(pose: bool = False):
    """Ultralytics' detection predictor (its pose predictor with `pose`), resizing and padding the frames on the
    graphics card.

    The stock predictor letterboxes every frame on the processor (OpenCV: about 5 ms for a 1080p frame) while the
    card waits. This one sends the decoded frame as it is and letterboxes it there, with the geometry of Ultralytics'
    LetterBox (its own parameters), so the boxes are scaled back as before; the pixels differ only by OpenCV's
    rounding. On an RTX 4060 laptop, two minutes of 1080p at 60 fps (7193 frames): 188 s -> 151 to 163 s (the card
    heats up), 108361 boxes against 108432. Frames of different sizes, or the processor, go the stock way."""
    import torch
    import torch.nn.functional as F
    from ultralytics.data.augment import LetterBox
    from ultralytics.models.yolo.detect import DetectionPredictor
    from ultralytics.models.yolo.pose import PosePredictor

    class OnCardPredictor(PosePredictor if pose else DetectionPredictor):
        def preprocess(self, im):
            if isinstance(im, torch.Tensor) or self.device.type == "cpu" or len({x.shape for x in im}) != 1:
                return super().preprocess(im)
            # the stock pre_transform's choice: the smallest rectangle when the frames have one size
            auto = bool(self.args.rect) and not self.scale_fill and self.model.format == "pt"
            p = LetterBox(self.imgsz, auto=auto, scale_fill=self.scale_fill, stride=self.model.stride).get_params(
                {"img": im[0]}
            )
            h, w = im[0].shape[:2]
            x = torch.empty((len(im), h, w, 3), dtype=torch.uint8, device=self.device)
            for i, frame in enumerate(im):
                x[i].copy_(torch.from_numpy(frame))  # a crop is a strided view: torch copies what it needs
            x = x.permute(0, 3, 1, 2).flip(1).float()  # BHWC BGR -> BCHW RGB
            new_w, new_h = p["new_unpad"]
            if (new_h, new_w) != (h, w):
                x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
            x = F.pad(x, (p["left"], p["right"], p["top"], p["bottom"]), value=114.0).div_(255)
            x = x.half() if self.model.fp16 else x
            if self.args.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            return x

    return OnCardPredictor
