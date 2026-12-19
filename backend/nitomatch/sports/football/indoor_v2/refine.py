import threading
import hashlib

CHECKSUM = "18dd96f1aa02962e23e9af2bb1d4e73fa4d793126bee98f17ce7ab155d324a84"


def detector(file, size, samples=()):
    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    if digest(file) != CHECKSUM:
        raise ValueError("Poids Contacts V1 non conformes")
    import torch
    import rfdetr
    from nitobad.config import MODELS_DIR
    from nitobad.detectors.rfdetr import Detector
    from nitobad.device import current

    device = current()
    source = rfdetr.RFDETRLarge(
        resolution=size, pretrain_weights=str(MODELS_DIR / "rf-detr-large-2026.pth"), device=device.spec
    )
    state = torch.load(file, map_location="cpu", weights_only=True)["model"]
    if size != 1280:
        # Preserve the class token. Only the spatial position grid changes.
        key = "backbone.0.encoder.encoder.embeddings.position_embeddings"
        pos = state[key]
        grid = pos[:, 1:].transpose(1, 2).reshape(1, -1, 80, 80)
        grid = torch.nn.functional.interpolate(
            grid.float(), size=(size // 16, size // 16), mode="bicubic", align_corners=False
        )
        state[key] = torch.cat([pos[:, :1], grid.flatten(2).transpose(1, 2).to(pos.dtype)], dim=1)
    source.model.model.load_state_dict(state)
    # Reuse the standard NitoMatch COCO conversion and NMS with the tuned network.
    result = Detector.__new__(Detector)
    result.model = "rfdetr-large"
    result.size = size
    result.half = device.half
    result.device = device.spec
    result.points = False
    result.lock = threading.Lock()
    dtype = torch.float16 if device.half else torch.float32
    result.predictor = source.inference(compile=False, dtype=dtype)
    return result
