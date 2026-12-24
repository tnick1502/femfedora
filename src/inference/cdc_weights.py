"""Pinned research exports. Only the native CatBoost bytes are deserialized.

These particular joblib files contain one zlib-compressed pickle each.
Treat the envelope as data. Never execute pickle globals or reducers.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import pickletools
import zlib

ROOT = Path(__file__).resolve().parents[2]
EXPORTS = ROOT / "models/exported"
PTB = "preterm_woman/model.joblib"
HDP = "preeclampsia_cdc/tuned_2023_catboost_08d1effab5f7.joblib"
HDP_REFIT = "preeclampsia_cdc/global_full_cv_2023_2024_catboost_97a167526785.joblib"
FILENAMES = {"ptb": PTB, "hdp": HDP}
# From Leogelv/femfedora-ml, models/registry/artifacts.sha256. Anchor
# the profile as well as the weights, independently of neighboring manifests.
DIGESTS = {
    PTB: "a9de1e15430866d9863e6c2d48541cf97319f9b2fa9a89584460e8f130b8f2da",
    "preterm_woman/profile.json": "41b8f20df83724c66317ec665ea60f1e22816f74d6f5b28dc57f33b86aa47921",
    "preterm_woman/manifest.json": "9e8663e1970cc47f1059bd8ee9c4be6f0ef1eab9132b6410d71a4c27d7b419d8",
    "preterm_woman/feature_importance.json": "bf559708cc2f012deed1082a2018dfcd7d5c2120d1ee1f324a2dcb2df6110d2a",
    HDP: "e3526d26a7d85e5edea9c6c57392ccdeff9880ffe39f17873caa68b168c591bb",
    HDP.replace(".joblib", ".json"): "33b64902699d16b76f3422424431c1c7241205cf6aad95f141e6102f1f3d16f0",
    HDP_REFIT: "bacc458f3627bdf9c832e60ff042a5d253898c78207d5d4f6118f7b11e87bb10",
    HDP_REFIT.replace(".joblib", ".json"): "55dac874166baf08e8d398b38121bad85ec056dc70fec0367c4ead32c2b9df61",
}


def checked_bytes(name: str, root: Path = EXPORTS) -> bytes:
    expected = DIGESTS[name]
    data = (root / name).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unverified CDC artifact: {name}")
    return data


@lru_cache(maxsize=2)
def load_catboost(name: str, root: Path = EXPORTS):
    from catboost import CatBoostClassifier

    data = checked_bytes(FILENAMES[name], root)
    models = [value for op, value, _ in pickletools.genops(zlib.decompress(data))
              if op.name == "BINBYTES" and value.startswith(b"CBM1")]
    if len(models) != 1:
        raise ValueError("Expected one native CatBoost model")
    model = CatBoostClassifier()
    model.load_model(blob=models[0])
    return model
