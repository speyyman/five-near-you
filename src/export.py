"""Export photo -> attention score as one ONNX file for the browser, in full and 8-bit form, and check both on fold 0.

Usage: export.py
The check uses a head trained without fold 0; the shipped head is then trained on every photo.
Input: 224x224 RGB pixels 0-255, shape (n, 224, 224, 3). Output: score 1-100. Holds learned weights only, no photo data.
"""
import gzip, time
import numpy as np, onnx, onnxruntime as ort, pandas as pd, timm, torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image
from scipy.stats import spearmanr
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from prepare import ROOT
from compare import features, y, fold

ARCH, WEB = "vit_small_patch14_dinov2.lvd142m", ROOT / "web/model"


class Scorer(torch.nn.Module):
    def __init__(self, rows):
        super().__init__()
        X = features("dinov2s").astype(np.float64)[rows]
        sc = StandardScaler().fit(X)
        rf = RBFSampler(gamma=.25 / X.shape[1], n_components=4096, random_state=0).fit(X)
        ri = Ridge(1).fit(rf.transform(sc.transform(X)), y[rows])
        kw = {"img_size": 224}
        self.net = timm.create_model(ARCH, pretrained=True, num_classes=0, **kw).eval()
        cfg = timm.data.resolve_model_data_config(self.net, args=kw)
        t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        for n, v in dict(mean=t(cfg["mean"]) * 255, std=t(cfg["std"]) * 255, mu=t(sc.mean_), sd=t(sc.scale_), W=t(rf.random_weights_),
                         b=t(rf.random_offset_), coef=t(ri.coef_ * np.sqrt(2 / 4096)).reshape(-1, 1), c0=t(ri.intercept_)).items():
            self.register_buffer(n, v)

    def forward(self, rgb):
        e = self.net(((rgb - self.mean) / self.std).permute(0, 3, 1, 2))
        e = (e / e.norm(dim=1, keepdim=True) - self.mu) / self.sd
        return (torch.cos(e @ self.W + self.b) @ self.coef + self.c0).clamp(1, 100).squeeze(1)


def pixels(path):
    """Same steps as timm's evaluation transform: short side to 224 (bicubic), then the central square."""
    im = Image.open(ROOT / path).convert("RGB")
    s = 224 / min(im.size)
    w, h = (224 if v == min(im.size) else int(224 * v / min(im.size)) for v in im.size)
    im = im.resize((w, h), Image.BICUBIC)
    l, t = round((w - 224) / 2), round((h - 224) / 2)
    return np.asarray(im.crop((l, t, l + 224, t + 224)), np.float32)[None]


def export(model, stem):
    full, small = WEB / f"{stem}.onnx", WEB / f"{stem}_int8.onnx"
    torch.onnx.export(model, (torch.zeros(1, 224, 224, 3),), str(full), input_names=["rgb"], output_names=["score"],
                      opset_version=18, dynamo=True, external_data=False)
    quantize_dynamic(str(full), str(small), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm"])
    for f in (full, small):
        strip(f)
    return full, small


def strip(path):
    """Remove the exporter's debug notes, which include file paths from this computer."""
    m = onnx.load(str(path))
    m.doc_string = m.graph.doc_string = ""
    parts = [m, m.graph, *m.graph.node, *m.graph.initializer, *m.graph.value_info, *m.graph.input, *m.graph.output, *m.functions]
    for x in parts + [n for fn in m.functions for n in fn.node]:
        x.doc_string = ""
        if hasattr(x, "metadata_props"):
            del x.metadata_props[:]
    onnx.save(m, str(path))


if __name__ == "__main__":
    WEB.mkdir(parents=True, exist_ok=True)
    timm.layers.set_exportable(True)
    df = pd.read_csv(ROOT / "out/photos.csv")
    te = np.flatnonzero(fold == 0)[:800]
    model = Scorer(fold != 0)
    with torch.inference_mode():
        ref = np.array([model(torch.from_numpy(pixels(df.path[i]))).item() for i in te])
    print(f"torch: RMSE {np.sqrt(((ref - y[te]) ** 2).mean()):.3f} on {len(te)} held-out photos")
    for f in export(model, "check"):
        s = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
        t = time.time()
        p = np.array([s.run(None, {"rgb": pixels(df.path[i])})[0][0] for i in te])
        print(f"{f.name}: {f.stat().st_size / 1e6:.0f} MB, RMSE {np.sqrt(((p - y[te]) ** 2).mean()):.3f}, Spearman {spearmanr(p, y[te])[0]:.3f}, "
              f"gap to torch mean {abs(p - ref).mean():.2f} max {abs(p - ref).max():.2f}, {(time.time() - t) / len(te) * 1000:.0f} ms a photo")
        f.unlink()
    for f in export(Scorer(np.ones(len(y), bool)), "attention"):
        packed = f.with_name(f.name + ".gz")
        packed.write_bytes(gzip.compress(f.read_bytes(), 9, mtime=0))
        print("shipped", packed.name, f"{packed.stat().st_size / 1e6:.1f} MB")
