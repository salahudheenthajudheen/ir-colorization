"""Web frontend + inference API for the IR colorization MVP.

- GET  /               server-rendered demo page (upload / sample tiles)
- POST /api/colorize   JSON API used by the static frontend in web/
                       (multipart field "tile" -> {"input": b64, "output": b64})
- GET  /api/samples    list of bundled sample tile names

CORS is enabled on /api/* so the static frontend can be hosted elsewhere
(e.g. Cloudflare Pages) and call this server.

Run:  python src/app.py   (serves on http://127.0.0.1:5001)
"""

import base64
import os
import sys

import cv2
import numpy as np
import torch
import yaml
from flask import Flask, render_template_string, request

sys.path.insert(0, os.path.dirname(__file__))
from dataset import resolve_device
from evaluate import load_generator, to_uint8
from infer import apply_ndwi_water_nudge, compute_ndwi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/mvp_config.yaml")))
device = resolve_device(cfg["train"].get("device", "auto"))
G, S = load_generator(os.path.join(ROOT, "outputs/checkpoints/latest.pt"), device)

app = Flask(__name__)

PAGE = """
<!doctype html><title>IR Colorization MVP</title>
<style>
 body{font-family:system-ui;max-width:900px;margin:2rem auto;padding:0 1rem;color:#222}
 h1{font-size:1.4rem} .row{display:flex;gap:1rem;flex-wrap:wrap;margin-top:1rem}
 figure{margin:0} img{width:256px;image-rendering:pixelated;border:1px solid #ccc;border-radius:6px}
 figcaption{text-align:center;font-size:.85rem;color:#555;margin-top:.3rem}
 .samples img{width:96px;cursor:pointer} form{margin-top:1rem}
 .card{background:#f6f6f8;border-radius:10px;padding:1rem;margin-top:1rem}
</style>
<h1>🌡️ IR Image Colorization — MVP demo</h1>
<p>Upload a single-channel IR tile (256×256 grayscale PNG), or click a sample.
The Pix2Pix generator colorizes it; an NDWI-based placeholder nudges water toward blue.</p>
<div class=card>
<form method=post enctype=multipart/form-data>
 <input type=file name=tile accept=image/png>
 <button type=submit>Colorize</button>
</form>
<p class=samples>Samples:
{% for s in samples %}
 <a href="/?sample={{s}}"><img src="/static-tile/{{s}}" title="{{s}}"></a>
{% endfor %}
</p>
</div>
{% if result %}
<div class=row>
 <figure><img src="data:image/png;base64,{{result.ir}}"><figcaption>Input IR</figcaption></figure>
 <figure><img src="data:image/png;base64,{{result.rgb}}"><figcaption>Colorized output</figcaption></figure>
 {% if result.gt %}<figure><img src="data:image/png;base64,{{result.gt}}"><figcaption>Ground truth RGB</figcaption></figure>{% endif %}
</div>
{% endif %}
"""


def png_b64(img_bgr):
    ok, buf = cv2.imencode(".png", img_bgr)
    return base64.b64encode(buf).decode()


def colorize(ir: np.ndarray) -> np.ndarray:
    ir_t = torch.from_numpy(ir[None, None].astype(np.float32) / 127.5 - 1.0).to(device)
    with torch.no_grad():
        rgb = to_uint8(G(S(ir_t) if S else ir_t)[0])
    strength = cfg["infer"].get("ndwi_water_nudge", 0.25)
    if strength > 0:
        g = rgb[..., 1].astype(np.float32)
        ndwi = compute_ndwi(g, rgb.mean(axis=-1)) * (rgb.mean(axis=-1) < 100)
        rgb = apply_ndwi_water_nudge(rgb, ndwi, strength)
    return rgb


@app.after_request
def add_cors(resp):
    if request.path.startswith("/api/"):
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


@app.route("/api/samples")
def api_samples():
    return {"samples": sorted(os.listdir(os.path.join(ROOT, "data/tiles/ir")))[:6]}


@app.route("/api/colorize", methods=["POST", "OPTIONS"])
def api_colorize():
    if request.method == "OPTIONS":
        return "", 204
    ir = None
    if request.files.get("tile"):
        data = np.frombuffer(request.files["tile"].read(), np.uint8)
        ir = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    elif request.form.get("sample"):
        name = os.path.basename(request.form["sample"])
        ir = cv2.imread(os.path.join(ROOT, "data/tiles/ir", name), cv2.IMREAD_GRAYSCALE)
    if ir is None:
        return {"error": "send a PNG as multipart field 'tile' or a 'sample' name"}, 400
    if ir.shape != (256, 256):
        ir = cv2.resize(ir, (256, 256))
    rgb = colorize(ir)
    return {
        "input": png_b64(cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)),
        "output": png_b64(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)),
    }


@app.route("/static-tile/<name>")
def static_tile(name):
    path = os.path.join(ROOT, "data/tiles/ir", os.path.basename(name))
    return open(path, "rb").read(), 200, {"Content-Type": "image/png"}


@app.route("/", methods=["GET", "POST"])
def index():
    samples = sorted(os.listdir(os.path.join(ROOT, "data/tiles/ir")))[:6]
    result = None
    ir = gt_name = None
    if request.method == "POST" and request.files.get("tile"):
        data = np.frombuffer(request.files["tile"].read(), np.uint8)
        ir = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    elif request.args.get("sample"):
        gt_name = os.path.basename(request.args["sample"])
        ir = cv2.imread(os.path.join(ROOT, "data/tiles/ir", gt_name), cv2.IMREAD_GRAYSCALE)
    if ir is not None:
        if ir.shape != (256, 256):
            ir = cv2.resize(ir, (256, 256))
        rgb = colorize(ir)
        result = {
            "ir": png_b64(cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)),
            "rgb": png_b64(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)),
            "gt": None,
        }
        if gt_name:
            gt = cv2.imread(os.path.join(ROOT, "data/tiles/rgb", gt_name))
            if gt is not None:
                result["gt"] = png_b64(gt)
    return render_template_string(PAGE, samples=samples, result=result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001)
