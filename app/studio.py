"""Local-only WasteSorter UI. Run python -m app.studio."""
import asyncio
import errno
import base64
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import torch
from tornado.web import Application, RequestHandler, StaticFileHandler, HTTPError
from app.services import POLICY, read

from app.services import MAX_BYTES, REPORTS, catalog, load_engine, selected_key
from src.manifest_dataset import CLASS_NAMES

worker = ThreadPoolExecutor(1)
models = {'waste_cnn': 'WasteCNN, original', 'mobilenet_v3_small_pretrained': 'MobileNetV3-Small pretrained, original', 'mobilenet_v3_large_pretrained': 'MobileNetV3-Large pretrained, original', 'efficientnet_b0_pretrained': 'EfficientNet-B0 pretrained, original', 'mobilenet_v3_small_scratch': 'MobileNetV3-Small scratch, original', 'waste_cnn-adapt-0': 'WasteCNN, control', 'waste_cnn-adapt-0.1': 'WasteCNN, 10%', 'waste_cnn-adapt-0.25': 'WasteCNN, 25%', 'waste_cnn-adapt-0.5': 'WasteCNN, 50%', 'mobilenet_v3_large_pretrained-adapt-0': 'MobileNetV3-Large pretrained, control', 'mobilenet_v3_large_pretrained-adapt-0.1': 'MobileNetV3-Large pretrained, 10%', 'mobilenet_v3_large_pretrained-adapt-0.25': 'MobileNetV3-Large pretrained, 25%', 'mobilenet_v3_large_pretrained-adapt-0.5': 'MobileNetV3-Large pretrained, 50%'}
devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
engine = lru_cache(3)(load_engine)
plots = dict(efficiency="phase7/sample-efficiency", frontier="phase9/pareto-frontier",
             reliability="phase10/deployment-reliability", coverage="phase10/deployment-confidence-coverage",
             public="phase12/public-diagnostics", personal="phase12/personal-diagnostics")


def reports():
    import json
    return json.loads(Path(__file__).with_name("demo-tables.json").read_text(encoding="utf8"))

def final_evaluation(scope):
    return reports()["tables"].get(scope)


def predict(key, device, contents, explain, target):
    runner = engine(key, device)
    _, result = runner.upload(contents, explain=explain, target=target)
    result.pop("metadata")
    result["explainable"] = runner.explainable
    if explain:
        cam = result.pop("gradcam")
        result["cam"] = dict(status=cam["status"], label=CLASS_NAMES[cam["target_class_index"]])
        for field in ("overlay", "heatmap"):
            buffer = BytesIO()
            cam[field].save(buffer, "PNG")
            result["cam"][field] = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    return result


class API(RequestHandler):
    def prepare(self):
        if self.request.host != self.settings["studio_host"]:
            raise HTTPError(403)
        self.set_header("Cache-Control", "no-store")

    async def get(self, route):
        if route == "config":
            self.write(dict(models=models, threshold=read(POLICY)["threshold"], selected=selected_key(), devices=devices, labels=list(CLASS_NAMES)))
        elif route == "reports":
            self.write(await asyncio.to_thread(reports))
        elif route in plots:
            if route in ("personal", "public") and not final_evaluation(route):
                raise HTTPError(404)
            self.set_header("Content-Type", "image/png")
            self.write((REPORTS / (plots[route] + ".png")).read_bytes())
        else:
            raise HTTPError(404)

    async def post(self, route):
        if route not in ("scan", "locate") or self.request.headers.get("X-Scanner") != "local":
            raise HTTPError(403)
        if route == "locate":
            from app.smart_scan import proposal
            try:
                self.write(await asyncio.get_running_loop().run_in_executor(worker, proposal, self.request.body))
            except ValueError as exc:
                self.set_status(400)
                self.write(dict(error=str(exc)))
            return
        key, device = self.get_argument("model"), self.get_argument("device")
        target = self.get_argument("target", "")
        if key not in models or device not in devices or target not in ("", "0", "1", "2", "3", "4"):
            raise HTTPError(400)
        try:
            self.write(await asyncio.get_running_loop().run_in_executor(
                worker, predict, key, device, self.request.body,
                self.get_argument("explain", "") == "1", int(target) if target else None))
        except ValueError as exc:
            self.set_status(400)
            self.write(dict(error=str(exc)))


async def main():
    app = Application([(r"/api/(\w+)", API), (r"/(.*)", StaticFileHandler,
                       dict(path=str(Path(__file__).parent / "web"), default_filename="index.html"))])
    for port in range(8765, 8786):
        try:
            app.listen(port, address="127.0.0.1", max_body_size=MAX_BYTES)
        except OSError as exc:
            if exc.errno not in (errno.EADDRINUSE, 10048) or port == 8785:
                raise
            print(f"Port {port} is busy. Trying {port + 1}...", flush=True)
            continue
        app.settings["studio_host"] = f"127.0.0.1:{port}"
        print(f"WasteSorter AI http://127.0.0.1:{port}", flush=True)
        break
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
