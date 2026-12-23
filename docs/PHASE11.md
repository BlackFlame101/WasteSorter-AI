# Phase 11 local application

WasteSorter AI has four sections: Classify, Live camera, Experiments, and About. The default model is the frozen calibrated MobileNetV3-Large deployment checkpoint on CPU. CPU and available CUDA are selectable. Model loading verifies local artifacts and uses an in-process cache. Only the selected checkpoint receives the frozen C2 policy. The 12 comparison checkpoints use uncalibrated probabilities.

From the project root in PowerShell, using the existing PyTorch environment:

```powershell
uv pip install --python .\.venv\Scripts\python.exe --cache-dir .uv-cache -r app/requirements.txt
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = 'false'
.\.venv\Scripts\python.exe -m streamlit run app/main.py --server.address 127.0.0.1 --server.headless true --server.maxUploadSize 10 --server.port 8501
```

Open http://127.0.0.1:8501. For an offline install from a provisioned wheelhouse, add `--no-index --find-links <wheelhouse>` to the install command. Running the installed app needs no package registry or model downloads.

## Architecture

| Module | Responsibility |
| --- | --- |
| app/main.py | Streamlit pages, upload UI, model comparison, explanations and camera controls |
| app/services.py | Input validation, artifact verification, offline model reconstruction, per-model locking and application server timing |
| app/camera.py | Local OpenCV capture, one worker and one latest display frame, stability and display-only smoothing |
| app/dashboard.py | Read-only tables from existing Phase 1–10 reports |
| src/calibrated_inference.py | Shared timed inference, raw and calibrated confidence, threshold decision, Grad-CAM heatmap and overlay |
| app/verify.py | Accepted-artifact checks, latency measurement, local UI and camera probe, regression reporting |

The camera belongs to the machine hosting Streamlit. Capture and inference run on separate workers. Inference reads only the newest frame. The browser requests one loopback JPEG snapshot at a time. Each request serves the latest available frame, while the browser polls the local prediction status separately, without scheduled Streamlit reruns. Live inference uses a one-thread CPU budget to reduce contention with capture and display. The camera requests 640 x 480 MJPEG at 30 FPS and displays the observed capture and prediction rates separately. Stop or leaving the page signals worker shutdown. Lost UI polling expires its lease; the backend releases after its current capture call returns. Moving-average display confidence does not affect the frame classification or rejection. Grad-CAM is on demand in Classify.

## Verification

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe -u -m app.verify
```

Use a permitted supported development validation JPEG from the frozen manifest. In **Classify**, upload it with a lowercase or uppercase JPG/JPEG/PNG extension, click **Classify**, and check the original, all five probabilities, measured timing and threshold status. Enable **Compare a second model** and choose WasteCNN to check that its probabilities are labeled uncalibrated. Check **Explain prediction**, classify again, and switch among Overlay, Heatmap and Original. Open **Experiments** to verify that the validation-only tables and saved plots appear. Save local browser screenshots under `reports/phase11/screenshots/` showing these views.

For real camera verification, open the app on a machine with a connected webcam and allow Windows desktop camera access. Open **Live camera**, select index 0 or the appropriate device index and click **Start camera**. Confirm advancing frames, positive processed FPS and measured classification latency. Move a supported material into and out of view and confirm frame stability and display smoothing update separately. Click **Stop camera**, confirm the camera indicator turns off, then start it again and change pages to verify release. A failed camera-open attempt should display a clear error. Do not save personal test images.

Phase 11 latency is server-side and measured separately from core inference. The app timing includes input validation, decoding, inference-wrapper overhead and any requested explanation. Browser transfer/render time is outside these numbers. The automated latency run excludes optional Grad-CAM and uses 50 warmups and 300 frozen validation images. Local outputs are in `reports/phase11/`.
