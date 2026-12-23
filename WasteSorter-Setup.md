# WasteSorter AI | Windows classroom demo

**Before class** — Complete steps 1–5 with internet available.  
**On presentation day** — Start at step 4. You only need this laptop.

## 1. Check the laptop

Use Windows 10 or 11 (64-bit), Chrome or Edge and a webcam. Allow about 5 GB of free space. The demo runs on the CPU. All 13 models are included. You can skip Node.js, npm, CUDA and model training.

Open PowerShell and run

```powershell
py -3.11 --version
```

If it prints **Python 3.11.x**, continue to step 2. Otherwise install [Python 3.11.9 for Windows](https://www.python.org/downloads/release/python-3119/). Choose **Windows installer (64-bit)**, include the Python launcher and check **Add Python to PATH**. Reopen PowerShell and repeat the command.

## 2. Extract the entire archive

1. Right-click **WasteSorter-AI-Demo.zip** and select **Extract All**.
2. Choose a short writable folder such as `C:\Demo`.
3. Open the extracted **WasteSorter-AI** folder. You should see **Setup.bat**, **Start-WasteSorter.bat**, **app** and **data** together.

Run both scripts from the extracted folder. Keep the folder in the same location after setup.

## 3. Install and verify once

1. Stay connected to the internet and double-click **Setup.bat**.
2. Let it download dependencies and check all 13 models. Keep the window open until you see both lines below.

```text
Offline model checks passed.
Setup passed. Run Start-WasteSorter.bat.
```

3. Press a key to close the setup window. If setup fails, take a screenshot of the first error before closing it.

## 4. Start the app every time

1. Double-click **Start-WasteSorter.bat**.
2. Wait for the terminal to print a WasteSorter AI address, for example `http://127.0.0.1:8765`.
3. Copy the **exact address printed** into Chrome or Edge. The port number may change.
4. Keep the terminal open throughout the demo. Opening index.html directly will bypass the local server.
5. When finished, press **Ctrl+C** in the terminal. Confirm if prompted.

## 5. Rehearse before class

- [ ] **Upload.** In **Scan**, choose **Upload image** and open `data\samples\metal.png`. Check that five class scores appear. Four other sample images are in the same folder.
- [ ] **Compare.** Click **Compare models**, then **Compare all models**. Wait for **13 configurations complete**. The first run can take longer while models load.
- [ ] **Explain.** Select MobileNetV3-Large 25% on the left and WasteCNN 25% on the right. Choose **Each predicted class**, then **Explain predictions**. Check both heatmaps.
- [ ] **Camera.** Go to **Scan → Live camera → Smart Scan → Start camera**. Allow camera access. Sit normally with empty hands, click **Calibrate background** and stay still for two seconds. Hold one item near the center, away from your face. Check the crop preview, then try **Freeze frame**.
- [ ] **Experiments.** Open the dashboard and select **Domain adaptation**. Check that the table and chart appear.
- [ ] **Offline rehearsal.** Stop the server, disconnect Wi-Fi, repeat step 4 and try an upload, comparison and camera scan. Keep a backup video available.

The five samples are public validation examples. Predictions can be wrong, and an uncertain result is a valid outcome.

## Quick fixes

| Problem | What to do |
|---|---|
| Python or py is missing | Install Python 3.11 x64 with its launcher, reopen PowerShell and repeat step 1. |
| Setup closes or fails | Open the extracted folder, type powershell in File Explorer's address bar and press Enter. Run `.\Setup.bat` to keep the error visible. |
| Page unavailable or Failed to fetch | Check that the terminal is running. Open its current URL and press Ctrl+F5. |
| Camera unavailable | Close Teams, Zoom and other camera apps. Allow camera access in Windows and the browser. Try again. |
| Smart Scan misses the object | Recalibrate without the item. Try Standard Scan or upload a sample if time is short. |
| Grad-CAM unavailable | Choose a WasteCNN or MobileNetV3-Large configuration. |
