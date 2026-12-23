"""Stateless foreground proposal for a stationary webcam. No camera data stored."""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np


@lru_cache(1)
def detector():
    face = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
    if face.empty():
        raise ValueError("OpenCV face detector unavailable. Use Standard Scan.")
    return face


def locate(reference, frame, faces=None):
    h, w = frame.shape[:2]
    if reference.shape != frame.shape:
        raise ValueError("Camera dimensions changed. Calibrate again.")
    # Compensate for moderate global exposure shifts before differencing.
    delta = cv2.GaussianBlur(frame, (5, 5), 0).astype(np.int16)
    delta -= cv2.GaussianBlur(reference, (5, 5), 0)
    shift = np.median(delta[::5, ::5], axis=(0, 1)).astype(np.int16)
    mask = (np.abs(delta - shift).max(axis=2) > 32).astype(np.uint8)
    if mask.mean() > .62:
        return {"status": "Scene changed. Clear the view and recalibrate."}
    if mask.mean() < .006:
        return {"status": "Waiting for an item."}
    if faces is None:
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        faces = detector().detectMultiScale(gray, 1.15, 5, minSize=(28, 28))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    excluded = np.zeros_like(mask)
    for x, y, a, b in faces:
        excluded[max(0,y-b//5):y+b+b//5, max(0,x-a//5):x+a+a//5] = 1
    mask[excluded > 0] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x,y,a,b = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)/(w*h)
        cx,cy = (x+a/2)/w, (y+b/2)/h
        if not (.006 < area < .55 and .21 < cx < .79 and .15 < cy < .85):
            continue
        if excluded[y:y+b,x:x+a].mean() > .12:
            continue
        pad = round(.09 * max(a,b))
        box = [max(0,x-pad)/w, max(0,y-pad)/h, min(w,x+a+pad)/w, min(h,y+b+pad)/h]
        candidates.append((area,box))
    if not candidates:
        return {"status":"Waiting for an item. Hold it near the center, away from your face."}
    candidates.sort(reverse=True)
    if len(candidates)>1 and candidates[1][0] > .45*candidates[0][0]:
        return {"status":"Several changes detected. Show one item."}
    return {"box": candidates[0][1]}


def proposal(body):
    # Two vertically stacked RGB frames, encoded together by the browser.
    from app.services import upload_image
    if len(body)>1024*1024:
        raise ValueError("Camera input too large.")
    image = upload_image(body)
    if image.width != 320 or not 160 <= image.height <= 1280 or image.height % 2:
        raise ValueError("Invalid camera frame pair.")
    pair = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    return locate(*np.split(pair, 2))
