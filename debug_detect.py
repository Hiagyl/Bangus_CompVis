"""See what the model really finds, and whether the app's filter rejects it.

    python debug_detect.py            (q = quit, s = save the picture)

GREEN = the app would accept it.  RED = the model found it, but the filter rejected it.
"""
import cv2
import numpy as np

from bangus_detect import AsyncYolo

det = AsyncYolo("yoloe-11s-seg.pt", conf=.05)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
last_print = 0
while True:
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Can't read the camera")
    frame = cv2.resize(frame, (960, 960 * frame.shape[0] // frame.shape[1]))
    r = det.model.predict(frame, conf=.05, imgsz=640, verbose=False)[0]
    view, report = frame.copy(), []
    if r.masks is not None:
        for poly, conf in zip(r.masks.xy, r.boxes.conf.tolist()):
            if len(poly) < 3:
                continue
            poly = poly.astype(np.float32)
            ok_shape = det._check(frame, poly) is not None
            color = (0, 255, 0) if ok_shape else (0, 0, 255)
            cv2.polylines(view, [poly.astype(np.int32)], True, color, 2)
            x, y = poly.min(0).astype(int)
            cv2.putText(view, f"{conf:.2f}", (int(x), max(20, int(y) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2)
            report.append(f"{conf:.2f} {'accepted' if ok_shape else 'REJECTED'}")
    now = cv2.getTickCount() / cv2.getTickFrequency()
    if now - last_print > 1:
        print(report or "model found nothing")
        last_print = now
    cv2.imshow("debug", view)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        cv2.imwrite("debug.png", view)
    if key == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()