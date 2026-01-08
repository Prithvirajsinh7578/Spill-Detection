from flask import Flask, render_template, request, Response, jsonify
from ultralytics import YOLO
import cv2
import os
import time
import threading  # ✅ Added for VideoStream

app = Flask(__name__)

UPLOAD_FOLDER = "static"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---------------- LOAD MODELS ----------------
face_model = YOLO("best_face.pt").to("cpu")
spill_model = YOLO("best_spill.pt").to("cpu")

# ---------------- UTILITY ----------------
def is_overlap(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return x1 < x2 and y1 < y2

# ---------------- THREADING CLASS ----------------
class VideoStream:
    def __init__(self, src):
        # Use default backend for webcam, FFMPEG for IP stream
        if isinstance(src, int):
            self.cap = cv2.VideoCapture(src)  # 🔥 IMPORTANT
        else:
            self.cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame = None
        self.stopped = False
        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while not self.stopped:
            success, frame = self.cap.read()
            if success:
                self.frame = frame
            else:
                time.sleep(0.05)

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.cap.release()

# ---------------- HOME ----------------
@app.route("/")
def home():
    return render_template("index.html")

# ---------------- IMAGE UPLOAD ----------------
@app.route("/upload_image", methods=["POST"])
def upload_image():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No image"}), 400

    ts = int(time.time())
    input_path = f"{UPLOAD_FOLDER}/input_{ts}.jpg"
    output_name = f"output_{ts}.jpg"
    output_path = f"{UPLOAD_FOLDER}/{output_name}"

    file.save(input_path)
    img = cv2.imread(input_path)

    face_results = face_model.predict(img, conf=0.4, verbose=False)
    faces = [tuple(map(int, b))
             for r in face_results
             for b in r.boxes.xyxy.cpu().numpy()]

    spill_results = spill_model.predict(img, conf=0.4, verbose=False)
    for r in spill_results:
        for box, conf in zip(r.boxes.xyxy.cpu().numpy(),
                             r.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = map(int, box)
            if any(is_overlap((x1, y1, x2, y2), f) for f in faces):
                continue
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, f"Spill {conf:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)

    for x1, y1, x2, y2 in faces:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, "Face",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)

    cv2.imwrite(output_path, img)
    return render_template("index.html", output_image=output_name)

# ---------------- LIVE STREAM ----------------
def gen_frames(source):
    if source == "esp32":
        vs = VideoStream("http://172.20.10.2:81/stream")
    else:
        vs = VideoStream(0)  # webcam

    frame_count = 0
    skip = 2  # process every 2nd frame

    try:
        while True:
            frame = vs.read()
            if frame is None:
                time.sleep(0.01)
                continue

            frame = cv2.resize(frame, (640, 480))
            frame_count += 1
            faces = []

            # Run YOLO only on selected frames
            if frame_count % skip == 0:
                # Resize for faster YOLO inference
                small_frame = cv2.resize(frame, (320, 240))

                # ---------- FACE DETECTION ----------
                face_results = face_model.predict(small_frame, conf=0.4, verbose=False)
                for r in face_results:
                    for b in r.boxes.xyxy.cpu().numpy():
                        x1, y1, x2, y2 = map(int, b * 2)  # scale to full frame
                        faces.append((x1, y1, x2, y2))

                # ---------- SPILL DETECTION ----------
                spill_results = spill_model.predict(small_frame, conf=0.4, verbose=False)
                for r in spill_results:
                    for box, conf in zip(r.boxes.xyxy.cpu().numpy(),
                                         r.boxes.conf.cpu().numpy()):
                        x1, y1, x2, y2 = map(lambda v: int(v*2), box)
                        if any(is_overlap((x1, y1, x2, y2), f) for f in faces):
                            continue
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(frame, f"Spill {conf:.2f}", (x1, y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255),2)

            # Draw faces on full frame
            for x1, y1, x2, y2 in faces:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, "Face", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            # Encode and yield frame
            ret, buffer = cv2.imencode(".jpg", frame)
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" +
                   buffer.tobytes() + b"\r\n")

    finally:
        vs.stop()  # 🔴 stop the thread and release the capture

@app.route("/live")
def live():
    source = request.args.get("source", "webcam")
    return Response(
        gen_frames(source),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)

