
import cv2
import os
from ultralytics import YOLO
from tracker import create_tracker


# Load YOLO model
model = YOLO("yolov8n.pt")

# Initialize Deep SORT
tracker = create_tracker()

# Create output folder
os.makedirs("output", exist_ok=True)

# Select video source
print("OBJECT DETECTION AND TRACKING")
print("1. Live Webcam")
print("2. Video File")

choice = input("Enter your choice (1 or 2): ")

if choice == "1":
    source = 0
else:
    source = input("Enter video path: ")

# Open video source
cap = cv2.VideoCapture(source)

if not cap.isOpened():
    print("Error: Unable to open video source!")
    exit()

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30

writer = None

print("Object detection started!")
print("Press Q to quit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # YOLO object detection
    results = model(frame, verbose=False)[0]

    detections = []

    for box in results.boxes:

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        confidence = float(box.conf[0])
        class_id = int(box.cls[0])
        class_name = model.names[class_id]

        width = x2 - x1
        height = y2 - y1

        # Deep SORT format
        detections.append(
            ([x1, y1, width, height],
             confidence,
             class_name)
        )

    # Object tracking
    tracks = tracker.update_tracks(
        detections,
        frame=frame
    )

    # Draw tracking boxes and IDs
    for track in tracks:

        if not track.is_confirmed():
            continue

        if track.time_since_update > 1:
            continue

        l, t, r, b = track.to_ltrb()

        x1, y1 = int(l), int(t)
        x2, y2 = int(r), int(b)

        track_id = track.track_id
        class_name = track.get_det_class() or "Object"

        # Draw bounding box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Display label and tracking ID
        label = f"{class_name} ID: {track_id}"

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Initialize output video writer
    if writer is None:
        height, width = frame.shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            "output/detected_output.mp4",
            fourcc,
            fps,
            (width, height)
        )

    # Save processed frame
    writer.write(frame)

    # Display output
    cv2.imshow("Object Detection and Tracking", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()

if writer is not None:
    writer.release()

cv2.destroyAllWindows()

print("Object detection completed!")
print("Output saved in output/detected_output.mp4")
