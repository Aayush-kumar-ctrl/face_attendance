import face_recognition
import cv2
import pickle
from datetime import datetime

with open("encodings.pickle", "rb") as f:
    data = pickle.load(f)

cap = cv2.VideoCapture(0)

marked = set()

while True:
    ret, frame = cap.read()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    boxes = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, boxes)

    for (top, right, bottom, left), encoding in zip(boxes, encodings):

        matches = face_recognition.compare_faces(data["encodings"], encoding)
        name = "Unknown"

        if True in matches:
            index = matches.index(True)
            name = data["names"][index]

            if name not in marked:
                marked.add(name)

                with open("attendance.csv", "a") as f:
                    time = datetime.now().strftime("%H:%M:%S")
                    f.write(f"{name},{time}\n")

        # 🎯 DRAW RECTANGLE (FACE BOX)
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        # 🎯 DISPLAY NAME
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2)

    cv2.imshow("Smart Attendance System", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
