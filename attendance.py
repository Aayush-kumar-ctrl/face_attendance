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

    faces = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, faces)

    for encoding in encodings:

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

        print(name)

    cv2.imshow("Smart Attendance", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
