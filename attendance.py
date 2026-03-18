import face_recognition
import cv2
import pickle
import pandas as pd
from datetime import datetime
import os

# Load encodings
with open("encodings.pickle", "rb") as f:
    data = pickle.load(f)

cap = cv2.VideoCapture(0)

marked = set()

# Excel file name (date-wise)
date_today = datetime.now().strftime("%Y-%m-%d")
file_name = f"Attendance_{date_today}.xlsx"

# Create file if not exists
if not os.path.exists(file_name):
    df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df.to_excel(file_name, index=False)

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

                now = datetime.now()
                date = now.strftime("%Y-%m-%d")
                time = now.strftime("%H:%M:%S")

                new_entry = pd.DataFrame([[name, date, time]],
                                         columns=["Name", "Date", "Time"])

                # Append to Excel
                df = pd.read_excel(file_name)
                df = pd.concat([df, new_entry], ignore_index=True)
                df.to_excel(file_name, index=False)

        # Draw box
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        # Show name
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Smart Attendance System", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()