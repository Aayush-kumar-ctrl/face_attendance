import face_recognition
import os
import pickle

dataset = "dataset"

knownEncodings = []
knownNames = []

for image in os.listdir(dataset):
    img_path = os.path.join(dataset, image)

    img = face_recognition.load_image_file(img_path)
    encoding = face_recognition.face_encodings(img)[0]

    knownEncodings.append(encoding)
    knownNames.append(image.split(".")[0])

data = {"encodings": knownEncodings, "names": knownNames}

with open("encodings.pickle", "wb") as f:
    pickle.dump(data, f)

print("Faces encoded successfully")