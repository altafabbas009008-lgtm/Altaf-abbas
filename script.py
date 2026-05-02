import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()

    if not success:
        print("Camera not working")
        break

    # BGR to Gray
    img2 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Canny Edge Detection
    img3 = cv2.Canny(img2, 150, 200)

    # Gaussian Blur
    img4 = cv2.GaussianBlur(img2, (3, 3), 10)
    img5 = cv2.GaussianBlur(img2, (9, 9), 10)
    img6 = cv2.GaussianBlur(img2, (15, 15), 10)
    cv2.imshow('Original', img)
    cv2.imshow('Greyscale', img4)
    cv2.imshow('Edges', img5)
    cv2.imshow('Blur', img6)

    if cv2.waitKey(1) & 0xFF == ord('b'):
        break

cap.release()n
cv2.destroyAllWindows()
