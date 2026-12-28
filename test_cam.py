import cv2

# 0 means your laptop's built-in webcam
cap = cv2.VideoCapture(0)

print("Camera opened! Press 'q' on the video window to quit.")

while True:
    # Read one frame (picture) from the camera
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Show the frame in a window
    cv2.imshow("Webcam Test", frame)

    # Wait 1 millisecond; if you press 'q', stop the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Close camera and window cleanly
cap.release()
cv2.destroyAllWindows()