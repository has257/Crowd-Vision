import cv2
import tkinter as tk
from PIL import Image, ImageTk
import numpy as np
import mediapipe as mp
from ultralytics import YOLO
from centroidtracker import CentroidTracker
from trackableobject import TrackableObject
import pygame
import time

# Initialize Pygame and the mixer
pygame.init()
pygame.mixer.init()
# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=10)
mp_drawing = mp.solutions.drawing_utils

# BG SUBSTRACTING
orb = cv2.ORB_create()

reference_image = cv2.imread("reference_image_1.jpg")
reference_gray = cv2.cvtColor(reference_image, cv2.COLOR_BGR2GRAY)

#ENTRYEXIT
bg_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
tracker = CentroidTracker(maxDisappeared=50, maxDistance=60)
total_entries = 0
trackable_objects = {}

# Define the entry line in the middle of the frame (vertical line)
entry_line_position_x = 216 # Adjust based on frame width (400 for a resized width of 800)
crossing_zone_width = 30  # Buffer area to detect complete crossings


# Initialize caution flags to avoid overlapping audio alerts
caution_flags = [False, False, False, False]  # One flag for each video
pygame.mixer.music.load("beep sound.mp3")



# Function to resize the frame while maintaining aspect ratio
def resize_frame(frame, width, height):
    return cv2.resize(frame, (width, height))


# Function to process hand detection
def process_hand_detection(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            tips_indices = [4, 8, 12, 16, 20]
            finger_states = []
            for index in tips_indices:
                tip_landmark = hand_landmarks.landmark[index]
                knuckle_landmark = hand_landmarks.landmark[index - 2]

                if index == 4:
                    is_open = tip_landmark.x > hand_landmarks.landmark[8].x
                else:
                    is_open = tip_landmark.y < knuckle_landmark.y

                finger_states.append(1 if is_open else 0)

            if finger_states == [0, 1, 1, 0, 1]:
                return True

    return False


# Function to process background_change
def detect_background_change(current_frame):
    global orb, reference_gray

    # Convert frames to grayscale
    current_frame_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)

    # Find keypoints and descriptors for both frames
    keypoints1, descriptors1 = orb.detectAndCompute(current_frame_gray, None)
    keypoints2, descriptors2 = orb.detectAndCompute(reference_gray, None)

    # Check if descriptors are valid
    if descriptors1 is None or descriptors2 is None:
        return 0.0  # Handle case where keypoint detection failed

    # Create a BFMatcher object
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    # Match descriptors
    matches = bf.match(descriptors1, descriptors2)

    # Sort matches by distance
    matches = sorted(matches, key=lambda x: x.distance)

    # Get matched keypoints
    matched_keypoints1 = np.float32([keypoints1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    matched_keypoints2 = np.float32([keypoints2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    # Find homography matrix using RANSAC
    H, _ = cv2.findHomography(matched_keypoints1, matched_keypoints2, cv2.RANSAC, 5.0)

    # Apply homography to align the current frame with the reference frame
    aligned_img = cv2.warpPerspective(current_frame, H, (current_frame.shape[1], current_frame.shape[0]))

    # Crop borders from aligned and reference images
    border_percent = 0.10
    h, w = reference_image.shape[:2]
    border_h = int(border_percent * h)
    border_w = int(border_percent * w)

    aligned_img_cropped = aligned_img[border_h:h - border_h, border_w:w - border_w]
    reference_img_cropped = reference_image[border_h:h - border_h, border_w:w - border_w]

    # Calculate absolute difference between aligned and reference images
    diff_img = cv2.absdiff(reference_img_cropped, aligned_img_cropped)
    diff_gray = cv2.cvtColor(diff_img, cv2.COLOR_BGR2GRAY)

    # Calculate threshold and thresholded difference image
    threshold = np.mean(diff_gray) * 14  # Adjust threshold as needed
    _, diff_thresh = cv2.threshold(diff_gray, threshold, 255, cv2.THRESH_BINARY)

    # Calculate percentage change based on thresholded image
    total_pixels = np.sum(diff_thresh > 0)  # Count non-zero pixels after thresholding
    change_percentage = (total_pixels / (reference_image.shape[0] * reference_image.shape[1])) * 100

    return change_percentage


def newentryexit(frame):
    results = modelv8(frame)[0]
    c=0
    for result in results.boxes.data.tolist():
        x1, y1, x2, y2, conf, class_id = result
        if int(class_id) == 0:
            c+=1
    
    return c


# Function to find the median
def findmedian(counts):
    return np.median(counts)


# Function to count people in a frame and manage the people count array
def yolov4(image):
    global modelv4
    confidence_threshold = 0
    NMS_THRESHOLD = 0.4
    classes, scores, boxes = modelv4.detect(image, confidence_threshold, NMS_THRESHOLD)

    return len(classes)


# Create Tkinter window
root = tk.Tk()
root.title("hand and crowd detection")
root.geometry("1400x800")
bg_image = ImageTk.PhotoImage(file="bgpic.jpg")

# Create a Canvas widget and add the background image
canvas = tk.Canvas(root, width=1400, height=800)
canvas.pack(fill="both", expand=True)

# Place the background image on the canvas
canvas.create_image(0, 0, anchor="nw", image=bg_image)

# Create labels to display the images
label_positions = [
    (217, 85), (748, 85), (217, 409), (748, 409)
]  # Positions for the video frames
image_labels = []
for i, position in enumerate(label_positions):
    label = tk.Label(root)
    label.place(x=position[0], y=position[1], width=432, height=243)  # Position and dimensions of each label
    image_labels.append(label)
# Create labels to display the crowd counts
crowd_count_label = tk.Label(root, text="  ", bg="#D3D3D3", fg="#000000")

# Position the crowd count labels
crowd_count_label.place(x=358, y=361)  # Position for Video

# Load and resize the image using OpenCV
caution_image_cv = cv2.imread("caution_symbol.jpg")  # Replace with the path to your image
caution_image_cv = cv2.resize(caution_image_cv, (50, 50))  # Resize image to 50x50

# Convert the resized image to a format Tkinter can use (PIL ImageTk format)
caution_image_pil = Image.fromarray(cv2.cvtColor(caution_image_cv, cv2.COLOR_BGR2RGB))
caution_image = ImageTk.PhotoImage(caution_image_pil)


# Create individual caution labels
caution_label_1 = tk.Label(root, image=caution_image)
caution_label_2 = tk.Label(root, image=caution_image)
caution_label_3 = tk.Label(root, image=caution_image)
caution_label_4 = tk.Label(root, image=caution_image)

# Position each caution label at the specified coordinates and hide them initially
caution_label_1.place(x=113, y=142)

caution_label_1.place_forget()  # Hide initially

caution_label_2.place(x=1237, y=142)
caution_label_2.place_forget()  # Hide initially

caution_label_3.place(x=113, y=498)
caution_label_3.place_forget()  # Hide initially

caution_label_4.place(x=1237, y=498)
caution_label_4.place_forget()  # Hide initially

# Create labels to display the background change percentages
bg_change_label = tk.Label(root, text="  ", bg="#D3D3D3", fg="#000000")

# Position the background change percentage labels
bg_change_label.place(x=889, y=361)  # Position for Video 2

# Create labels to display the people count for the 7th and 8th videos
people_count_label = tk.Label(root, text="  ", bg="#D3D3D3", fg="#000000")

people_count_label.place(x=355, y=685)  # Position for Video 3
# create labels to display count for webcam
live_webcam_label = tk.Label(root, text="  ", bg="#D3D3D3", fg="#000000")
# position for live webcam label for fourth video
live_webcam_label.place(x=866, y=685)  # position for video 4

cap1 = cv2.VideoCapture("WhatsApp Video 2024-12-04 at 08.41.11_fd2f805b.mp4")
cap2 = cv2.VideoCapture("output_video.mp4")
cap3 = cv2.VideoCapture("WhatsApp Video 2024-11-13 at 16.18.32_5dd952a5.mp4")
cap4 = cv2.VideoCapture(0)

# Crowd counting model setup
cfgpath = r'custom-yolov4-tiny-detector.cfg'
weightspath = r'custom-yolov4-tiny-detector_best.weights'
net = cv2.dnn.readNet(cfgpath, weightspath)
modelv4 = cv2.dnn_DetectionModel(net)
modelv4.setInputParams(size=(416, 416), scale=1 / 255)

modelv8 = YOLO('yolov8n.pt')

entryexitcount = 0
frame_count = [0, 0, 0, 0]
skip = [0, 0, 0, 0]
people_count_arrays = []
crowd_threshold = 70  # Set your threshold value here

# Paths to store reference images
reference_image_paths = ["reference_image_{}.jpg".format(i) for i in range(1)]

# Flags to check if reference images have been captured
reference_images_captured = [False]

c1, c2, c3, c4 = 0, 0, 0, 0
ans1, ans2, ans3, ans4 = 0, 0, 0, 0

while True:
    all_ret = True  # Flag to check if all videos are still running

    for cap_index in range(4):

        # crowd counting
        if cap_index == 0:
            ret, image = cap1.read()

            if not ret:
                cap1.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, image = cap1.read()

            image_resized = resize_frame(image, 432, 243)

            if c1 == 0:
                ans1 = yolov4(image_resized)

            if ans1 > 50:
                pygame.mixer.music.play()
                caution_label_1.place(x=113, y=142)

            else:
                caution_label_1.place_forget()

            crowd_count_label.config(text=f"{ans1}")

            c1 = (c1 + 1) % 15

        # background subtraction
        elif cap_index == 1:
            ret, image = cap2.read()
            if not ret:
                cap2.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, image = cap2.read()
            image_resized = resize_frame(image, 432, 243)

            ans2 = detect_background_change(image_resized)

            if ans2 > 0.3:
                ####play beep.mp4
                pygame.mixer.music.play()
                caution_label_2.place(x=1237, y=142)
            else:

                caution_label_2.place_forget()

            bg_change_label.config(text="{:.2f}%".format(ans2))


        # entry exit

        elif cap_index == 2:
            ret, image = cap3.read()

            if not ret:
                cap3.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, image = cap3.read()


            image_resized = resize_frame(image, 432, 243)
            cv2.line(image_resized, (entry_line_position_x, 0), (entry_line_position_x, image_resized.shape[0]), (0, 255, 255), 2)
            frame = cv2.resize(image, (800, 600))
            fg_mask = bg_subtractor.apply(frame)
            _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
            thresh = cv2.erode(thresh, None, iterations=2)
            thresh = cv2.dilate(thresh, None, iterations=2)

            # Find contours and bounding boxes for objects
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            rects = [(x, y, x + w, y + h) for c in contours if cv2.contourArea(c) > 1200
                     for x, y, w, h in [cv2.boundingRect(c)]]  # Increased area threshold

            # Update tracker with bounding box information
            objects = tracker.update(rects)

            for object_id, centroid in objects.items():
                to = trackable_objects.get(object_id, None)

                if to is None:
                    # New object, add to trackable_objects
                    to = TrackableObject(object_id, centroid)
                else:
                    # Calculate horizontal movement direction
                    x_direction = centroid[0] - to.centroids[-1][0]  # Direction based on last position

                    # Check if the object is moving from right to left across the line
                    if not to.counted and x_direction < 0 and \
                            (entry_line_position_x - crossing_zone_width) < centroid[0] < entry_line_position_x:
                        total_entries += 1
                        to.counted = True  # Mark as counted to avoid double-counting

                trackable_objects[object_id] = to  # Update trackable object



            people_count_label.config(text=total_entries)

            c2 = (c2 + 1) % 15


        # Live
        elif cap_index == 3:

            ret, image = cap4.read()
            image_resized = resize_frame(image, 432, 243)

            any_save_signal = process_hand_detection(image_resized)
            if any_save_signal:
                ####play beep.mp4
                pygame.mixer.music.play()
                caution_label_4.place(x=1237, y=498)

            else:
                count = newentryexit(image_resized)
                caution_label_4.place_forget()

            live_webcam_label.config(text=count)

        # Convert the OpenCV image to PIL format
        img_pil = Image.fromarray(cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB))

        # Convert the PIL image to Tkinter format
        img_tk = ImageTk.PhotoImage(image=img_pil)

        # Update the image label with the new image
        image_labels[cap_index].config(image=img_tk)
        image_labels[cap_index].image = img_tk

    # Update the Tkinter window
    root.update()

    if cv2.waitKey(1) & 0xFF == ord('q'):  # Exit loop on 'q' key press
        break
    # Release resources

cap1.release()
cap2.release()
cap3.release()
cap4.release()

cv2.destroyAllWindows()
root.mainloop()
