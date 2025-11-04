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
import csv
from datetime import datetime
import matplotlib.pyplot as plt
import pandas as pd


pygame.init()
pygame.mixer.init()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=10)
mp_drawing = mp.solutions.drawing_utils


orb = cv2.ORB_create()

reference_image = cv2.imread("reference_image_1.jpg")
reference_gray = cv2.cvtColor(reference_image, cv2.COLOR_BGR2GRAY)


bg_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
tracker = CentroidTracker(maxDisappeared=50, maxDistance=60)
total_entries = 0
trackable_objects = {}


entry_line_position_x = 216 
crossing_zone_width = 30  



caution_flags = [False, False, False, False]  
pygame.mixer.music.load("beep sound.mp3")

def resize_frame(frame, width, height):
    return cv2.resize(frame, (width, height))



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



def detect_background_change(current_frame):
    global orb, reference_gray

    
    current_frame_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
    keypoints1, descriptors1 = orb.detectAndCompute(current_frame_gray, None)
    keypoints2, descriptors2 = orb.detectAndCompute(reference_gray, None)

    if descriptors1 is None or descriptors2 is None:
        return 0.0  # Handle case where keypoint detection failed
    
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    matches = bf.match(descriptors1, descriptors2)
    matches = sorted(matches, key=lambda x: x.distance)

    
    matched_keypoints1 = np.float32([keypoints1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    matched_keypoints2 = np.float32([keypoints2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    
    H, _ = cv2.findHomography(matched_keypoints1, matched_keypoints2, cv2.RANSAC, 5.0)

    aligned_img = cv2.warpPerspective(current_frame, H, (current_frame.shape[1], current_frame.shape[0]))

    
    border_percent = 0.10
    h, w = reference_image.shape[:2]
    border_h = int(border_percent * h)
    border_w = int(border_percent * w)

    aligned_img_cropped = aligned_img[border_h:h - border_h, border_w:w - border_w]
    reference_img_cropped = reference_image[border_h:h - border_h, border_w:w - border_w]

    
    diff_img = cv2.absdiff(reference_img_cropped, aligned_img_cropped)
    diff_gray = cv2.cvtColor(diff_img, cv2.COLOR_BGR2GRAY)


    threshold = np.mean(diff_gray) * 14  
    _, diff_thresh = cv2.threshold(diff_gray, threshold, 255, cv2.THRESH_BINARY)

    total_pixels = np.sum(diff_thresh > 0)  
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



def findmedian(counts):
    return np.median(counts)


def yolov4(image):
    global modelv4
    confidence_threshold = 0
    NMS_THRESHOLD = 0.4
    classes, scores, boxes = modelv4.detect(image, confidence_threshold, NMS_THRESHOLD)

    return len(classes)

root = tk.Tk()
root.title("hand and crowd detection")
root.geometry("1400x800")
bg_image = ImageTk.PhotoImage(file="bgpic.jpg")

canvas = tk.Canvas(root, width=1400, height=800)
canvas.pack(fill="both", expand=True)

canvas.create_image(0, 0, anchor="nw", image=bg_image)


label_positions = [
    (217, 85), (748, 85), (217, 409), (748, 409)
] 
image_labels = []
for i, position in enumerate(label_positions):
    label = tk.Label(root)
    label.place(x=position[0], y=position[1], width=432, height=243)  
    image_labels.append(label)

crowd_count_label = tk.Label(root, text="  ", bg="#D3D3D3", fg="#000000")


crowd_count_label.place(x=358, y=361)  


caution_image_cv = cv2.imread("caution_symbol.jpg")  
caution_image_cv = cv2.resize(caution_image_cv, (50, 50))  


caution_image_pil = Image.fromarray(cv2.cvtColor(caution_image_cv, cv2.COLOR_BGR2RGB))
caution_image = ImageTk.PhotoImage(caution_image_pil)


caution_label_1 = tk.Label(root, image=caution_image)
caution_label_2 = tk.Label(root, image=caution_image)
caution_label_3 = tk.Label(root, image=caution_image)
caution_label_4 = tk.Label(root, image=caution_image)

caution_label_1.place(x=113, y=142)

caution_label_1.place_forget()  

caution_label_2.place(x=1237, y=142)
caution_label_2.place_forget()    

caution_label_3.place(x=113, y=498)
caution_label_3.place_forget()    

caution_label_4.place(x=1237, y=498)
caution_label_4.place_forget()    

bg_change_label = tk.Label(root, text="  ", bg="#D3D3D3", fg="#000000")

bg_change_label.place(x=889, y=361)  

people_count_label = tk.Label(root, text="  ", bg="#D3D3D3", fg="#000000")

people_count_label.place(x=355, y=685)  

live_webcam_label = tk.Label(root, text="  ", bg="#D3D3D3", fg="#000000")

live_webcam_label.place(x=866, y=685)  

cap1 = cv2.VideoCapture("WhatsApp Video 2024-12-04 at 08.41.11_fd2f805b.mp4")
cap2 = cv2.VideoCapture("output_video.mp4")
cap3 = cv2.VideoCapture("WhatsApp Video 2024-11-13 at 16.18.32_5dd952a5.mp4")
cap4 = cv2.VideoCapture(0)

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
crowd_threshold = 70


reference_image_paths = ["reference_image_{}.jpg".format(i) for i in range(1)]

reference_images_captured = [False]

c1, c2, c3, c4 = 0, 0, 0, 0
ans1, ans2, ans3, ans4 = 0, 0, 0, 0

while True:
    all_ret = True  

    for cap_index in range(4):

        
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
            
            with open("crowd_log.csv", "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ans1])

            if ans1 > 50:
                print("⚠️  Overcrowding Alert! Crowd count =", ans1)


            c1 = (c1 + 1) % 15

        
        elif cap_index == 1:
            ret, image = cap2.read()
            if not ret:
                cap2.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, image = cap2.read()
            image_resized = resize_frame(image, 432, 243)

            ans2 = detect_background_change(image_resized)

            if ans2 > 0.3:
                
                pygame.mixer.music.play()
                caution_label_2.place(x=1237, y=142)
            else:

                caution_label_2.place_forget()

            bg_change_label.config(text="{:.2f}%".format(ans2))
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

           
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            rects = [(x, y, x + w, y + h) for c in contours if cv2.contourArea(c) > 1200
                     for x, y, w, h in [cv2.boundingRect(c)]]  # Increased area threshold

            
            objects = tracker.update(rects)

            for object_id, centroid in objects.items():
                to = trackable_objects.get(object_id, None)

                if to is None:
                    
                    to = TrackableObject(object_id, centroid)
                else:
                   
                    x_direction = centroid[0] - to.centroids[-1][0]  

                    
                    if not to.counted and x_direction < 0 and \
                            (entry_line_position_x - crossing_zone_width) < centroid[0] < entry_line_position_x:
                        total_entries += 1
                        to.counted = True  

                trackable_objects[object_id] = to  



            people_count_label.config(text=total_entries)

            c2 = (c2 + 1) % 15


        # Live
        elif cap_index == 3:

            ret, image = cap4.read()
            image_resized = resize_frame(image, 432, 243)

            any_save_signal = process_hand_detection(image_resized)
            if any_save_signal:
               
                pygame.mixer.music.play()
                caution_label_4.place(x=1237, y=498)

            else:
                count = newentryexit(image_resized)
                caution_label_4.place_forget()

            live_webcam_label.config(text=count)

        
        img_pil = Image.fromarray(cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB))

        
        img_tk = ImageTk.PhotoImage(image=img_pil)

        
        image_labels[cap_index].config(image=img_tk)
        image_labels[cap_index].image = img_tk

    
    root.update()

    if cv2.waitKey(1) & 0xFF == ord('q'):  
        break

try:
    data = pd.read_csv("crowd_log.csv", names=["time", "count"])
    plt.figure(figsize=(8, 4))
    plt.plot(data["time"], data["count"], label="Crowd Count", marker="o")
    plt.xticks(rotation=45)
    plt.title("Crowd Density Over Time")
    plt.xlabel("Time")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()
except Exception as e:
    print("Visualization skipped:", e)


cap1.release()
cap2.release()
cap3.release()
cap4.release()

cv2.destroyAllWindows()
root.mainloop()
