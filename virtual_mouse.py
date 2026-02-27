"""
Hand Gesture Virtual Mouse
==========================
- Move index finger: Move mouse
- Pinch thumb + index: Left click
- Pinch thumb + middle: Right click
- Press 'q': Quit
"""

import cv2
import mediapipe as mp
import pyautogui
import numpy as np
from collections import deque

# CONFIGURATION
SMOOTHING_WINDOW = 5
PINCH_THRESHOLD = 0.06
SCREEN_PADDING = 50

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# Get screen size
screen_w, screen_h = pyautogui.size()

# Buffers for smoothing
coord_buffer_x = deque(maxlen=SMOOTHING_WINDOW)
coord_buffer_y = deque(maxlen=SMOOTHING_WINDOW)

def calculate_distance(point1, point2):
    return np.sqrt((point2.x - point1.x)**2 + (point2.y - point1.y)**2)

def smooth_mouse_position(x, y):
    coord_buffer_x.append(x)
    coord_buffer_y.append(y)
    avg_x = int(np.mean(coord_buffer_x) * screen_w)
    avg_y = int(np.mean(coord_buffer_y) * screen_h)
    return avg_x, avg_y

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("=" * 50)
    print("HAND GESTURE VIRTUAL MOUSE")
    print("=" * 50)
    print("Controls:")
    print("  - Move index finger: Move mouse")
    print("  - Pinch thumb + index: Left click")
    print("  - Pinch thumb + middle: Right click")
    print("  - Press 'q': Quit")
    print("=" * 50)
    
    left_click_active = False
    right_click_active = False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            thumb_tip = hand_landmarks.landmark[4]
            index_tip = hand_landmarks.landmark[8]
            middle_tip = hand_landmarks.landmark[12]
            
            # Move mouse
            cursor_x, cursor_y = smooth_mouse_position(index_tip.x, index_tip.y)
            cursor_x = max(SCREEN_PADDING, min(screen_w - SCREEN_PADDING, cursor_x))
            cursor_y = max(SCREEN_PADDING, min(screen_h - SCREEN_PADDING, cursor_y))
            pyautogui.moveTo(cursor_x, cursor_y, _pause=False)
            
            # Left click (thumb + index)
            pinch_distance = calculate_distance(thumb_tip, index_tip)
            
            if pinch_distance < PINCH_THRESHOLD:
                if not left_click_active:
                    pyautogui.click(button='left')
                    left_click_active = True
                    print("Left Click!")
                cv2.circle(frame, (int(index_tip.x * frame.shape[1]), int(index_tip.y * frame.shape[0])), 30, (0, 255, 0), -1)
            else:
                left_click_active = False
            
            # Right click (thumb + middle)
            pinch_distance_right = calculate_distance(thumb_tip, middle_tip)
            
            if pinch_distance_right < PINCH_THRESHOLD:
                if not right_click_active:
                    pyautogui.click(button='right')
                    right_click_active = True
                    print("Right Click!")
                cv2.circle(frame, (int(middle_tip.x * frame.shape[1]), int(middle_tip.y * frame.shape[0])), 30, (0, 0, 255), -1)
            else:
                right_click_active = False
        
        cv2.imshow("Hand Gesture Virtual Mouse", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()