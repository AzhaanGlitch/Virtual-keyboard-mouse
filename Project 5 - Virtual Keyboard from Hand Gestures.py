import cv2
import numpy as np
import mediapipe as mp
import pyautogui

class Button:
    def __init__(self, pos, text, size=[60, 60]):
        self.pos = pos
        self.text = text
        self.size = size

    def draw(self, img, hover=False):
        x, y = self.pos
        w, h = self.size

        overlay = img.copy()
        cv2.rectangle(overlay, (int(x), int(y)), (int(x + w), int(y + h)), (0, 0, 0), cv2.FILLED)
        img = cv2.addWeighted(overlay, 0.7, img, 0.3, 0)

        border_color = (0, 255, 0) if hover else (200, 200, 200)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), border_color, 2)

        (text_w, text_h), _ = cv2.getTextSize(self.text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        text_x = int(x + (w - text_w) // 2)
        text_y = int(y + (h + text_h) // 2)
        cv2.putText(img, self.text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        return img

    def is_hover(self, x, y):
        btn_x, btn_y = self.pos
        w, h = self.size
        return btn_x < x < btn_x + w and btn_y < y < btn_y + h

def get_finger_states(lm):
    fingers = []

    # Thumb: compare tip and IP joint x-coordinates (left hand)
    fingers.append(1 if lm[4].x < lm[3].x else 0)

    # Index to pinky: tip y < pip y
    fingers.append(1 if lm[8].y < lm[6].y else 0)   # Index
    fingers.append(1 if lm[12].y < lm[10].y else 0) # Middle
    fingers.append(1 if lm[16].y < lm[14].y else 0) # Ring
    fingers.append(1 if lm[20].y < lm[18].y else 0) # Pinky

    return fingers

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

screen_width, screen_height = pyautogui.size()

rows = [
    "QWERTYUIOP",
    "ASDFGHJKL",
    "ZXCVBNM"
]

buttons = []
key_size = [60, 55]
key_gap = 8

keyboard_width = (len(rows[0]) * key_size[0]) + ((len(rows[0]) - 1) * key_gap) + 150
keyboard_height = (len(rows) * key_size[1]) + ((len(rows) - 1) * key_gap) + key_size[1] + key_gap

start_x = (1280 - keyboard_width) // 2
start_y = 350

for row_idx, row in enumerate(rows):
    row_start_x = start_x + (key_size[0] + key_gap) * (0 if row_idx == 0 else
                                                       0.5 if row_idx == 1 else
                                                       1.5)
    for col_idx, key in enumerate(row):
        x = row_start_x + col_idx * (key_size[0] + key_gap)
        y = start_y + row_idx * (key_size[1] + key_gap)
        buttons.append(Button([x, y], key, key_size))

space_width = 5 * key_size[0] + 4 * key_gap
shift_width = 1.5 * key_size[0]
backspace_width = 2 * key_size[0]
enter_width = 1.5 * key_size[0]

# Add special keys
buttons += [
    Button([start_x + (key_size[0] + key_gap) * 1.5 - (shift_width + key_gap),
            start_y + 3 * (key_size[1] + key_gap)],
           "Shift", [shift_width, key_size[1]]),

    Button([start_x + (keyboard_width - space_width) // 2,
            start_y + 3 * (key_size[1] + key_gap)],
           "Space", [space_width, key_size[1]]),

    Button([start_x + keyboard_width - backspace_width - 15,
            start_y],
           "Back", [backspace_width, key_size[1]]),

    Button([start_x + keyboard_width - enter_width,
            start_y + 3 * (key_size[1] + key_gap)],
           "Enter", [enter_width, key_size[1]])
]

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    model_complexity=0
)
mp_draw = mp.solutions.drawing_utils

click_cooldown = 0
keyboard_cooldown = 0
is_shift = False
last_key = None
quit_app = False
quit_gesture_detected = False
quit_gesture_cooldown = 0

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    h, w, _ = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    keyboard_top = int(start_y - 10)
    keyboard_bottom = int(start_y + keyboard_height + 10)
    keyboard_left = int(start_x - 10)
    keyboard_right = int(start_x + keyboard_width + 10)

    overlay = img.copy()
    cv2.rectangle(overlay, (keyboard_left, keyboard_top), (keyboard_right, keyboard_bottom), (0, 0, 0), cv2.FILLED)
    img = cv2.addWeighted(overlay, 0.7, img, 0.3, 0)

    for button in buttons:
        img = button.draw(img)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)
            lm = handLms.landmark

            x1, y1 = int(lm[8].x * w), int(lm[8].y * h)
            x2, y2 = int(lm[4].x * w), int(lm[4].y * h)

            # Draw orange dot at fingertip
            cv2.circle(img, (x1, y1), 10, (0, 165, 255), cv2.FILLED)

            pyautogui.moveTo(screen_width * lm[8].x, screen_height * lm[8].y)

            dist_click = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
            key_hovered = None

            for button in buttons:
                if button.is_hover(x1, y1):
                    key_hovered = button
                    img = button.draw(img, hover=True)

            if dist_click < 30 and keyboard_cooldown == 0 and key_hovered:
                key = key_hovered.text

                if key == "Space":
                    pyautogui.write(' ')
                elif key == "Shift":
                    is_shift = not is_shift
                elif key == "Back":
                    pyautogui.press('backspace')
                elif key == "Enter":
                    pyautogui.press('enter')
                else:
                    char = key.upper() if is_shift else key.lower()
                    pyautogui.write(char)

                last_key = key
                keyboard_cooldown = 20
                cv2.putText(img, f"Typed: {key}", (50, 170),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            elif dist_click < 30 and click_cooldown == 0 and not key_hovered:
                pyautogui.click()
                click_cooldown = 20
                cv2.putText(img, "Click", (50, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                last_key = None

            if key_hovered is None:
                if keyboard_cooldown == 0:
                    last_key = None

                fingers = get_finger_states(lm)

                # Quit: [0, 0, 0, 1, 1]
                if fingers == [0, 0, 0, 1, 1] and quit_gesture_cooldown == 0:
                    if not quit_gesture_detected:
                        quit_gesture_detected = True
                        cv2.putText(img, "QUIT GESTURE DETECTED !!!", (w // 2 - 150, h // 2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        cv2.imshow("Virtual Keyboard Controller", img)
                        cv2.waitKey(1000)
                        quit_app = True

                # Scroll Up: [0, 1, 0, 0, 0]
                elif fingers == [0, 1, 0, 0, 0]:
                    pyautogui.scroll(20)
                    cv2.putText(img, "Scroll Up", (50, 130),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

                # Scroll Down: [1, 1, 1, 1, 1]
                elif fingers == [1, 1, 1, 1, 1]:
                    pyautogui.scroll(-20)
                    cv2.putText(img, "Scroll Down", (50, 160),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    if click_cooldown > 0:
        click_cooldown -= 1
    if keyboard_cooldown > 0:
        keyboard_cooldown -= 1
    else:
        last_key = None

    if quit_gesture_cooldown > 0:
        quit_gesture_cooldown -= 1

    if is_shift:
        cv2.putText(img, "SHIFT ON", (w - 150, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(img, "To quit: Extend ring and little finger only", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Virtual Keyboard Controller", img)

    if cv2.waitKey(1) & 0xFF == ord('q') or quit_app:
        break

cap.release()
cv2.destroyAllWindows()
