# OpenCV library for computer vision
import cv2
# Time library for timestamps
import time
# Image library for ROI creation
import numpy as np
# CSV library for saving data to a file
import csv
from datetime import datetime


# ============================================================
# CONFIGURATION
# ============================================================

START_BALANCE = 2000
balance = START_BALANCE

# Maximum number of total draws
MAX_DRAWS = 100

# After these total draws, the question appears
QUESTION_TRIALS = {20, 30, 40, 50, 60, 70, 80, 90, 100}

# Cooldowns
GLOBAL_COOLDOWN = 2.0       # Seconds between two events overall
PER_DECK_COOLDOWN = 3.0     # Seconds between two events from the same deck

# Event detection
CHANGE_THRESHOLD = 0.09     # From this ratio onward, movement is considered relevant
RESET_THRESHOLD = 0.02      # Below this ratio, the ROI is considered calm again
FRAMES_REQUIRED = 3         # Number of consecutive frames with sufficient change
MIN_EVENT_DURATION = 0.15   # Minimum duration of movement in seconds

# ROI focus
ROI_TOP_PORTION = 0.40      # Only evaluate the upper 40% of the ROI

# Minimum contour areas
MIN_CONTOUR_AREA_COLOR = 3000
MIN_CONTOUR_AREA_DECK = 4000

# Camera
CAMERA_INDEX = 0
USE_MAC_CAMERA_BACKEND = True

# Display
SHOW_DEBUG_WINDOW = True
SHOW_PARTICIPANT_WINDOW = True

# Order of Decks
DECK_ORDER_LEFT_TO_RIGHT = ["D", "C", "B", "A"]


# ============================================================
# LOGGING
# ============================================================

SESSION_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = f"igt_events_{SESSION_ID}.csv"


def init_log_file(path):
    with open(path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "session_id",
            "event_type",
            "timestamp_unix",
            "timestamp_readable",
            "deck",
            "color",
            "card_index",
            "reward",
            "loss",
            "net",
            "balance",
            "total_draw_count",
            "question_response",
            "reaction_time_s"
        ])


def write_log_row(path, row):
    with open(path, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def unix_to_readable(ts):
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


# ============================================================
# PARTICIPANT WINDOW
# ============================================================

def render_participant_window(current_balance):
    try:
        rect = cv2.getWindowImageRect("Participant")
        _, _, width, height = rect
        if width <= 0 or height <= 0:
            width, height = 1280, 720
    except:
        width, height = 1280, 720

    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Main balance text
    balance_text = f"Balance: ${current_balance}"
    font = cv2.FONT_HERSHEY_TRIPLEX
    balance_scale = height / 300
    balance_thickness = max(1, int(balance_scale * 2))
    color = (255, 255, 255)

    balance_size = cv2.getTextSize(balance_text, font, balance_scale, balance_thickness)[0]
    balance_x = (width - balance_size[0]) // 2
    balance_y = int(height * 0.45)

    cv2.putText(
        img,
        balance_text,
        (balance_x, balance_y),
        font,
        balance_scale,
        color,
        balance_thickness
    )

    # Control instructions at the bottom
    controls_text = "p=Pause/Resume | q=Quit | z=Undo | a/b/c/d=Manual draw"
    controls_font = cv2.FONT_HERSHEY_SIMPLEX
    controls_scale = height / 1200
    controls_thickness = max(1, int(controls_scale * 2))

    controls_size = cv2.getTextSize(
        controls_text, controls_font, controls_scale, controls_thickness
    )[0]
    controls_x = (width - controls_size[0]) // 2
    controls_y = int(height * 0.90)

    cv2.putText(
        img,
        controls_text,
        (controls_x, controls_y),
        controls_font,
        controls_scale,
        color,
        controls_thickness
    )

    cv2.imshow("Participant", img)


def render_message_window(title, line1="", line2="", line3=""):
    try:
        rect = cv2.getWindowImageRect("Participant")
        _, _, width, height = rect
        if width <= 0 or height <= 0:
            width, height = 1280, 720
    except:
        width, height = 1280, 720

    img = np.zeros((height, width, 3), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_TRIPLEX
    color = (255, 255, 255)

    title_scale = height / 520
    body_scale = height / 700

    title_thickness = max(2, int(title_scale * 2))
    body_thickness = max(1, int(body_scale * 2))

    lines = [
        (title, title_scale, title_thickness),
        (line1, body_scale, body_thickness),
        (line2, body_scale, body_thickness),
        (line3, body_scale, body_thickness)
    ]

    y_positions = [
        int(height * 0.25),
        int(height * 0.43),
        int(height * 0.54),
        int(height * 0.65)
    ]

    for (text, scale, thickness), y in zip(lines, y_positions):
        if not text:
            continue
        text_size = cv2.getTextSize(text, font, scale, thickness)[0]
        x = (width - text_size[0]) // 2
        cv2.putText(img, text, (x, y), font, scale, color, thickness)

    cv2.imshow("Participant", img)


# ============================================================
# HSV COLORS / ROI
# ============================================================

color_ranges = {
    "green":  ((35, 60, 40), (85, 255, 255)),
    "yellow": ((20, 120, 120), (35, 255, 255)),
    "blue":   ((90, 80, 40), (130, 255, 255)),
    "red1":   ((0, 80, 50), (10, 255, 255)),
    "red2":   ((170, 80, 80), (179, 255, 255))
}

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))


# ============================================================
# DECK CARDS
# ============================================================

DECKS = {
    "A": [
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 150},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 300},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 200},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 250},
        {"reward": 100, "loss": 350},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 350},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 250},
        {"reward": 100, "loss": 200},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 300},
        {"reward": 100, "loss": 150},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 300},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 350},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 200},
        {"reward": 100, "loss": 250},
        {"reward": 100, "loss": 150},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 350},
        {"reward": 100, "loss": 200},
        {"reward": 100, "loss": 250},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 150},
        {"reward": 100, "loss": 300},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
    ],
    "B": [
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 1250},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 1250},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 1250},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 1250},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
        {"reward": 100, "loss": 0},
    ],
    "C": [
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 50},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 50},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 50},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 50},
        {"reward": 50, "loss": 50},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 25},
        {"reward": 50, "loss": 75},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 25},
        {"reward": 50, "loss": 75},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 50},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 50},
        {"reward": 50, "loss": 25},
        {"reward": 50, "loss": 50},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 75},
        {"reward": 50, "loss": 50},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 25},
        {"reward": 50, "loss": 25},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 75},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 50},
        {"reward": 50, "loss": 75},
    ],
    "D": [
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 250},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 250},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 250},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 250},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
        {"reward": 50, "loss": 0},
    ]
}

deck_index = {d: 0 for d in DECKS}


# ============================================================
# STATES / MEMORY
# ============================================================

roi_boxes = {}            # {deck: (x, y, w, h)}
deck_rois = {}            # {deck: (x, y, w, h)}
roi_colors = {}           # {deck: color}
roi_prev_gray = {}        # previous gray frame per deck

last_event_time = {d: 0.0 for d in DECKS}
last_event_time_global = 0.0

roi_active_frames = {d: 0 for d in DECKS}
roi_state = {d: "idle" for d in DECKS}
roi_candidate_start = {d: None for d in DECKS}

event_history = []
tracking_paused = False

# Total number of drawn cards
total_draw_count = 0

# Question / outro states
question_active = False
question_start_time = None
question_trial_number = None
experiment_finished = False
outro_active = False
outro_start_time = None


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_largest_contour_box(mask, min_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area:
        return None

    return cv2.boundingRect(largest)


def detect_colored_rois(hsv):
    masks = {}

    for color, (lower, upper) in color_ranges.items():
        mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        masks[color] = mask

    red_mask = cv2.bitwise_or(masks["red1"], masks["red2"])

    final_masks = {
        "green": masks["green"],
        "blue": masks["blue"],
        "yellow": masks["yellow"],
        "red": red_mask
    }

    detected = []

    for color, mask in final_masks.items():
        box = find_largest_contour_box(mask, MIN_CONTOUR_AREA_COLOR)
        if box is not None:
            x, y, w, h = box
            detected.append((x, color, box))

    detected.sort(key=lambda item: item[0])

    result_boxes = {}
    result_colors = {}

    if len(detected) != 4:
        return result_boxes, result_colors

    for i, (_, color, box) in enumerate(detected):
        deck = DECK_ORDER_LEFT_TO_RIGHT[i]
        result_boxes[deck] = box
        result_colors[deck] = color

    return result_boxes, result_colors


def detect_deck_rois(hsv):
    lower_deck = np.array((95, 40, 20))
    upper_deck = np.array((140, 255, 120))

    deck_mask = cv2.inRange(hsv, lower_deck, upper_deck)
    deck_mask = cv2.morphologyEx(deck_mask, cv2.MORPH_CLOSE, kernel)
    deck_mask = cv2.morphologyEx(deck_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(deck_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detected = []
    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_CONTOUR_AREA_DECK:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        detected.append((x, (x, y, w, h)))

    detected.sort(key=lambda item: item[0])

    result = {}
    if len(detected) < 4:
        return result

    for i, (_, box) in enumerate(detected[:4]):
        deck = DECK_ORDER_LEFT_TO_RIGHT[i]
        result[deck] = box

    return result


def process_deck_draw(deck, now):
    global balance, total_draw_count

    if total_draw_count >= MAX_DRAWS:
        print("[INFO] Maximum number of draws reached.")
        return None

    i = deck_index[deck]

    if i >= len(DECKS[deck]):
        print(f"[WARNING] Deck {deck} is empty.")
        return None

    balance_before = balance

    card = DECKS[deck][i]
    reward = card["reward"]
    loss = card["loss"]
    net = reward - loss

    balance += net
    deck_index[deck] += 1
    total_draw_count += 1

    return {
        "deck": deck,
        "card_index": i + 1,
        "reward": reward,
        "loss": loss,
        "net": net,
        "balance_before": balance_before,
        "balance": balance,
        "timestamp": now,
        "total_draw_count": total_draw_count,
        "triggered_question": total_draw_count in QUESTION_TRIALS
    }


def undo_last_event():
    global balance, total_draw_count
    global question_active, question_start_time, question_trial_number
    global tracking_paused

    if not event_history:
        print("[UNDO] No event available to undo.")
        return

    last_event = event_history.pop()
    deck = last_event["deck"]

    if deck_index[deck] > 0:
        deck_index[deck] -= 1

    if total_draw_count > 0:
        total_draw_count -= 1

    balance = last_event["balance_before"]

    # If this draw triggered a question, also reset the question state
    if last_event.get("triggered_question", False):
        if question_active:
            question_active = False
            question_start_time = None
            question_trial_number = None

        tracking_paused = False

        roi_prev_gray.clear()
        for d in DECKS:
            roi_active_frames[d] = 0
            roi_state[d] = "idle"
            roi_candidate_start[d] = None

        now_cancel = time.time()
        write_log_row(LOG_FILE, [
            SESSION_ID,
            "question_cancelled_by_undo",
            f"{now_cancel:.3f}",
            unix_to_readable(now_cancel),
            "",
            "",
            "",
            "",
            "",
            "",
            balance,
            total_draw_count,
            "",
            ""
        ])

    now = time.time()

    write_log_row(LOG_FILE, [
        SESSION_ID,
        "undo_event",
        f"{now:.3f}",
        unix_to_readable(now),
        deck,
        roi_colors.get(deck, ""),
        last_event["card_index"],
        last_event["reward"],
        last_event["loss"],
        last_event["net"],
        balance,
        total_draw_count,
        "",
        ""
    ])

    print(
        f"[UNDO] Last event undone: "
        f"Deck {deck} | Card {last_event['card_index']} | "
        f"Balance reset to {balance} | Total draws: {total_draw_count}"
    )


def add_manual_event(deck):
    event = process_deck_draw(deck, time.time())

    if event is None:
        return None

    write_log_row(LOG_FILE, [
        SESSION_ID,
        "manual_card_draw",
        f"{event['timestamp']:.3f}",
        unix_to_readable(event["timestamp"]),
        event["deck"],
        roi_colors.get(deck, ""),
        event["card_index"],
        event["reward"],
        event["loss"],
        event["net"],
        event["balance"],
        event["total_draw_count"],
        "",
        ""
    ])

    event_history.append(event)

    print(
        f"[MANUAL] Deck {event['deck']} | "
        f"Card {event['card_index']} | "
        f"+{event['reward']} -{event['loss']} = {event['net']} | "
        f"Balance: {event['balance']} | Total draws: {event['total_draw_count']}"
    )

    return event


def toggle_pause():
    global tracking_paused, roi_prev_gray

    tracking_paused = not tracking_paused
    now = time.time()

    event_type = "tracking_paused" if tracking_paused else "tracking_resumed"

    write_log_row(LOG_FILE, [
        SESSION_ID,
        event_type,
        f"{now:.3f}",
        unix_to_readable(now),
        "",
        "",
        "",
        "",
        "",
        "",
        balance,
        total_draw_count,
        "",
        ""
    ])

    if tracking_paused:
        print("[INFO] Tracking paused.")
    else:
        roi_prev_gray.clear()
        for d in DECKS:
            roi_active_frames[d] = 0
            roi_state[d] = "idle"
            roi_candidate_start[d] = None

        print("[INFO] Tracking resumed.")


def start_question(trial_number):
    global question_active, question_start_time, question_trial_number, tracking_paused, roi_prev_gray

    question_active = True
    question_start_time = time.time()
    question_trial_number = trial_number
    tracking_paused = True

    roi_prev_gray.clear()
    for d in DECKS:
        roi_active_frames[d] = 0
        roi_state[d] = "idle"
        roi_candidate_start[d] = None

    now = time.time()
    write_log_row(LOG_FILE, [
        SESSION_ID,
        "question_presented",
        f"{now:.3f}",
        unix_to_readable(now),
        "",
        "",
        "",
        "",
        "",
        "",
        balance,
        total_draw_count,
        "",
        ""
    ])

    print(f"[QUESTION] Question displayed after draw {trial_number}.")


def answer_question(answer_text):
    global question_active, question_start_time, question_trial_number
    global tracking_paused, experiment_finished, outro_active, outro_start_time

    if not question_active:
        return

    now = time.time()
    reaction_time = now - question_start_time

    write_log_row(LOG_FILE, [
        SESSION_ID,
        "question_answer",
        f"{now:.3f}",
        unix_to_readable(now),
        "",
        "",
        "",
        "",
        "",
        "",
        balance,
        question_trial_number,
        answer_text,
        f"{reaction_time:.3f}"
    ])

    print(
        f"[QUESTION] Draw {question_trial_number} | Answer: {answer_text} | "
        f"RT: {reaction_time:.3f}s"
    )

    question_active = False
    question_start_time = None
    last_trial = question_trial_number
    question_trial_number = None

    if last_trial >= MAX_DRAWS:
        experiment_finished = True
        outro_active = True
        outro_start_time = time.time()
        print("[INFO] Experiment finished. Showing outro.")
    else:
        tracking_paused = False
        roi_prev_gray.clear()
        for d in DECKS:
            roi_active_frames[d] = 0
            roi_state[d] = "idle"
            roi_candidate_start[d] = None

        print("[INFO] Tracking resumed after question.")


# ============================================================
# INITIALIZE LOG FILE
# ============================================================

init_log_file(LOG_FILE)

session_start = time.time()
write_log_row(LOG_FILE, [
    SESSION_ID,
    "session_start",
    f"{session_start:.3f}",
    unix_to_readable(session_start),
    "",
    "",
    "",
    "",
    "",
    "",
    START_BALANCE,
    0,
    "",
    ""
])


# ============================================================
# INITIALIZE WINDOWS
# ============================================================

if SHOW_PARTICIPANT_WINDOW:
    cv2.namedWindow("Participant", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Participant", 1280, 720)


# ============================================================
# INITIALIZE CAMERA
# ============================================================

if USE_MAC_CAMERA_BACKEND:
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        print("[WARNING] AVFoundation failed, trying standard backend...")
        cap = cv2.VideoCapture(CAMERA_INDEX)
else:
    cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("Camera not found.")
    raise SystemExit

print("[INFO] Starting IGT detection...")
print(f"[INFO] Log file: {LOG_FILE}")
print("[INFO] Keys: p=Pause/Resume | q=Quit | z=Undo | a/b/c/d=Manual draw | y/n=Answer question")


# ============================================================
# MAIN LOOP
# ============================================================

while True:
    ret, frame = cap.read()
    if not ret:
        print("No frame received.")
        break

    now_frame = time.time()
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    if not roi_boxes:
        temp_boxes, temp_colors = detect_colored_rois(hsv)

        if temp_boxes and len(temp_boxes) == 4:
            roi_boxes = temp_boxes
            roi_colors = temp_colors

            print("[INFO] Colored trigger ROIs detected:")
            for d in DECK_ORDER_LEFT_TO_RIGHT:
                print(f"  Deck {d}: color {roi_colors[d]}, ROI {roi_boxes[d]}")

    if not deck_rois:
        temp_decks = detect_deck_rois(hsv)

        if temp_decks and len(temp_decks) == 4:
            deck_rois = temp_decks

            print("[INFO] Deck ROIs detected:")
            for d in DECK_ORDER_LEFT_TO_RIGHT:
                print(f"  Deck {d}: ROI {deck_rois[d]}")

    cv2.putText(
        frame,
        f"{now_frame:.3f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Balance: ${balance}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Total draws: {total_draw_count}/{MAX_DRAWS}",
        (20, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    if len(roi_boxes) < 4:
        cv2.putText(
            frame,
            f"Trigger ROIs detected: {len(roi_boxes)}/4",
            (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    if len(deck_rois) < 4:
        cv2.putText(
            frame,
            f"Deck ROIs detected: {len(deck_rois)}/4",
            (20, 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 255),
            2
        )

    if tracking_paused and not question_active and not outro_active:
        cv2.putText(
            frame,
            "TRACKING PAUSED",
            (20, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            3
        )

    cv2.putText(
        frame,
        "p=Pause/Resume  q=Quit  z=Undo  a/b/c/d=Manual  y/n=Answer question",
        (20, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        2
    )

    if len(roi_boxes) == 4 and not tracking_paused and not question_active and not experiment_finished:
        for deck in DECK_ORDER_LEFT_TO_RIGHT:
            x, y, w, h = roi_boxes[deck]

            roi = frame[y:y+h, x:x+w]

            top_h = max(1, int(h * ROI_TOP_PORTION))
            roi_focus = roi[0:top_h, :]

            gray = cv2.cvtColor(roi_focus, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)

            if deck not in roi_prev_gray:
                roi_prev_gray[deck] = gray
                continue

            diff = cv2.absdiff(roi_prev_gray[deck], gray)
            _, diff_bin = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

            changed_ratio = np.sum(diff_bin > 0) / diff_bin.size

            global_ready = (now_frame - last_event_time_global) > GLOBAL_COOLDOWN
            deck_ready = (now_frame - last_event_time[deck]) > PER_DECK_COOLDOWN

            if roi_state[deck] == "idle":
                if changed_ratio > CHANGE_THRESHOLD:
                    roi_active_frames[deck] += 1

                    if roi_candidate_start[deck] is None:
                        roi_candidate_start[deck] = now_frame

                    stable_long_enough = (
                        roi_candidate_start[deck] is not None and
                        (now_frame - roi_candidate_start[deck]) >= MIN_EVENT_DURATION
                    )

                    if (
                        roi_active_frames[deck] >= FRAMES_REQUIRED and
                        global_ready and
                        deck_ready and
                        stable_long_enough
                    ):
                        event = process_deck_draw(deck, now_frame)

                        if event is not None:
                            last_event_time_global = now_frame
                            last_event_time[deck] = now_frame
                            roi_state[deck] = "triggered"

                            deck_color = roi_colors.get(deck, "")

                            write_log_row(LOG_FILE, [
                                SESSION_ID,
                                "card_draw",
                                f"{event['timestamp']:.3f}",
                                unix_to_readable(event["timestamp"]),
                                event["deck"],
                                deck_color,
                                event["card_index"],
                                event["reward"],
                                event["loss"],
                                event["net"],
                                event["balance"],
                                event["total_draw_count"],
                                "",
                                ""
                            ])

                            print(
                                f"[EVENT] Deck {event['deck']} | "
                                f"Card {event['card_index']} | "
                                f"+{event['reward']} -{event['loss']} = {event['net']} | "
                                f"Balance: {event['balance']} | "
                                f"Total draws: {event['total_draw_count']}"
                            )

                            event_history.append(event)

                            if event["total_draw_count"] in QUESTION_TRIALS:
                                start_question(event["total_draw_count"])
                                break
                else:
                    roi_active_frames[deck] = 0
                    roi_candidate_start[deck] = None

            elif roi_state[deck] == "triggered":
                if changed_ratio < RESET_THRESHOLD:
                    roi_state[deck] = "idle"
                    roi_active_frames[deck] = 0
                    roi_candidate_start[deck] = None

            roi_prev_gray[deck] = gray

            if SHOW_DEBUG_WINDOW:
                cv2.putText(
                    frame,
                    f"{deck}: {changed_ratio:.3f} | {roi_state[deck]} | n={roi_active_frames[deck]}",
                    (x, y + h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1
                )

                cv2.rectangle(frame, (x, y), (x + w, y + top_h), (0, 165, 255), 2)

    if SHOW_DEBUG_WINDOW:
        for deck, (x, y, w, h) in roi_boxes.items():
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Trigger {deck} ({roi_colors.get(deck, '?')})",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        for deck, (x, y, w, h) in deck_rois.items():
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 255), 3)
            cv2.putText(
                frame,
                f"Deck {deck}",
                (x, y - 10),
                cv2.FONT_HERSHEY_TRIPLEX,
                0.8,
                (255, 0, 255),
                2
            )

        cv2.imshow("Iowa Gambling Task", frame)

    if outro_active:
        render_message_window(
            "Final Balance",
            f"${balance}",
            "The experiment has ended.",
            "Thank you for participating!"
        )
    elif question_active:
        render_message_window(
            "Do you understand the deck contingencies so far?",
            "Press Y for Yes",
            "Press N for No",
            f"Current balance: ${balance}"
        )
    elif SHOW_PARTICIPANT_WINDOW:
        render_participant_window(balance)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif question_active:
        if key == ord('y'):
            answer_question("Yes")
        elif key == ord('n'):
            answer_question("No")
        elif key == ord('z'):
            undo_last_event()

    elif outro_active:
        if outro_start_time is not None and (time.time() - outro_start_time) >= 10.0:
            break

    else:
        if key == ord('p'):
            toggle_pause()
        elif key == ord('z'):
            undo_last_event()
        elif key == ord('a'):
            event = add_manual_event('A')
            if event is not None and event["total_draw_count"] in QUESTION_TRIALS:
                start_question(event["total_draw_count"])
        elif key == ord('b'):
            event = add_manual_event('B')
            if event is not None and event["total_draw_count"] in QUESTION_TRIALS:
                start_question(event["total_draw_count"])
        elif key == ord('c'):
            event = add_manual_event('C')
            if event is not None and event["total_draw_count"] in QUESTION_TRIALS:
                start_question(event["total_draw_count"])
        elif key == ord('d'):
            event = add_manual_event('D')
            if event is not None and event["total_draw_count"] in QUESTION_TRIALS:
                start_question(event["total_draw_count"])


# ============================================================
# CLEANUP
# ============================================================

session_end = time.time()
write_log_row(LOG_FILE, [
    SESSION_ID,
    "session_end",
    f"{session_end:.3f}",
    unix_to_readable(session_end),
    "",
    "",
    "",
    "",
    "",
    "",
    balance,
    total_draw_count,
    "",
    ""
])

cap.release()
cv2.destroyAllWindows()

print("[INFO] Program ended.")
print(f"[INFO] Final balance: {balance}")
print(f"[INFO] Total draws: {total_draw_count}")
print(f"[INFO] File saved: {LOG_FILE}")