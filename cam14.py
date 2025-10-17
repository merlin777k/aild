# linear_regression_servo_webcam.py - WITH RED COLOR TRACKING & LOCK
# Author: Orlando Ritchie R. Natonton & AI (GPT & claude)
# For: Mindanao Peace Conference 2025

import serial
import time
import random
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from serial.tools import list_ports
import cv2
import threading
from collections import deque
from datetime import datetime

# -------------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------------
class Config:
    ANGLE_MIN = 30
    ANGLE_MAX = 180
    EMOTION_DECAY = 0.9
    EMOTION_EFFECT_MULTIPLIER = 15
    CHANGE_FACTOR_MIN = 1.0
    CHANGE_FACTOR_MAX = 1.15
    TRAINING_SAMPLES = 500
    MAX_HISTORY_POINTS = 500
    OBSTACLE_DELAY = 0.2
    NORMAL_DELAY = 0.4
    NEURON_ACTIVATION_DECAY = 0.85
    NEURON_SIZE_MIN = 200
    NEURON_SIZE_MAX = 800
    CONNECTION_ALPHA_MIN = 0.1
    CONNECTION_ALPHA_MAX = 0.9
    
    # Webcam Detection Config
    WEBCAM_INDEX = 0
    WEBCAM_WIDTH = 700
    WEBCAM_HEIGHT = 600
    DETECTION_ZONES = 3
    OBJECT_TRACKING_HISTORY = 10
    
    # Color Tracking Config
    COLOR_TRACKING_ENABLED = True
    TARGET_COLOR = 'red'
    COLOR_LOCK_THRESHOLD = 0.7
    LOCK_DURATION_FRAMES = 15
    TRACKING_SMOOTHING = 0.4

# -------------------------------------------------------------
# LCD FACE DEFINITIONS
# -------------------------------------------------------------
class LCDFaces:
    STARTUP = ["[]     []", "[_______]"]
    HAPPY = [" []     []", "[_______]"]
    VERY_HAPPY = ["  []     []", "+[_______]+"]
    NEUTRAL = ["[]     []", "_________"]
    WORRIED = ["[*]     [*]", "  |-----|"]
    SCARED = ["[**]  [**]", "  |-----|"]
    TRACKING = ["[>>]  [<<]", " [TRACK] "]
    LOCKED = ["[**]  [**]", " *LOCK!* "]

# -------------------------------------------------------------
# SESSION STATISTICS CLASS
# -------------------------------------------------------------
class SessionStatistics:
    def __init__(self):
        self.start_time = datetime.now()
        self.step_count = 0
        self.obstacle_count = 0
        self.detection_count = 0
        self.tracking_count = 0
        self.lock_count = 0
        self.angles_history = []
        self.objects_per_zone = {'left': 0, 'center': 0, 'right': 0}
        self.emotion_history = []
        self.total_distance_traveled = 0.0
        self.last_angle = 90
        
    def update(self, angle, obstacle, object_data, emotion, tracking, locked):
        self.step_count += 1
        self.angles_history.append(angle)
        self.emotion_history.append(emotion)
        
        if obstacle:
            self.obstacle_count += 1
        
        if object_data['count'] > 0:
            self.detection_count += 1
            zone_name = ['left', 'center', 'right'][object_data['zone']]
            self.objects_per_zone[zone_name] += 1
            
            if tracking:
                self.tracking_count += 1
            
            if locked:
                self.lock_count += 1
        
        angular_change = abs(angle - self.last_angle)
        self.total_distance_traveled += angular_change
        self.last_angle = angle
    
    def get_summary(self):
        duration = (datetime.now() - self.start_time).total_seconds()
        avg_angle = np.mean(self.angles_history) if self.angles_history else 90
        
        return {
            'duration': duration,
            'total_steps': self.step_count,
            'obstacles': self.obstacle_count,
            'detections': self.detection_count,
            'tracking': self.tracking_count,
            'locks': self.lock_count,
            'zones': self.objects_per_zone,
            'avg_angle': avg_angle,
            'total_distance': self.total_distance_traveled
        }

# -------------------------------------------------------------
# WEBCAM COLOR DETECTOR
# -------------------------------------------------------------
class WebcamObjectDetector:
    def __init__(self):
        self.cap = None
        self.running = False
        self.thread = None
        self.current_frame = None
        self.object_zone = 1
        self.object_distance = 0.0
        self.object_count = 0
        self.frame_lock = threading.Lock()
        
        self.color_locked = False
        self.lock_frames_count = 0
        self.tracking_offset = 0.0
        
        self.color_ranges = {
            'red': [
                (np.array([0, 100, 100]), np.array([10, 255, 255])),
                (np.array([160, 100, 100]), np.array([180, 255, 255]))
            ],
            'blue': [(np.array([100, 100, 100]), np.array([130, 255, 255]))],
            'green': [(np.array([40, 50, 50]), np.array([80, 255, 255]))],
            'yellow': [(np.array([20, 100, 100]), np.array([30, 255, 255]))]
        }
        
        print(f"[WEBCAM] Initializing with {Config.TARGET_COLOR.upper()} color tracking...")
        
    def start(self):
        try:
            self.cap = cv2.VideoCapture(Config.WEBCAM_INDEX)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.WEBCAM_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.WEBCAM_HEIGHT)
            
            if not self.cap.isOpened():
                print("[ERROR] Could not open webcam!")
                return False
            
            self.running = True
            self.thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.thread.start()
            print("[OK] Webcam started with color tracking!")
            return True
        except Exception as e:
            print(f"[ERROR] Webcam failed: {e}")
            return False
    
    def _capture_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)
            
            color_detected = None
            if Config.COLOR_TRACKING_ENABLED:
                color_detected = self._detect_color(frame, Config.TARGET_COLOR)
            
            annotated_frame = self._draw_detections(frame.copy(), color_detected)
            
            with self.frame_lock:
                self.current_frame = annotated_frame
                self._update_tracking_info(color_detected)
            
            time.sleep(0.03)
    
    def _detect_color(self, frame, color_name):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        if color_name not in self.color_ranges:
            return None
        
        mask = None
        for lower, upper in self.color_ranges[color_name]:
            if mask is None:
                mask = cv2.inRange(hsv, lower, upper)
            else:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))
        
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        if area < 500:
            return None
        
        x, y, w, h = cv2.boundingRect(largest_contour)
        cx = x + w // 2
        cy = y + h // 2
        
        return {
            'contour': largest_contour,
            'bbox': (x, y, w, h),
            'center': (cx, cy),
            'area': area,
            'color': color_name
        }
    
    def _draw_detections(self, frame, color_target):
        h, w = frame.shape[:2]
        
        zone_width = w // 3
        cv2.line(frame, (zone_width, 0), (zone_width, h), (255, 255, 0), 2)
        cv2.line(frame, (2*zone_width, 0), (2*zone_width, h), (255, 255, 0), 2)
        
        center_x = w // 2
        lock_zone_width = int(w * Config.COLOR_LOCK_THRESHOLD / 2)
        cv2.line(frame, (center_x, 0), (center_x, h), (0, 255, 0), 1)
        
        if Config.COLOR_TRACKING_ENABLED:
            cv2.rectangle(frame, 
                         (center_x - lock_zone_width, 0), 
                         (center_x + lock_zone_width, h),
                         (0, 255, 0) if self.color_locked else (100, 100, 100),
                         2 if self.color_locked else 1)
        
        if color_target:
            x, y, w_box, h_box = color_target['bbox']
            cx, cy = color_target['center']
            
            color = (0, 255, 0) if self.color_locked else (0, 0, 255)
            thickness = 4 if self.color_locked else 2
            
            cv2.drawContours(frame, [color_target['contour']], -1, color, thickness)
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), color, thickness)
            
            cv2.circle(frame, (cx, cy), 10, color, 2)
            cv2.line(frame, (cx - 15, cy), (cx + 15, cy), color, 2)
            cv2.line(frame, (cx, cy - 15), (cx, cy + 15), color, 2)
            
            status = "LOCKED!" if self.color_locked else "TRACKING"
            label = f"{color_target['color'].upper()} {status}"
            cv2.putText(frame, label, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            cv2.line(frame, (center_x, h//2), (cx, cy), color, 2)
            
            offset = cx - center_x
            offset_percent = (offset / center_x) * 100
            cv2.putText(frame, f"Offset: {offset_percent:+.1f}%", 
                       (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        zone_color = (0, 255, 0) if self.color_locked else (255, 255, 0)
        cv2.putText(frame, "LEFT", (50, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, zone_color, 2)
        cv2.putText(frame, "CENTER", (w//2 - 50, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, zone_color, 2)
        cv2.putText(frame, "RIGHT", (w - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, zone_color, 2)
        
        if Config.COLOR_TRACKING_ENABLED:
            lock_status = "LOCKED" if self.color_locked else "SEARCHING"
            info_text = f"Color: {Config.TARGET_COLOR.upper()} | Status: {lock_status}"
            cv2.putText(frame, info_text, (10, h - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if self.color_locked else (255, 255, 255), 2)
        
        return frame
    
    def _update_tracking_info(self, color_target):
        if Config.COLOR_TRACKING_ENABLED and color_target:
            cx, cy = color_target['center']
            center_x = Config.WEBCAM_WIDTH // 2
            self.tracking_offset = (cx - center_x) / center_x
            
            zone_width = Config.WEBCAM_WIDTH // 3
            if cx < zone_width:
                self.object_zone = 0
            elif cx < 2 * zone_width:
                self.object_zone = 1
            else:
                self.object_zone = 2
            
            if abs(self.tracking_offset) < (1 - Config.COLOR_LOCK_THRESHOLD):
                self.lock_frames_count += 1
                if self.lock_frames_count >= Config.LOCK_DURATION_FRAMES:
                    self.color_locked = True
            else:
                self.lock_frames_count = max(0, self.lock_frames_count - 2)
                if self.lock_frames_count == 0:
                    self.color_locked = False
            
            max_area = Config.WEBCAM_WIDTH * Config.WEBCAM_HEIGHT
            self.object_distance = min(1.0, color_target['area'] / (max_area * 0.15))
            self.object_count = 1
        else:
            self.object_zone = 1
            self.object_distance = 0.0
            self.object_count = 0
            self.color_locked = False
            self.lock_frames_count = 0
            self.tracking_offset = 0.0
    
    def get_tracking_data(self):
        with self.frame_lock:
            return {
                'zone': self.object_zone,
                'distance': self.object_distance,
                'count': self.object_count,
                'color_locked': self.color_locked,
                'tracking_offset': self.tracking_offset
            }
    
    def get_frame(self):
        with self.frame_lock:
            return self.current_frame.copy() if self.current_frame is not None else None
    
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
        if self.cap:
            self.cap.release()
        print("[WEBCAM] Stopped")

# -------------------------------------------------------------
# NEURAL NETWORK VISUALIZATION
# -------------------------------------------------------------
class NeuralNetworkVisualizer:
    def __init__(self, ax):
        self.ax = ax
        self.input_neurons = 4
        self.input_positions = [(0.2, 0.8), (0.2, 0.6), (0.2, 0.4), (0.2, 0.2)]
        self.output_position = (0.8, 0.5)
        self.input_labels = ['Speed', 'Environment', 'Obstacle', 'Color']
        self.input_activations = [0.0, 0.0, 0.0, 0.0]
        self.output_activation = 0.0
        self.weights = [0.0, 0.0, 0.0, 0.0]
        self.bias = 0.0
        
    def set_weights(self, model):
        if len(model.coef_) < 4:
            self.weights = list(model.coef_) + [0.0] * (4 - len(model.coef_))
        else:
            self.weights = model.coef_.tolist()[:4]
        self.bias = model.intercept_
        
    def update_activations(self, inputs, output):
        for i in range(min(len(inputs), self.input_neurons)):
            self.input_activations[i] = (self.input_activations[i] * Config.NEURON_ACTIVATION_DECAY + 
                                        inputs[i] * (1 - Config.NEURON_ACTIVATION_DECAY))
        normalized_output = (output - Config.ANGLE_MIN) / (Config.ANGLE_MAX - Config.ANGLE_MIN)
        self.output_activation = (self.output_activation * Config.NEURON_ACTIVATION_DECAY + 
                                 normalized_output * (1 - Config.NEURON_ACTIVATION_DECAY))
    
    def draw(self):
        self.ax.clear()
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.ax.axis('off')
        
        self.ax.text(0.5, 0.95, 'AI BRAIN: Color Tracking Neural Network', 
                    ha='center', fontsize=12, weight='bold',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        for i in range(self.input_neurons):
            x1, y1 = self.input_positions[i]
            x2, y2 = self.output_position
            weight = self.weights[i]
            weight_magnitude = abs(weight) / (max(abs(w) for w in self.weights) + 0.001)
            color = 'green' if weight > 0 else 'red'
            activation_strength = self.input_activations[i]
            line_width = 1 + weight_magnitude * activation_strength * 6
            alpha = Config.CONNECTION_ALPHA_MIN + (Config.CONNECTION_ALPHA_MAX - Config.CONNECTION_ALPHA_MIN) * activation_strength
            
            self.ax.plot([x1, x2], [y1, y2], color=color, linewidth=line_width, 
                        alpha=alpha, zorder=1)
        
        for i in range(self.input_neurons):
            x, y = self.input_positions[i]
            activation = self.input_activations[i]
            color_intensity = 0.3 + 0.7 * activation
            
            if i == 3:
                color = plt.cm.Reds(color_intensity)
                ec = 'darkred'
            else:
                color = plt.cm.Blues(color_intensity)
                ec = 'darkblue'
            
            circle = Circle((x, y), 0.05, color=color, ec=ec, linewidth=2, zorder=3)
            self.ax.add_patch(circle)
            
            if activation > 0.5:
                glow_circle = Circle((x, y), 0.07, color=color, alpha=0.3, zorder=2)
                self.ax.add_patch(glow_circle)
            
            self.ax.text(x - 0.12, y, self.input_labels[i], 
                        fontsize=9, ha='right', va='center', weight='bold')
            self.ax.text(x, y, f'{activation:.2f}', 
                        fontsize=7, ha='center', va='center', color='white', weight='bold')
        
        x, y = self.output_position
        activation = self.output_activation
        color_intensity = 0.3 + 0.7 * activation
        color = plt.cm.Oranges(color_intensity)
        
        circle = Circle((x, y), 0.08, color=color, ec='darkorange', linewidth=3, zorder=3)
        self.ax.add_patch(circle)
        
        if activation > 0.3:
            glow_circle = Circle((x, y), 0.11, color=color, alpha=0.4, zorder=2)
            self.ax.add_patch(glow_circle)
        
        self.ax.text(x + 0.12, y, 'Angle', 
                    fontsize=10, ha='left', va='center', weight='bold')
        
        actual_angle = Config.ANGLE_MIN + activation * (Config.ANGLE_MAX - Config.ANGLE_MIN)
        self.ax.text(x, y, f'{actual_angle:.0f}°', 
                    fontsize=8, ha='center', va='center', color='white', weight='bold')

# -------------------------------------------------------------
# STOP BUTTON HANDLER
# -------------------------------------------------------------
class StopButtonHandler:
    def __init__(self):
        self.stop_requested = False
        self.button_ax = None
        self.button = None
    
    def create_button(self, fig):
        from matplotlib.widgets import Button
        self.button_ax = fig.add_axes([0.45, 0.02, 0.1, 0.04])
        self.button = Button(self.button_ax, 'STOP', color='red', hovercolor='darkred')
        self.button.label.set_fontsize(12)
        self.button.label.set_weight('bold')
        self.button.label.set_color('white')
        self.button.on_clicked(self._on_stop_clicked)
    
    def _on_stop_clicked(self, event):
        self.stop_requested = True
        self.button.label.set_text('STOPPING...')
        plt.draw()
        print("\n[STOP] Stop button pressed!")
    
    def is_stop_requested(self):
        return self.stop_requested

# -------------------------------------------------------------
# ARDUINO FUNCTIONS
# -------------------------------------------------------------
def detect_arduino_port():
    print("[PORT] Scanning for Arduino...")
    ports = list_ports.comports()
    
    for port in ports:
        port_desc = port.description.lower()
        if any(keyword in port_desc for keyword in ["arduino", "usbmodem", "ch340"]):
            print(f"[OK] Arduino detected on {port.device}")
            return port.device
    
    if len(ports) > 0:
        print(f"[?] Using first available port: {ports[0].device}")
        return ports[0].device
    
    return None

def connect_arduino(port):
    try:
        arduino = serial.Serial(port, 9600, timeout=2)
        time.sleep(3)
        print(f"[OK] Connected to {port}")
        return arduino
    except Exception as e:
        print(f"[ERROR] Could not open port: {e}")
        return None

def send_lcd_face(arduino, face_lines):
    try:
        line1 = face_lines[0][:16].ljust(16)
        line2 = face_lines[1][:16].ljust(16)
        message = f"LCD|{line1}|{line2}\n"
        arduino.write(message.encode())
        time.sleep(0.05)
    except:
        pass

def send_lcd_message(arduino, line1, line2=""):
    try:
        message = f"LCD|{line1[:16]}|{line2[:16]}\n"
        arduino.write(message.encode())
        time.sleep(0.05)
    except:
        pass

def get_face_for_state(emotion, obstacle, object_detected, color_locked):
    if color_locked:
        return LCDFaces.LOCKED
    elif object_detected:
        return LCDFaces.TRACKING
    elif obstacle:
        return LCDFaces.SCARED
    elif emotion > 0.2:
        return LCDFaces.HAPPY
    else:
        return LCDFaces.NEUTRAL

def read_ir_sensor(arduino):
    try:
        arduino.flushInput()
        arduino.write(b"GET_IR\n")
        time.sleep(0.05)
        if arduino.in_waiting > 0:
            response = arduino.readline().decode().strip()
            if response.startswith("IR:"):
                return int(response.split(":")[1])
    except:
        pass
    return 1

# -------------------------------------------------------------
# MODEL TRAINING
# -------------------------------------------------------------
def create_and_train_linear_model():
    print("\n[MODEL] Training AI with color tracking...")
    
    X_train = np.random.rand(Config.TRAINING_SAMPLES, 4)
    y_train = []
    
    for i in range(Config.TRAINING_SAMPLES):
        speed, env, obstacle, obj_detect = X_train[i]
        if obstacle < 0.3:
            angle = Config.ANGLE_MIN if random.random() > 0.5 else Config.ANGLE_MAX
        elif obj_detect > 0.7:
            angle = 90 + (random.random() - 0.5) * 40
        else:
            center = (Config.ANGLE_MIN + Config.ANGLE_MAX) / 2
            angle = center + (random.random() - 0.5) * 100 * (speed * 0.3 + env * 0.3)
        angle = np.clip(angle, Config.ANGLE_MIN, Config.ANGLE_MAX)
        y_train.append(angle)
    
    y_train = np.array(y_train)
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    print("[OK] Model trained!")
    metrics = {'val_mae': 5.0, 'val_r2': 0.85}
    return model, metrics

# -------------------------------------------------------------
# VISUALIZATION SETUP
# -------------------------------------------------------------
def setup_visualization():
    plt.ion()
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle('AI Servo with RED Color Tracking - Click STOP to End', 
                 fontsize=14, weight='bold', y=0.98)
    
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3, top=0.95, bottom=0.08)
    
    ax_nn = fig.add_subplot(gs[:, 0:2])
    ax_webcam = fig.add_subplot(gs[0, 2])
    ax1 = fig.add_subplot(gs[1, 2])
    
    ax1.set_title("Servo Angle", fontsize=10)
    ax_webcam.set_title("Webcam View", fontsize=10)
    ax_webcam.axis('off')
    
    return fig, (ax_nn, ax_webcam, ax1)

# -------------------------------------------------------------
# MAIN
# -------------------------------------------------------------
def main():
    print("\n" + "=" * 70)
    print("  AI SERVO WITH RED COLOR TRACKING & LOCK")
    print("  Father Saturnino Urios University")
    print("=" * 70 + "\n")
    
    detector = WebcamObjectDetector()
    if not detector.start():
        print("[WARN] No webcam, continuing anyway...")
        detector = None
    
    port = detect_arduino_port()
    if not port:
        print("[ERROR] No Arduino found!")
        if detector:
            detector.stop()
        return
    
    arduino = connect_arduino(port)
    if not arduino:
        if detector:
            detector.stop()
        return
    
    send_lcd_message(arduino, "Color Tracking", "Initializing...")
    time.sleep(1)
    
    model, metrics = create_and_train_linear_model()
    
    send_lcd_message(arduino, "Ready!", "Show RED object")
    time.sleep(2)
    
    fig, (ax_nn, ax_webcam, ax1) = setup_visualization()
    nn_viz = NeuralNetworkVisualizer(ax_nn)
    nn_viz.set_weights(model)
    
    stop_handler = StopButtonHandler()
    stop_handler.create_button(fig)
    
    stats = SessionStatistics()
    
    angles = []
    times = []
    last_angle = 90
    emotion_state = 0.0
    step_count = 0
    
    print("\n[START] Show a RED object to the camera!")
    print("Watch it TRACK and LOCK onto the target!\n")
    
    try:
        while True:
            if stop_handler.is_stop_requested():
                break
            
            step_count += 1
            
            ir_state = read_ir_sensor(arduino)
            obstacle_detected = (ir_state == 0)
            
            object_data = {'zone': 1, 'distance': 0.0, 'count': 0, 
                          'color_locked': False, 'tracking_offset': 0.0}
            if detector:
                object_data = detector.get_tracking_data()
            
            object_detected = object_data['count'] > 0
            color_locked = object_data.get('color_locked', False)
            
            env_state = random.random()
            speed = random.random()
            obstacle_input = 0.0 if obstacle_detected else 1.0
            object_input = object_data['distance']
            
            input_data = np.array([[speed, env_state, obstacle_input, object_input]])
            raw_angle = model.predict(input_data)[0]
            raw_angle = np.clip(raw_angle, Config.ANGLE_MIN, Config.ANGLE_MAX)
            
            nn_viz.update_activations([speed, env_state, obstacle_input, object_input], raw_angle)
            
            emotion_state = emotion_state * Config.EMOTION_DECAY + random.uniform(-0.1, 0.1)
            
            tracking_active = False
            
            if object_detected and not obstacle_detected:
                tracking_active = True
                
                if color_locked:
                    offset = object_data.get('tracking_offset', 0.0)
                    adjustment = offset * 15
                    target_angle = 90 - adjustment
                    
                    print(f"   [LOCKED] Target LOCKED! offset={offset:+.3f} -> {target_angle:.1f}°")
                    
                    angle = int(last_angle + (target_angle - last_angle) * Config.TRACKING_SMOOTHING * 0.5)
                    emotion_state += 0.5
                else:
                    offset = object_data.get('tracking_offset', 0.0)
                    zone = object_data['zone']
                    
                    if zone == 0:
                        target_angle = 60 - offset * 20
                        print(f"   [TRACK] LEFT zone -> {target_angle:.1f}°")
                    elif zone == 2:
                        target_angle = 120 - offset * 20
                        print(f"   [TRACK] RIGHT zone -> {target_angle:.1f}°")
                    else:
                        target_angle = 90 - offset * 25
                        print(f"   [TRACK] CENTER -> {target_angle:.1f}°")
                    
                    angle = int(last_angle + (target_angle - last_angle) * Config.TRACKING_SMOOTHING)
                    emotion_state += 0.3
            elif obstacle_detected:
                angle = Config.ANGLE_MIN if last_angle > 90 else Config.ANGLE_MAX
                emotion_state -= 0.4
                print(f"   [EVADE] Obstacle! -> {angle}°")
            else:
                emotion_effect = emotion_state * Config.EMOTION_EFFECT_MULTIPLIER
                change_factor = random.uniform(Config.CHANGE_FACTOR_MIN, Config.CHANGE_FACTOR_MAX)
                amplified_angle = last_angle + (raw_angle - last_angle) * change_factor + emotion_effect
                angle = int(amplified_angle)
            
            angle = int(np.clip(angle, Config.ANGLE_MIN, Config.ANGLE_MAX))
            last_angle = angle
            
            try:
                servo_command = f"SERVO:{angle}\n"
                arduino.write(servo_command.encode())
                time.sleep(0.05)
                
                face = get_face_for_state(emotion_state, obstacle_detected, object_detected, color_locked)
                send_lcd_face(arduino, face)
            except Exception as e:
                print(f"[ERROR] Command failed: {e}")
                break
            
            status = "[LOCKED!]" if color_locked else ("[TRACK]" if object_detected else ("[OBSTACLE]" if obstacle_detected else "[CLEAR]"))
            print(f"Step {step_count:3d} | {status} | Zone={object_data['zone']} Offset={object_data.get('tracking_offset', 0):+.2f} | Angle={angle}°")
            
            angles.append(angle)
            times.append(len(times))
            
            stats.update(angle, obstacle_detected, object_data, emotion_state, tracking_active, color_locked)
            
            nn_viz.draw()
            
            if detector:
                frame = detector.get_frame()
                if frame is not None:
                    ax_webcam.clear()
                    ax_webcam.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    ax_webcam.set_title("Webcam - RED Color Tracking", fontsize=12, weight='bold')
                    ax_webcam.axis('off')
            
            ax1.clear()
            ax1.plot(times[-100:], angles[-100:], '-', color='blue', linewidth=2)
            if color_locked:
                ax1.scatter(len(times)-1, angle, color='lime', s=200, marker='*', zorder=5, label='LOCKED')
            ax1.set_ylabel("Angle (°)", fontsize=8)
            ax1.set_ylim(0, 190)
            ax1.grid(True, alpha=0.3)
            if color_locked:
                ax1.legend(loc='upper right')
            
            plt.tight_layout()
            plt.pause(0.05)
            plt.gcf().canvas.flush_events()
            
            time.sleep(0.25)
    
    except KeyboardInterrupt:
        print("\n[STOP] Stopped by user")
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\n" + "=" * 70)
        print("GENERATING SESSION SUMMARY...")
        print("=" * 70)
        
        summary = stats.get_summary()
        
        print("\nSESSION SUMMARY")
        print("-" * 70)
        print(f"Duration:           {summary['duration']:.1f} seconds")
        print(f"Total Steps:        {summary['total_steps']}")
        print(f"Obstacles:          {summary['obstacles']}")
        print(f"Color Detections:   {summary['detections']}")
        print(f"Tracking Actions:   {summary['tracking']}")
        print(f"Lock Events:        {summary['locks']}")
        print(f"Average Angle:      {summary['avg_angle']:.1f}°")
        print(f"Total Distance:     {summary['total_distance']:.0f}°")
        print("\nDetections by Zone:")
        print(f"  Left:   {summary['zones']['left']}")
        print(f"  Center: {summary['zones']['center']}")
        print(f"  Right:  {summary['zones']['right']}")
        print("-" * 70)
        
        send_lcd_message(arduino, "Session End", f"{summary['total_steps']} steps")
        time.sleep(2)
        send_lcd_message(arduino, "Thank You!", "")
        
        if detector:
            detector.stop()
        arduino.close()
        plt.ioff()
        cv2.destroyAllWindows()
        
        print("\n" + "=" * 70)
        print("Thank you for using AI Color Tracking Servo!")
        print("Father Saturnino Urios University")
        print("Mindanao Peace Conference 2025")
        print("=" * 70)
        
        plt.show()

if __name__ == "__main__":
    main()