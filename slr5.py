# linear_regression_servo.py - EDUCATIONAL VERSION WITH LCD FACE & ANIMATED NEURAL NETWORK
# Author: Orlando Ritchie R. Natonton
# For: Mindanao Peace Conference 2025
# Description: AI Servo Controller using Linear Regression with Animated Neural Network Visualization

import serial
import time
import random
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from serial.tools import list_ports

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
    MAX_INPUT_HISTORY = 50
    OBSTACLE_DELAY = 0.2
    NORMAL_DELAY = 0.4
    NEURON_ACTIVATION_DECAY = 0.85
    NEURON_SIZE_MIN = 200
    NEURON_SIZE_MAX = 800
    CONNECTION_ALPHA_MIN = 0.1
    CONNECTION_ALPHA_MAX = 0.9

# -------------------------------------------------------------
# LCD FACE DEFINITIONS
# -------------------------------------------------------------
class LCDFaces:
    STARTUP = ["[]     []", "[_______]"]
    HAPPY = [" []     []", "[_______]"]
    VERY_HAPPY = ["  []     []", "+[_______]+"]
    NEUTRAL = ["[]     []", "_________"]
    CALM = ["[]     []", " ___]__"]
    UPSET = ["[]     []", "[-------]"]
    WORRIED = ["[*]     [*]", "  |-----|"]
    ALERT = ["[**]  [**]", "  |-----|"]
    SCARED = ["[**]  [**]", "  |-----|"]

# -------------------------------------------------------------
# NEURAL NETWORK VISUALIZATION CLASS
# -------------------------------------------------------------
class NeuralNetworkVisualizer:
    def __init__(self, ax):
        self.ax = ax
        self.input_neurons = 3
        self.output_neurons = 1
        self.input_positions = [(0.2, 0.75), (0.2, 0.5), (0.2, 0.25)]
        self.output_position = (0.8, 0.5)
        self.input_labels = ['Speed', 'Environment', 'Obstacle']
        self.output_label = 'Angle'
        self.input_activations = [0.0, 0.0, 0.0]
        self.output_activation = 0.0
        self.weights = [0.0, 0.0, 0.0]
        self.bias = 0.0
        
    def set_weights(self, model):
        self.weights = model.coef_.tolist()
        self.bias = model.intercept_
        
    def update_activations(self, inputs, output):
        for i in range(self.input_neurons):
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
        
        self.ax.text(0.5, 0.95, 'NEURAL NETWORK: AI Brain in Action', 
                    ha='center', fontsize=14, weight='bold',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        self.ax.text(0.5, 0.88, 'Linear Regression = Simple 1-Layer Network', 
                    ha='center', fontsize=9, style='italic', color='darkblue')
        
        # Draw connections
        for i in range(self.input_neurons):
            x1, y1 = self.input_positions[i]
            x2, y2 = self.output_position
            weight = self.weights[i]
            weight_magnitude = abs(weight) / (max(abs(w) for w in self.weights) + 0.001)
            color = 'green' if weight > 0 else 'red'
            activation_strength = self.input_activations[i]
            line_width = 1 + weight_magnitude * activation_strength * 8
            alpha = Config.CONNECTION_ALPHA_MIN + (Config.CONNECTION_ALPHA_MAX - Config.CONNECTION_ALPHA_MIN) * activation_strength
            
            self.ax.plot([x1, x2], [y1, y2], color=color, linewidth=line_width, 
                        alpha=alpha, zorder=1)
            
            mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
            self.ax.text(mid_x, mid_y, f'{weight:+.1f}', 
                        fontsize=8, ha='center',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
        
        # Draw input neurons
        for i in range(self.input_neurons):
            x, y = self.input_positions[i]
            activation = self.input_activations[i]
            size = Config.NEURON_SIZE_MIN + (Config.NEURON_SIZE_MAX - Config.NEURON_SIZE_MIN) * activation
            color_intensity = 0.3 + 0.7 * activation
            color = plt.cm.Blues(color_intensity)
            
            circle = Circle((x, y), 0.06, color=color, ec='darkblue', linewidth=2, zorder=3)
            self.ax.add_patch(circle)
            
            if activation > 0.5:
                glow_circle = Circle((x, y), 0.08, color=color, alpha=0.3, zorder=2)
                self.ax.add_patch(glow_circle)
            
            self.ax.text(x - 0.15, y, self.input_labels[i], 
                        fontsize=10, ha='right', va='center', weight='bold')
            self.ax.text(x, y, f'{activation:.2f}', 
                        fontsize=8, ha='center', va='center', color='white', weight='bold')
        
        # Draw output neuron
        x, y = self.output_position
        activation = self.output_activation
        size = Config.NEURON_SIZE_MIN * 1.5 + (Config.NEURON_SIZE_MAX - Config.NEURON_SIZE_MIN) * activation
        color_intensity = 0.3 + 0.7 * activation
        color = plt.cm.Oranges(color_intensity)
        
        circle = Circle((x, y), 0.08, color=color, ec='darkorange', linewidth=3, zorder=3)
        self.ax.add_patch(circle)
        
        if activation > 0.3:
            glow_circle = Circle((x, y), 0.11, color=color, alpha=0.4, zorder=2)
            self.ax.add_patch(glow_circle)
            if activation > 0.6:
                glow_circle2 = Circle((x, y), 0.14, color=color, alpha=0.2, zorder=1)
                self.ax.add_patch(glow_circle2)
        
        self.ax.text(x + 0.15, y, self.output_label, 
                    fontsize=11, ha='left', va='center', weight='bold')
        
        actual_angle = Config.ANGLE_MIN + activation * (Config.ANGLE_MAX - Config.ANGLE_MIN)
        self.ax.text(x, y, f'{actual_angle:.0f}°', 
                    fontsize=9, ha='center', va='center', color='white', weight='bold')
        
        # Draw bias node
        bias_x, bias_y = 0.5, 0.1
        bias_circle = Circle((bias_x, bias_y), 0.04, color='lightgray', 
                           ec='black', linewidth=2, zorder=3)
        self.ax.add_patch(bias_circle)
        self.ax.text(bias_x, bias_y - 0.08, f'Bias: {self.bias:.1f}', 
                    fontsize=8, ha='center', weight='bold')
        self.ax.plot([bias_x, x], [bias_y, y], 'k--', linewidth=2, alpha=0.4, zorder=1)
        
        # Information panel
        info_text = (
            "WHAT YOU'RE SEEING:\n"
            "• Blue neurons = Input signals\n"
            "• Orange neuron = Output angle\n"
            "• Green lines = Positive influence\n"
            "• Red lines = Negative influence\n"
            "• Thickness = Signal strength\n"
            "• Glow = High activation\n\n"
            "This IS the AI thinking!"
        )
        self.ax.text(0.5, 0.02, info_text, fontsize=7, ha='center', va='bottom',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7),
                    family='monospace')

# -------------------------------------------------------------
# AUTO-DETECT ARDUINO PORT
# -------------------------------------------------------------
def detect_arduino_port():
    print("[PORT] Scanning for Arduino devices...")
    ports = list_ports.comports()
    
    # Print all available ports for debugging
    print(f"[DEBUG] Found {len(ports)} serial port(s):")
    for port in ports:
        print(f"   - {port.device}: {port.description}")
    
    # Try to find Arduino
    for port in ports:
        port_desc = port.description.lower()
        port_dev = port.device.lower()
        if any(keyword in port_desc or keyword in port_dev for keyword in 
               ["arduino", "usbmodem", "usbserial", "ch340", "ch341", "cp210", "ftdi"]):
            print(f"[OK] Arduino detected on {port.device}")
            return port.device
    
    # If only one port, ask user
    if len(ports) == 1:
        response = input(f"[?] Found one port: {ports[0].device}. Use this? (y/n): ")
        if response.lower() == 'y':
            return ports[0].device
    
    # Manual port selection
    if len(ports) > 0:
        print("\n[INPUT] Please select port number:")
        for i, port in enumerate(ports):
            print(f"   {i+1}. {port.device} - {port.description}")
        try:
            choice = int(input("Enter number (or 0 to skip): "))
            if 1 <= choice <= len(ports):
                return ports[choice-1].device
        except:
            pass
    
    print("[ERROR] No Arduino found or selected.")
    return None

# -------------------------------------------------------------
# CONNECT TO ARDUINO
# -------------------------------------------------------------
def connect_arduino(port):
    try:
        arduino = serial.Serial(port, 9600, timeout=2)
        time.sleep(3)
        print("[INIT] Waiting for Arduino initialization...")
        start_time = time.time()
        while time.time() - start_time < 5:
            if arduino.in_waiting > 0:
                response = arduino.readline().decode().strip()
                print(f"   Arduino says: {response}")
                if response == "READY":
                    print(f"[OK] Connected successfully to {port}")
                    return arduino
        print("[WARN] No READY signal, proceeding anyway...")
        return arduino
    except Exception as e:
        print(f"[ERROR] Could not open port {port}. Error: {e}")
        return None

# -------------------------------------------------------------
# LCD HELPER FUNCTIONS
# -------------------------------------------------------------
def send_lcd_face(arduino, face_lines):
    try:
        line1 = face_lines[0][:16].ljust(16)
        line2 = face_lines[1][:16].ljust(16)
        message = f"LCD|{line1}|{line2}\n"
        arduino.write(message.encode())
        time.sleep(0.05)
    except serial.SerialException as e:
        print(f"[WARN] LCD communication error: {e}")

def send_lcd_message(arduino, line1, line2=""):
    try:
        message = f"LCD|{line1[:16]}|{line2[:16]}\n"
        arduino.write(message.encode())
        time.sleep(0.05)
    except serial.SerialException as e:
        print(f"[WARN] LCD communication error: {e}")

def get_face_for_emotion(emotion, obstacle_detected):
    if obstacle_detected:
        return LCDFaces.SCARED
    elif emotion > 0.5:
        return LCDFaces.VERY_HAPPY
    elif emotion > 0.2:
        return LCDFaces.HAPPY
    elif emotion > -0.2:
        return LCDFaces.NEUTRAL
    elif emotion > -0.5:
        return LCDFaces.UPSET
    else:
        return LCDFaces.WORRIED

def send_lcd_status_with_face(arduino, angle, emotion, obstacle_detected):
    face = get_face_for_emotion(emotion, obstacle_detected)
    send_lcd_face(arduino, face)

# -------------------------------------------------------------
# IR SENSOR READING FUNCTION
# -------------------------------------------------------------
def read_ir_sensor(arduino):
    try:
        arduino.flushInput()
        arduino.write(b"GET_IR\n")
        time.sleep(0.05)
        if arduino.in_waiting > 0:
            response = arduino.readline().decode().strip()
            if response.startswith("IR:"):
                return int(response.split(":")[1])
    except serial.SerialException as e:
        print(f"[WARN] IR sensor read error: {e}")
    return 1

# -------------------------------------------------------------
# CREATE AND TRAIN LINEAR REGRESSION MODEL
# -------------------------------------------------------------
def create_and_train_linear_model():
    print("\n[MODEL] Creating Linear Regression model...")
    print("=" * 60)
    print("WHY LINEAR REGRESSION?")
    print("- SIMPLE: Just an equation like y = mx + b")
    print("- TRANSPARENT: We can see exactly what the AI learned")
    print("- FAST: Makes predictions instantly")
    print("- INTERPRETABLE: Easy to explain to anyone")
    print("=" * 60)
    
    print(f"\n[TRAIN] Generating {Config.TRAINING_SAMPLES} training examples...")
    X_train = np.random.rand(Config.TRAINING_SAMPLES, 3)
    y_train = []
    
    for i in range(Config.TRAINING_SAMPLES):
        speed, env, obstacle = X_train[i]
        if obstacle < 0.3:
            if random.random() > 0.5:
                angle = Config.ANGLE_MIN + random.randint(0, 15)
            else:
                angle = Config.ANGLE_MAX - random.randint(0, 15)
        else:
            center = (Config.ANGLE_MIN + Config.ANGLE_MAX) / 2
            range_factor = (speed * 0.3 + env * 0.3)
            angle = center + (random.random() - 0.5) * 100 * range_factor
            angle = np.clip(angle, Config.ANGLE_MIN, Config.ANGLE_MAX)
        y_train.append(angle)
    
    y_train = np.array(y_train)
    split_idx = int(0.8 * len(X_train))
    X_train_split, X_val = X_train[:split_idx], X_train[split_idx:]
    y_train_split, y_val = y_train[:split_idx], y_train[split_idx:]
    
    model = LinearRegression()
    print("\n[TRAIN] Training Linear Regression model...")
    model.fit(X_train_split, y_train_split)
    
    y_pred_train = model.predict(X_train_split)
    y_pred_val = model.predict(X_val)
    
    train_mae = mean_absolute_error(y_train_split, y_pred_train)
    val_mae = mean_absolute_error(y_val, y_pred_val)
    train_r2 = r2_score(y_train_split, y_pred_train)
    val_r2 = r2_score(y_val, y_pred_val)
    
    print("\n[OK] Training Complete!")
    print("=" * 60)
    print("MODEL PERFORMANCE:")
    print(f"  Training MAE: {train_mae:.2f} degrees")
    print(f"  Validation MAE: {val_mae:.2f} degrees")
    print(f"  Training R2: {train_r2:.4f}")
    print(f"  Validation R2: {val_r2:.4f}")
    print("=" * 60)
    print("\n[EQUATION] THE AI LEARNED THIS EQUATION:")
    print("=" * 60)
    print(f"Angle = {model.intercept_:.2f}")
    print(f"      + ({model.coef_[0]:+.2f} x Speed)")
    print(f"      + ({model.coef_[1]:+.2f} x Environment)")
    print(f"      + ({model.coef_[2]:+.2f} x Obstacle)")
    print("=" * 60)
    
    metrics = {
        'train_mae': train_mae,
        'val_mae': val_mae,
        'train_r2': train_r2,
        'val_r2': val_r2
    }
    return model, metrics

# -------------------------------------------------------------
# OBSTACLE EVASION LOGIC
# -------------------------------------------------------------
def calculate_evasion_angle(last_angle, consecutive_obstacles):
    if consecutive_obstacles > 2:
        if last_angle > 90:
            evasion_angle = Config.ANGLE_MIN
            print(f"   [EVADE] MAXIMUM EVASION LEFT -> {evasion_angle} deg")
        else:
            evasion_angle = Config.ANGLE_MAX
            print(f"   [EVADE] MAXIMUM EVASION RIGHT -> {evasion_angle} deg")
        emotion_delta = -0.6
    elif consecutive_obstacles > 1:
        if last_angle > 90:
            evasion_angle = max(Config.ANGLE_MIN, last_angle - random.randint(60, 90))
            print(f"   [EVADE] STRONG rotation LEFT: {last_angle} -> {evasion_angle} deg")
        else:
            evasion_angle = min(Config.ANGLE_MAX, last_angle + random.randint(60, 90))
            print(f"   [EVADE] STRONG rotation RIGHT: {last_angle} -> {evasion_angle} deg")
        emotion_delta = -0.4
    else:
        center_offset = last_angle - 90
        if center_offset > 0:
            evasion_angle = max(Config.ANGLE_MIN, last_angle - random.randint(40, 60))
            print(f"   [EVADE] Initial evasion LEFT: {last_angle} -> {evasion_angle} deg")
        else:
            evasion_angle = min(Config.ANGLE_MAX, last_angle + random.randint(40, 60))
            print(f"   [EVADE] Initial evasion RIGHT: {last_angle} -> {evasion_angle} deg")
        emotion_delta = -0.2
    return evasion_angle, emotion_delta

# -------------------------------------------------------------
# VISUALIZATION SETUP
# -------------------------------------------------------------
def setup_visualization():
    plt.ion()
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.4)
    
    ax_nn = fig.add_subplot(gs[:, 0:2])
    ax1 = fig.add_subplot(gs[0, 2])
    ax1.set_title("Servo Angle", fontsize=10)
    ax1.set_xlabel("Time Step", fontsize=8)
    ax1.set_ylabel("Angle (deg)", fontsize=8)
    
    ax2 = fig.add_subplot(gs[1, 2])
    ax2.set_title("IR Obstacle", fontsize=10)
    ax2.set_xlabel("Time Step", fontsize=8)
    ax2.set_ylabel("Status", fontsize=8)
    
    ax3 = fig.add_subplot(gs[2, 2])
    ax3.set_title("Statistics", fontsize=10)
    ax3.axis('off')
    
    return fig, (ax_nn, ax1, ax2, ax3)

# -------------------------------------------------------------
# MAIN CONTROL LOOP
# -------------------------------------------------------------
def main():
    print("\n" + "=" * 60)
    print("  LINEAR REGRESSION SERVO WITH ANIMATED NEURAL NETWORK")
    print("  Father Saturnino Urios University")
    print("  Mindanao Peace Conference 2025")
    print("=" * 60 + "\n")
    
    port = detect_arduino_port()
    if port is None:
        print("\n[ERROR] No Arduino connected! Please:")
        print("   1. Connect your Arduino via USB")
        print("   2. Make sure the Arduino sketch is uploaded")
        print("   3. Close Arduino IDE Serial Monitor if open")
        print("   4. Try again")
        return
    
    arduino = connect_arduino(port)
    if not arduino:
        print("\n[ERROR] Failed to connect to Arduino!")
        print("   - Check USB connection")
        print("   - Verify correct port")
        print("   - Close other programs using the port")
        return
    
    print(f"\n[SUCCESS] Connected to Arduino on {port}")
    send_lcd_face(arduino, LCDFaces.STARTUP)
    time.sleep(2)
    send_lcd_message(arduino, "Linear Reg AI", "Initializing...")
    time.sleep(1)
    
    model, metrics = create_and_train_linear_model()
    
    send_lcd_message(arduino, "AI Ready!", "Training Done!")
    time.sleep(1)
    send_lcd_face(arduino, LCDFaces.HAPPY)
    time.sleep(2)
    
    fig, (ax_nn, ax1, ax2, ax3) = setup_visualization()
    nn_viz = NeuralNetworkVisualizer(ax_nn)
    nn_viz.set_weights(model)
    
    angles = []
    times = []
    obstacle_history = []
    evasion_events = []
    last_angle = 90
    emotion_state = 0.0
    obstacle_count = 0
    evasion_count = 0
    consecutive_obstacles = 0
    step_count = 0
    
    print("\n[START] Starting AI-Servo control with Animated Neural Network")
    print("Press Ctrl+C to stop.\n")
    
    try:
        while True:
            step_count += 1
            
            # Read IR sensor from Arduino
            ir_state = read_ir_sensor(arduino)
            obstacle_detected = (ir_state == 0)
            
            if obstacle_detected:
                consecutive_obstacles += 1
                if consecutive_obstacles == 1:
                    obstacle_count += 1
            else:
                if consecutive_obstacles > 0:
                    print(f"[OK] Obstacle cleared after {consecutive_obstacles} cycles!")
                consecutive_obstacles = 0
            
            env_state = random.random()
            speed = random.random()
            obstacle_input = 0.0 if obstacle_detected else 1.0
            
            input_data = np.array([[speed, env_state, obstacle_input]])
            raw_angle = model.predict(input_data)[0]
            raw_angle = np.clip(raw_angle, Config.ANGLE_MIN, Config.ANGLE_MAX)
            
            nn_viz.update_activations([speed, env_state, obstacle_input], raw_angle)
            
            emotion_state = emotion_state * Config.EMOTION_DECAY + random.uniform(-0.2, 0.2)
            
            if obstacle_detected:
                evasion_count += 1
                print(f"[OBSTACLE] Detected! Using evasion logic... (detection #{consecutive_obstacles})")
                evasion_angle, emotion_delta = calculate_evasion_angle(last_angle, consecutive_obstacles)
                emotion_state += emotion_delta
                amplified_angle = evasion_angle
            else:
                emotion_effect = emotion_state * Config.EMOTION_EFFECT_MULTIPLIER
                change_factor = random.uniform(Config.CHANGE_FACTOR_MIN, Config.CHANGE_FACTOR_MAX)
                amplified_angle = last_angle + (raw_angle - last_angle) * change_factor + emotion_effect
            
            angle = int(np.clip(amplified_angle, Config.ANGLE_MIN, Config.ANGLE_MAX))
            last_angle = angle
            
            # Send servo command to Arduino
            try:
                servo_command = f"SERVO:{angle}\n"
                print(f"   [SERVO] Sending: {servo_command.strip()}")
                arduino.write(servo_command.encode())
                time.sleep(0.05)
                
                # Check for Arduino response
                if arduino.in_waiting > 0:
                    response = arduino.readline().decode().strip()
                    print(f"   [ARDUINO] Response: {response}")
                
                send_lcd_status_with_face(arduino, angle, emotion_state, obstacle_detected)
            except serial.SerialException as e:
                print(f"[ERROR] Serial communication error: {e}")
                print("   Arduino may have disconnected!")
                break
            except Exception as e:
                print(f"[ERROR] Servo command failed: {e}")
            
            status = "[EVADING]" if obstacle_detected else "[CLEAR]"
            print(f"Step {step_count:3d} | {status} | Speed={speed:.3f}, Env={env_state:.3f} | Pred={raw_angle:.1f} -> Final={angle}°")
            
            angles.append(angle)
            times.append(len(times))
            obstacle_history.append(1 if obstacle_detected else 0)
            evasion_events.append(angle if obstacle_detected else np.nan)
            
            if len(times) > Config.MAX_HISTORY_POINTS:
                times = times[-Config.MAX_HISTORY_POINTS:]
                angles = angles[-Config.MAX_HISTORY_POINTS:]
                obstacle_history = obstacle_history[-Config.MAX_HISTORY_POINTS:]
                evasion_events = evasion_events[-Config.MAX_HISTORY_POINTS:]
            
            nn_viz.draw()
            
            ax1.clear()
            ax1.plot(times, angles, '-', color='blue', linewidth=2)
            ax1.scatter(times, evasion_events, color='red', s=100, marker='X', zorder=5)
            ax1.set_title(f"Servo Angle", fontsize=10)
            ax1.set_xlabel("Time", fontsize=8)
            ax1.set_ylabel("Angle", fontsize=8)
            ax1.set_ylim(0, 190)
            ax1.grid(True, alpha=0.3)
            ax1.tick_params(labelsize=8)
            
            ax2.clear()
            ax2.fill_between(times, obstacle_history, color='red', alpha=0.4)
            ax2.set_title("IR Obstacle", fontsize=10)
            ax2.set_xlabel("Time", fontsize=8)
            ax2.set_ylabel("Status", fontsize=8)
            ax2.set_ylim(-0.1, 1.1)
            ax2.grid(True, alpha=0.3)
            ax2.tick_params(labelsize=8)
            
            ax3.clear()
            ax3.axis('off')
            stats_text = f"""
LIVE STATISTICS
---------------
Steps: {step_count}
Obstacles: {obstacle_count}
Evasions: {evasion_count}

CURRENT STATE
-------------
Speed: {speed:.3f}
Env: {env_state:.3f}
Obstacle: {"YES" if obstacle_detected else "NO"}

PREDICTION
----------
AI Angle: {raw_angle:.1f}°
Final: {angle}°
Emotion: {emotion_state:+.2f}

MODEL INFO
----------
MAE: {metrics['val_mae']:.1f}°
R²: {metrics['val_r2']:.3f}
"""
            ax3.text(0.05, 0.95, stats_text, fontsize=8, verticalalignment='top',
                    family='monospace', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.6))
            
            plt.tight_layout()
            plt.pause(0.05)
            
            time.sleep(Config.OBSTACLE_DELAY if obstacle_detected else Config.NORMAL_DELAY)
    
    except KeyboardInterrupt:
        print("\n" + "=" * 60)
        print("[STOP] Program stopped by user.")
        print(f"[STATS] Final Statistics:")
        print(f"   - Total steps: {step_count}")
        print(f"   - Obstacles detected: {obstacle_count}")
        print(f"   - Evasion maneuvers: {evasion_count}")
        print("=" * 60)
        send_lcd_face(arduino, LCDFaces.NEUTRAL)
        time.sleep(1)
        send_lcd_message(arduino, "System", "Stopped")
    except Exception as e:
        print(f"[ERROR] Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        send_lcd_face(arduino, LCDFaces.WORRIED)
        time.sleep(1)
        send_lcd_message(arduino, "ERROR", str(e)[:16])
    finally:
        arduino.close()
        plt.ioff()
        plt.show()
        
        print("\n" + "=" * 60)
        print("Thank you for using Animated Neural Network Servo Control!")
        print("Father Saturnino Urios University")
        print("Mindanao Peace Conference 2025")
        print("=" * 60)

if __name__ == "__main__":
    main()