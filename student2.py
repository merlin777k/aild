# simple_ai_servo.py - STUDENT DEMO VERSION
# Simplified version matching online demo at http://178.128.219.162/aild/
# Author: Orlando Ritchie R. Natonton
# For: Students to replicate online experience with physical hardware
# HARDWARE: Servo on Pin 10, IR Sensor on Pin 7

import serial
import time
import random
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from serial.tools import list_ports

# ============================================
# SIMPLE CONFIGURATION
# ============================================
ANGLE_MIN = 0      # Changed from 30 to 0
ANGLE_MAX = 180
TRAINING_SAMPLES = 200  # Reduced for faster startup
SERVO_PIN = 10  # Servo connected to Pin 10

# ============================================
# FIND ARDUINO
# ============================================
def find_arduino():
    """Auto-detect Arduino port"""
    print("\n🔍 Looking for Arduino...")
    ports = list_ports.comports()
    
    for port in ports:
        if any(word in port.description.lower() for word in ["arduino", "ch340", "usb"]):
            print(f"✅ Found Arduino on {port.device}")
            return port.device
    
    if ports:
        print(f"⚠️  Using first available port: {ports[0].device}")
        return ports[0].device
    
    return None

# ============================================
# TRAIN SIMPLE AI MODEL
# ============================================
def train_ai_model():
    """Train a simple Linear Regression model"""
    print("\n🧠 Training AI Model...")
    
    # Generate training data
    X_train = np.random.rand(TRAINING_SAMPLES, 3)  # Speed, Environment, Obstacle
    y_train = []
    
    for speed, env, obstacle in X_train:
        if obstacle < 0.3:  # Obstacle detected
            angle = random.choice([ANGLE_MIN + 10, ANGLE_MAX - 10])
        else:  # No obstacle
            center = (ANGLE_MIN + ANGLE_MAX) / 2
            angle = center + (speed - 0.5) * 100 + (env - 0.5) * 50
            angle = np.clip(angle, ANGLE_MIN, ANGLE_MAX)
        y_train.append(angle)
    
    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    print(f"✅ AI Model Ready!")
    print(f"📐 Equation: Angle = {model.intercept_:.1f} + {model.coef_[0]:+.1f}×Speed + {model.coef_[1]:+.1f}×Env + {model.coef_[2]:+.1f}×Obstacle")
    
    return model

# ============================================
# SEND COMMAND TO ARDUINO
# ============================================
def send_servo_command(arduino, angle):
    """Send servo angle to Arduino"""
    try:
        # Clear any pending data first
        arduino.reset_input_buffer()
        arduino.reset_output_buffer()
        
        command = f"SERVO:{int(angle)}\n"
        arduino.write(command.encode())
        arduino.flush()  # Make sure data is sent
        print(f"   [DEBUG] Sent: {command.strip()}")
        time.sleep(0.15)  # Longer delay for servo to respond
        
        # Wait for confirmation
        timeout = time.time() + 1.0  # Increased timeout
        response_received = False
        
        while time.time() < timeout:
            if arduino.in_waiting > 0:
                response = arduino.readline().decode().strip()
                print(f"   [DEBUG] Arduino response: {response}")
                if response.startswith("SERVO_OK"):
                    response_received = True
                    break
            time.sleep(0.05)
        
        if not response_received:
            print(f"   [WARN] No response from Arduino (but command was sent)")
            # Check if there's any data in buffer
            if arduino.in_waiting > 0:
                stray_data = arduino.read(arduino.in_waiting).decode()
                print(f"   [DEBUG] Stray data in buffer: {stray_data}")
        
        return response_received
        
    except Exception as e:
        print(f"   [ERROR] Servo command failed: {e}")
        return False

def send_lcd_message(arduino, line1, line2=""):
    """Send message to LCD"""
    try:
        message = f"LCD|{line1[:16]}|{line2[:16]}\n"
        arduino.write(message.encode())
        time.sleep(0.05)
    except Exception as e:
        print(f"   [WARN] LCD error: {e}")

def read_ir_sensor(arduino):
    """Read IR sensor (returns 0 if obstacle, 1 if clear)"""
    try:
        arduino.flushInput()
        arduino.write(b"GET_IR\n")
        time.sleep(0.1)  # Increased delay
        
        timeout = time.time() + 0.5
        while time.time() < timeout:
            if arduino.in_waiting > 0:
                response = arduino.readline().decode().strip()
                if response.startswith("IR:"):
                    ir_value = int(response.split(":")[1])
                    return ir_value
        print("   [WARN] No IR response")
    except Exception as e:
        print(f"   [ERROR] IR read error: {e}")
    return 1  # Default: no obstacle

# ============================================
# INTERACTIVE TRAINING MODE
# ============================================
def interactive_training_mode(arduino):
    """
    Allow students to manually train the AI - like online demo!
    Commands:
    - SETDATA: Start collecting training data
    - LEARN [samples]: Train AI with specified samples (e.g., LEARN 100)
    - MOVE [angle]: Move servo to specific angle (e.g., MOVE 90)
    """
    print("\n" + "="*50)
    print("   📚 INTERACTIVE TRAINING MODE")
    print("   (Like the online demo: SETDATA, LEARN, MOVE)")
    print("="*50)
    print("\nAvailable commands:")
    print("   SETDATA         - Prepare to collect training data")
    print("   LEARN [samples] - Train AI (e.g., LEARN 100)")
    print("   MOVE [angle]    - Move servo 0-180° (e.g., MOVE 90)")
    print("   SWEEP           - Sweep servo from 0° to 180°")
    print("   AUTO            - Start automatic demo mode")
    print("   QUIT            - Exit program")
    print("="*50)
    
    training_data_X = []
    training_data_y = []
    model = None
    
    while True:
        command = input("\n💬 Enter command: ").strip().upper()
        
        if command == "SETDATA":
            print("\n📊 Data collection mode activated!")
            print("   Generating random training examples...")
            training_data_X = []
            training_data_y = []
            
            # Collect some sample data
            for i in range(50):
                speed = random.random()
                env = random.random()
                obstacle = random.random()
                
                # Simple rule: if obstacle detected, go to extreme angles
                if obstacle < 0.3:
                    angle = random.choice([ANGLE_MIN + 10, ANGLE_MAX - 10])
                else:
                    center = (ANGLE_MIN + ANGLE_MAX) / 2
                    angle = center + (speed - 0.5) * 100
                    angle = np.clip(angle, ANGLE_MIN, ANGLE_MAX)
                
                training_data_X.append([speed, env, obstacle])
                training_data_y.append(angle)
            
            print(f"✅ Collected {len(training_data_X)} training examples!")
            send_lcd_message(arduino, "Data Ready!", f"{len(training_data_X)} samples")
            
        elif command.startswith("LEARN"):
            parts = command.split()
            samples = int(parts[1]) if len(parts) > 1 else 100
            
            print(f"\n🧠 Training AI with {samples} samples...")
            send_lcd_message(arduino, "Learning...", f"{samples} samples")
            
            # Generate training data
            X_train = np.random.rand(samples, 3)
            y_train = []
            
            for speed, env, obstacle in X_train:
                if obstacle < 0.3:
                    angle = random.choice([ANGLE_MIN + 10, ANGLE_MAX - 10])
                else:
                    center = (ANGLE_MIN + ANGLE_MAX) / 2
                    angle = center + (speed - 0.5) * 100 + (env - 0.5) * 50
                    angle = np.clip(angle, ANGLE_MIN, ANGLE_MAX)
                y_train.append(angle)
            
            # Train the model
            model = LinearRegression()
            model.fit(X_train, y_train)
            
            print(f"✅ AI trained successfully!")
            print(f"📐 Learned equation:")
            print(f"   Angle = {model.intercept_:.1f} + {model.coef_[0]:+.1f}×Speed")
            print(f"         + {model.coef_[1]:+.1f}×Environment + {model.coef_[2]:+.1f}×Obstacle")
            send_lcd_message(arduino, "AI Trained!", "Ready to use")
            time.sleep(1)
            
        elif command.startswith("MOVE"):
            parts = command.split()
            if len(parts) < 2:
                print("❌ Usage: MOVE [angle] (e.g., MOVE 90)")
                continue
            
            try:
                angle = int(parts[1])
                if angle < ANGLE_MIN or angle > ANGLE_MAX:
                    print(f"❌ Angle must be between {ANGLE_MIN} and {ANGLE_MAX}")
                    continue
                
                print(f"\n🎯 Moving servo to {angle}°...")
                send_lcd_message(arduino, f"Moving to {angle}", "Manual control")
                
                # Send servo command with confirmation
                result = send_servo_command(arduino, angle)
                
                if result:
                    print(f"✅ Servo moved to {angle}°")
                else:
                    print(f"⚠️  Command sent but no confirmation received")
                    print(f"   Servo might have moved anyway - check physically!")
                
            except ValueError:
                print("❌ Invalid angle value")
                
        elif command == "AUTO":
            if model is None:
                print("❌ Please train the AI first using LEARN command!")
                continue
            print("\n▶️  Starting automatic demo mode...")
            send_lcd_message(arduino, "Auto Mode", "Starting...")
            time.sleep(1)
            return model  # Return model to start auto mode
            
        elif command == "QUIT":
            print("\n👋 Exiting program...")
            return None
            
        else:
            print(f"❌ Unknown command: {command}")
            print("   Try: SETDATA, LEARN 100, MOVE 90, AUTO, or QUIT")

# ============================================
# MAIN PROGRAM
# ============================================
def main():
    print("\n" + "="*50)
    print("   🤖 SIMPLE AI SERVO DEMO - STUDENT VERSION")
    print("   Replicate online demo with physical hardware!")
    print("="*50)
    
    print("\n🔍 TROUBLESHOOTING CHECKLIST:")
    print("   1. ✅ Arduino sketch uploaded?")
    print("   2. ✅ Servo connected to Pin 10?")
    print("   3. ✅ Servo has power (5V)?")
    print("   4. ✅ Arduino IDE Serial Monitor CLOSED?")
    print("   5. ✅ Correct COM port selected?")
    input("\nPress Enter when ready...")
    
    # Step 1: Connect to Arduino
    port = find_arduino()
    if not port:
        print("\n❌ No Arduino found!")
        print("   1. Connect Arduino via USB")
        print("   2. Upload the Arduino sketch")
        print("   3. Try again")
        return
    
    try:
        arduino = serial.Serial(port, 9600, timeout=2)
        time.sleep(3)  # Wait for Arduino to initialize
        print("✅ Connected to Arduino!")
        
        # Test servo immediately after connection
        print("\n🔧 Testing servo connection...")
        send_lcd_message(arduino, "Testing Servo", "0 to 180 sweep")
        
        # Test sequence - sweep from 0 to 180
        test_angles = [0, 45, 90, 135, 180, 90]
        for angle in test_angles:
            print(f"   Testing angle {angle}°...")
            result = send_servo_command(arduino, angle)
            if result:
                print(f"   ✅ Servo moved to {angle}°")
            else:
                print(f"   ⚠️  No confirmation for {angle}°")
            time.sleep(1)
        
        print("✅ Servo test complete!")
        time.sleep(1)
        
    except Exception as e:
        print(f"❌ Could not connect to {port}: {e}")
        return
    
    # Step 2: Interactive Training Mode (like online demo)
    print("\n" + "="*50)
    print("   Choose Mode:")
    print("   1. Interactive Mode (SETDATA, LEARN, MOVE commands)")
    print("   2. Quick Auto Mode (skip training)")
    print("="*50)
    
    mode = input("Select mode (1 or 2): ").strip()
    
    if mode == "1":
        # Interactive mode - students can type commands
        model = interactive_training_mode(arduino)
        if model is None:
            arduino.close()
            return
    else:
        # Quick auto mode - train automatically
        send_lcd_message(arduino, "Training AI...", "Please wait...")
        model = train_ai_model()
        send_lcd_message(arduino, "AI Ready!", "Starting demo")
        time.sleep(2)
    
    # Step 3: Setup visualization
    plt.ion()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    angles = []
    predictions = []
    obstacles = []
    step_count = 0
    
    print("\n▶️  Starting Demo (Press Ctrl+C to stop)")
    print("="*50)
    
    try:
        while True:
            step_count += 1
            
            # Read sensor
            ir_state = read_ir_sensor(arduino)
            obstacle_detected = (ir_state == 0)
            
            # Generate inputs (like online demo)
            speed = random.random()
            environment = random.random()
            obstacle_input = 0.0 if obstacle_detected else 1.0
            
            # AI Prediction
            inputs = np.array([[speed, environment, obstacle_input]])
            predicted_angle = model.predict(inputs)[0]
            predicted_angle = np.clip(predicted_angle, ANGLE_MIN, ANGLE_MAX)
            
            # Add some variation (like emotion in original)
            final_angle = predicted_angle + random.uniform(-10, 10)
            final_angle = int(np.clip(final_angle, ANGLE_MIN, ANGLE_MAX))
            
            # Send to servo
            send_servo_command(arduino, final_angle)
            
            # Update LCD
            status = "OBSTACLE!" if obstacle_detected else "Clear"
            send_lcd_message(arduino, f"Angle: {final_angle}", status)
            
            # Print status
            print(f"Step {step_count:3d} | {'🚨 OBSTACLE' if obstacle_detected else '✅ Clear'} | Speed={speed:.2f} Env={environment:.2f} → Angle={final_angle}°")
            
            # Store data for plotting
            angles.append(final_angle)
            predictions.append(predicted_angle)
            obstacles.append(1 if obstacle_detected else 0)
            
            # Keep only last 100 points
            if len(angles) > 100:
                angles = angles[-100:]
                predictions = predictions[-100:]
                obstacles = obstacles[-100:]
            
            # Update plots
            ax1.clear()
            ax1.plot(angles, 'b-', linewidth=2, label='Actual Angle')
            ax1.plot(predictions, 'r--', alpha=0.6, label='AI Prediction')
            ax1.set_ylabel('Angle (degrees)')
            ax1.set_title('🤖 AI Servo Control')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.set_ylim(0, 190)
            
            ax2.clear()
            ax2.fill_between(range(len(obstacles)), obstacles, color='red', alpha=0.5)
            ax2.set_ylabel('Obstacle')
            ax2.set_xlabel('Time Steps')
            ax2.set_title('🚨 Obstacle Detection')
            ax2.set_ylim(-0.1, 1.1)
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.pause(0.1)
            
            time.sleep(0.5)  # Update every 0.5 seconds
            
    except KeyboardInterrupt:
        print("\n\n⏹️  Demo stopped by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
    finally:
        # Cleanup
        send_lcd_message(arduino, "Demo Ended", "Thank you!")
        arduino.close()
        plt.ioff()
        plt.show()
        
        print("\n" + "="*50)
        print(f"   📊 Total steps: {step_count}")
        print(f"   🚨 Obstacles: {sum(obstacles)}")
        print("   ✅ Demo completed successfully!")
        print("="*50)

if __name__ == "__main__":
    main()