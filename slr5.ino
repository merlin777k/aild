// Arduino code for Servo + IR Sensor + I2C LCD Display
// Compatible with obstacle_lcd.py
// Uses I2C LCD on pins A4 (SDA) and A5 (SCL)
#include <Servo.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// Pin definitions
#define SERVO_PIN 10
#define IR_SENSOR_PIN 8  // Change to your actual IR sensor pin

// I2C LCD setup (address 0x27, 16 columns, 2 rows)
// If 0x27 doesn't work, try 0x3F
LiquidCrystal_I2C lcd(0x27, 16, 2);

Servo myServo;
int currentAngle = 90;

// Custom characters for emojis
byte happyFace[8] = {
  0b00000,
  0b01010,
  0b01010,
  0b00000,
  0b10001,
  0b01110,
  0b00000,
  0b00000
};

byte sadFace[8] = {
  0b00000,
  0b01010,
  0b01010,
  0b00000,
  0b01110,
  0b10001,
  0b00000,
  0b00000
};

byte neutralFace[8] = {
  0b00000,
  0b01010,
  0b01010,
  0b00000,
  0b00000,
  0b11111,
  0b00000,
  0b00000
};

byte alertFace[8] = {
  0b00000,
  0b10001,
  0b01010,
  0b00100,
  0b00000,
  0b11111,
  0b00000,
  0b00000
};

void setup() {
  Serial.begin(9600);
  
  // Setup servo
  myServo.attach(SERVO_PIN);
  myServo.write(90);
  
  // Setup IR sensor
  pinMode(IR_SENSOR_PIN, INPUT);
  
  // Setup I2C LCD
  lcd.init();                      // Initialize the LCD
  lcd.backlight();                 // Turn on backlight
  
  // Create custom characters
  lcd.createChar(0, happyFace);    // H
  lcd.createChar(1, sadFace);      // S
  lcd.createChar(2, neutralFace);  // N
  lcd.createChar(3, alertFace);    // A (Alert/Angry)
  
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("Initializing...");
  lcd.setCursor(0, 1);
  lcd.print("Please wait");
  
  delay(1000);
  
  lcd.clear();
  lcd.print("System Ready!");
  
  // Send ready signal to Python
  Serial.println("READY");
  delay(500);
}

void loop() {
  // Check for incoming commands from Python
  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    command.trim();
    
    // Handle IR sensor request
    if (command == "GET_IR") {
      int irState = digitalRead(IR_SENSOR_PIN);
      Serial.print("IR:");
      Serial.println(irState);
    }
    
    // Handle LCD messages (format: LCD|line1|line2|emoji)
    else if (command.startsWith("LCD|")) {
      int pipe1 = command.indexOf('|', 4);
      int pipe2 = command.indexOf('|', pipe1 + 1);
      int pipe3 = command.indexOf('|', pipe2 + 1);
      
      String line1 = command.substring(4, pipe1);
      String line2 = "";
      String emoji = "";
      
      if (pipe1 > 0) {
        if (pipe2 > pipe1) {
          line2 = command.substring(pipe1 + 1, pipe2);
          if (pipe3 > pipe2) {
            emoji = command.substring(pipe2 + 1, pipe3);
          }
        } else {
          line2 = command.substring(pipe1 + 1);
        }
      }
      
      lcd.clear();
      lcd.setCursor(0, 0);
      lcd.print(line1);
      
      if (line2.length() > 0) {
        lcd.setCursor(0, 1);
        lcd.print(line2);
      }
      
      // Add emoji if specified
      if (emoji.length() > 0) {
        lcd.setCursor(15, 0);
        if (emoji == "H") lcd.write(byte(0));      // Happy
        else if (emoji == "S") lcd.write(byte(1)); // Sad
        else if (emoji == "N") lcd.write(byte(2)); // Neutral
        else if (emoji == "A") lcd.write(byte(3)); // Alert/Angry
      }
    }
    
    // Handle servo angle commands (format: SERVO:90)
    else if (command.startsWith("SERVO:")) {
      int angle = command.substring(6).toInt();
      if (angle >= 0 && angle <= 180) {
        myServo.write(angle);
        currentAngle = angle;
        // Optional: Send confirmation
        // Serial.println("OK");
      }
    }
  }
  
  delay(10);  // Small delay to prevent overload
}