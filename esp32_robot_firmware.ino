/*
 * ESP32 Autonomous Robot Motor Driver & Telemetry Firmware
 * ========================================================
 * Receives motor velocity commands from the Python Vision & RL Brain over
 * Serial USB (115200 baud) or WiFi UDP/WebSocket:
 *   Format: "<left_pwm>,<right_pwm>\n" (e.g. "200,200\n" for forward, "-150,150\n" for left turn)
 * Controls dual H-bridge motor drivers (L298N, TB6612FNG, or DRV8833).
 * Reads HC-SR04 ultrasonic distance sensors for hardware-level emergency stop.
 */

#include <Arduino.h>

// Motor Driver Pins (TB6612FNG / L298N)
#define PIN_MOTOR_LEFT_PWM    18
#define PIN_MOTOR_LEFT_DIR    19
#define PIN_MOTOR_RIGHT_PWM   22
#define PIN_MOTOR_RIGHT_DIR   23

// Ultrasonic Emergency Distance Sensor (HC-SR04)
#define PIN_TRIG              5
#define PIN_ECHO              17

// Safety distance: stop motors if physical obstacle is closer than 18cm
#define EMERGENCY_STOP_CM     18.0

unsigned long last_cmd_time = 0;
const unsigned long WATCHDOG_TIMEOUT_MS = 600; // Stop if no serial command received for 600ms

void set_motors(int left_pwm, int right_pwm) {
  // Left Motor
  if (left_pwm >= 0) {
    digitalWrite(PIN_MOTOR_LEFT_DIR, HIGH);
    analogWrite(PIN_MOTOR_LEFT_PWM, constrain(left_pwm, 0, 255));
  } else {
    digitalWrite(PIN_MOTOR_LEFT_DIR, LOW);
    analogWrite(PIN_MOTOR_LEFT_PWM, constrain(-left_pwm, 0, 255));
  }

  // Right Motor
  if (right_pwm >= 0) {
    digitalWrite(PIN_MOTOR_RIGHT_DIR, HIGH);
    analogWrite(PIN_MOTOR_RIGHT_PWM, constrain(right_pwm, 0, 255));
  } else {
    digitalWrite(PIN_MOTOR_RIGHT_DIR, LOW);
    analogWrite(PIN_MOTOR_RIGHT_PWM, constrain(-right_pwm, 0, 255));
  }
}

float read_ultrasonic_cm() {
  digitalWrite(PIN_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(PIN_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(PIN_TRIG, LOW);
  long duration = pulseIn(PIN_ECHO, HIGH, 25000); // 25ms timeout (~4m max)
  if (duration == 0) return 999.0;
  return duration * 0.0343 / 2.0;
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_MOTOR_LEFT_PWM, OUTPUT);
  pinMode(PIN_MOTOR_LEFT_DIR, OUTPUT);
  pinMode(PIN_MOTOR_RIGHT_PWM, OUTPUT);
  pinMode(PIN_MOTOR_RIGHT_DIR, OUTPUT);

  pinMode(PIN_TRIG, OUTPUT);
  pinMode(PIN_ECHO, INPUT);

  set_motors(0, 0);
  Serial.println("ROBOT_FIRMWARE_READY");
}

void loop() {
  // 1. Hardware safety emergency stop check
  float front_dist = read_ultrasonic_cm();
  if (front_dist < EMERGENCY_STOP_CM) {
    set_motors(0, 0); // Hardware override stop
  }

  // 2. Read incoming command packets from Python Vision & RL Brain
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    int comma = line.indexOf(',');
    if (comma > 0) {
      int lp = line.substring(0, comma).toInt();
      int rp = line.substring(comma + 1).toInt();
      
      // If hardware ultrasonic detected an emergency obstacle right ahead, prevent forward drive
      if (front_dist < EMERGENCY_STOP_CM && (lp > 0 || rp > 0)) {
        set_motors(0, 0);
      } else {
        set_motors(lp, rp);
      }
      last_cmd_time = millis();
    }
  }

  // 3. Safety Watchdog: If computer disconnects, stop immediately
  if (millis() - last_cmd_time > WATCHDOG_TIMEOUT_MS) {
    set_motors(0, 0);
  }

  delay(10);
}
