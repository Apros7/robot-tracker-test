// Uno firmware: the conveyor only (BTS7960). The pneumatic gripper's valve used to be on D12 here; it is on
// the Jetson's header pin 29 now (valve_gpio.py). D12 is kept driven LOW so an old valve board left on it stays off.
// Replaces the stepper-gripper firmware (backup: firmware/uno_backup_2026-11-13_stepper_belt.hex).
//
// Wiring: BTS7960 RPWM -> D11, LPWM -> GND, R_EN + L_EN + VCC -> 5V, GND -> GND.
//
// Serial 115200 baud. Commands (controller.py's Conveyor, belt.py and the "?" probe use these):
//   bN   belt N % (0..100), ended by a newline or any non-digit; b0 stops
//   ?    status line "belt=N" (controller.find_devices finds the conveyor by "belt=")
// Every command answers one line. Opening the serial port resets the Uno: belt 0.

const int BELT_PWM = 11;   // BTS7960 RPWM; Timer2, set to 31.4 kHz in setup (default ~490 Hz pulsed the motor;
                           // operator 2026-11-17: belt not smooth). The BTS7960 datasheet says up to 25 kHz;
                           // Timer2's next step down is 3.9 kHz (audible). Delete the TCCR2B line to go back.
const int OLD_VALVE = 12;   // unused, held LOW

int beltPct = 0;
bool readingBelt = false;
int beltArg = 0;
bool beltArgDigits = false;

void setBelt(int pct) {
  pct = constrain(pct, 0, 100);
  beltPct = pct;
  analogWrite(BELT_PWM, (long)pct * 255 / 100);
  Serial.print("belt=");
  Serial.println(beltPct);
}

void status() {
  Serial.print("belt=");
  Serial.println(beltPct);
  Serial.println("bN belt % | ? status");
}

void setup() {
  pinMode(OLD_VALVE, OUTPUT);
  digitalWrite(OLD_VALVE, LOW);
  pinMode(BELT_PWM, OUTPUT);
  TCCR2B = (TCCR2B & 0b11111000) | 0x01;   // Timer2 prescaler 1: phase-correct PWM at 16 MHz / 510 = 31.4 kHz
  analogWrite(BELT_PWM, 0);
  Serial.begin(115200);
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (readingBelt) {
      if (c >= '0' && c <= '9') {
        beltArg = min(beltArg * 10 + (c - '0'), 1000);
        beltArgDigits = true;
        continue;
      }
      readingBelt = false;
      if (beltArgDigits) setBelt(beltArg);
      else Serial.println("? bN needs a number");
    }
    switch (c) {
      case 'b': readingBelt = true; beltArg = 0; beltArgDigits = false; break;
      case '?': status(); break;
      case '\n': case '\r': case ' ': break;
      default:
        Serial.print("Unknown command '");
        Serial.print(c);
        Serial.println("'");
    }
  }
}
