// Uno firmware: the conveyor driven by a NEMA 17 stepper (Creality 42-40) on a CNC shield V3, X axis.
// Replaces firmware/belt_valve (BTS7960 DC motor) since 2026-11-25. Same serial protocol, so controller.py's
// Conveyor and belt.py work unchanged.
//
// Wiring: stepper driver (A4988 / DRV8825) in the shield's X socket, motor on the X header, 12-24 V on the
// shield's power terminal. CNC shield V3 pins: X STEP D2, X DIR D5, all drivers' EN D8 (LOW = on).
// Microstep jumpers under the X driver must match MICROSTEPS (none fitted on the rig = full step). Motor current is set with the driver's
// potentiometer (Vref), not here. The driver is enabled (full set current) only while the belt runs or ramps
// down; once it has ramped to 0 the driver is switched off (EN HIGH): no hum, no heat, the belt freewheels.
//
// Serial 115200 baud. Commands:
//   bN   belt N % (0..100) of MAX_RPM, ended by a newline or any non-digit; b0 ramps down, then the driver goes off
//   ?    status line "belt=N" (controller.find_devices finds the conveyor by "belt=")
// Every command answers one line. Speed changes ramp at ACCEL_RPM_S so the stepper doesn't stall.
// Opening the serial port resets the Uno: belt 0.

const int STEP_PIN = 2;      // PORTD bit 2
const int DIR_PIN = 5;
const int EN_PIN = 8;

const long MICROSTEPS = 1;         // no jumpers = full step (A4988 and DRV8825 pull MS/M pins low).
                                   // A4988: MS1-3 all on = 16. DRV8825: M0-2 all on = 32
const long STEPS_PER_REV = 200;    // 1.8° motor
const long MAX_RPM = 300;          // 100 %; PLACEHOLDER, raise if the motor keeps up at 100 %
const long ACCEL_RPM_S = 300;      // ramp rate, rpm per second
const bool REVERSE = true;         // true since 2026-11-25: false ran the belt the wrong way (operator)

int beltPct = 0;
bool readingBelt = false;
int beltArg = 0;
bool beltArgDigits = false;

float rateNow = 0;       // current step rate, steps/s
float rateTarget = 0;    // commanded step rate, steps/s
unsigned long lastRamp = 0;

ISR(TIMER1_COMPA_vect) {
  PORTD |= _BV(2);
  delayMicroseconds(2);    // A4988 needs >= 1 us, DRV8825 >= 1.9 us
  PORTD &= ~_BV(2);
}

// Set the step timer to `rate` steps/s (0 = no steps). Timer1 CTC, prescaler 8 (2 MHz), min ~31 steps/s.
void applyRate(float rate) {
  if (rate < 31) {
    TIMSK1 &= ~_BV(OCIE1A);
    return;
  }
  unsigned int top = (unsigned int)(2000000.0 / rate) - 1;
  noInterrupts();
  OCR1A = top;
  if (TCNT1 > top) TCNT1 = 0;
  TIMSK1 |= _BV(OCIE1A);
  interrupts();
}

void setBelt(int pct) {
  pct = constrain(pct, 0, 100);
  beltPct = pct;
  rateTarget = (float)MAX_RPM * STEPS_PER_REV * MICROSTEPS / 60.0 * pct / 100.0;
  if (pct > 0) digitalWrite(EN_PIN, LOW);   // driver on before the first step
  Serial.print("belt=");
  Serial.println(beltPct);
}

void status() {
  Serial.print("belt=");
  Serial.println(beltPct);
  Serial.println("bN belt % | ? status");
}

void setup() {
  pinMode(STEP_PIN, OUTPUT);
  pinMode(DIR_PIN, OUTPUT);
  pinMode(EN_PIN, OUTPUT);
  digitalWrite(DIR_PIN, REVERSE ? HIGH : LOW);
  digitalWrite(EN_PIN, HIGH);  // driver off until a belt % > 0
  TCCR1A = 0;
  TCCR1B = _BV(WGM12) | _BV(CS11);   // CTC on OCR1A, prescaler 8
  TIMSK1 = 0;
  Serial.begin(115200);
  lastRamp = millis();
}

void ramp() {
  unsigned long now = millis();
  if (now - lastRamp < 5) return;
  float dt = (now - lastRamp) / 1000.0;
  lastRamp = now;
  float step = (float)ACCEL_RPM_S * STEPS_PER_REV * MICROSTEPS / 60.0 * dt;
  if (rateNow < rateTarget) rateNow = min(rateNow + step, rateTarget);
  else if (rateNow > rateTarget) rateNow = max(rateNow - step, rateTarget);
  else return;
  applyRate(rateNow);
  if (rateNow == 0 && rateTarget == 0) digitalWrite(EN_PIN, HIGH);   // ramped down: driver off
}

void loop() {
  ramp();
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
