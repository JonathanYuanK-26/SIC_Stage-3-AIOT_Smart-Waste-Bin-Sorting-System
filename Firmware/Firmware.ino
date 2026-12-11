#include <ESP32Servo.h>
#include <math.h>

Servo servoPan;  // Bawah - MG996R (kiri-kanan) -> GPIO 14
Servo servoTilt; // Atas  - MG90S  (atas-bawah) -> GPIO 13

// Pemetaan Pin ESP32 (sudah dicocokkan dengan fisik)
const int PIN_PAN   = 14; // MG996R bawah
const int PIN_TILT  = 13; // MG90S atas
const int PIN_IR    = 32; // Sensor IR MH-B (Active LOW)
const int PIN_RELAY = 26; // Relay Motor DC Konveyor

// Modul relay Active LOW
const bool RELAY_ACTIVE_LOW = true;
const unsigned long DURASI_KONVEYOR_MS = 2500;

// Posisi Default / Siaga Pan-Tilt
const int PAN_DEFAULT  = 100;
const int TILT_DEFAULT = 155;

// Pengaturan kecepatan & jeda sekuensial servo
const int DURASI_PAN_MS = 180;
const int JEDA_TAHAP_MS = 250;
const int JEDA_TUANG_MS = 500;

int posPanSekarang  = PAN_DEFAULT;
int posTiltSekarang = TILT_DEFAULT;

bool konveyorAktif = false;
unsigned long waktuMulaiKonveyor = 0;

void setRelay(bool nyala) {
  if (RELAY_ACTIVE_LOW) {
    digitalWrite(PIN_RELAY, nyala ? LOW : HIGH);
  } else {
    digitalWrite(PIN_RELAY, nyala ? HIGH : LOW);
  }
}

// Skala asli 0-180 persis seperti kode tes yang berjalan normal
int sudutKePulsa(int sudut) {
  sudut = constrain(sudut, 0, 180);
  return map(sudut, 0, 180, 500, 2500);
}

// Gerak Pan halus dengan cosine easing (MG996R di GPIO 14)
void gerakPan(int targetSudut, int durasiMs = DURASI_PAN_MS) {
  targetSudut = constrain(targetSudut, 0, 180);
  if (targetSudut == posPanSekarang) return;

  int pulsaAwal = sudutKePulsa(posPanSekarang);
  int pulsaAkhir = sudutKePulsa(targetSudut);
  int langkah = max(1, durasiMs / 8);

  for (int i = 1; i <= langkah; i++) {
    float rasio = (float)i / (float)langkah;
    float kurva = 0.5 * (1.0 - cos(rasio * PI));
    int pulsaSekarang = pulsaAwal + (int)((pulsaAkhir - pulsaAwal) * kurva);

    servoPan.writeMicroseconds(pulsaSekarang);
    delay(8);
  }

  servoPan.writeMicroseconds(pulsaAkhir);
  posPanSekarang = targetSudut;
}

// Gerak Tilt langsung (MG90S di GPIO 13)
void gerakTilt(int targetSudut) {
  targetSudut = constrain(targetSudut, 90, 155);
  servoTilt.write(targetSudut);
  posTiltSekarang = targetSudut;
}

// ================= SIKLUS BUANG SEKUENSIAL =================
void siklusBuang(int sudutPanTarget) {
  if (konveyorAktif) {
    setRelay(false);
    konveyorAktif = false;
    Serial.println("-> Konveyor berhenti sementara untuk proses buang.");
  }

  // 1. Arahkan Pan ke wadah tujuan
  gerakPan(sudutPanTarget);
  delay(JEDA_TAHAP_MS);

  // 2. Turunkan Tilt ke 90° untuk menumpahkan
  gerakTilt(90);
  delay(JEDA_TUANG_MS);

  // 3. Kembalikan Tilt ke posisi default (155°)
  gerakTilt(TILT_DEFAULT);
  delay(JEDA_TAHAP_MS);

  // 4. Kembalikan Pan ke posisi default (100°)
  gerakPan(PAN_DEFAULT);
  delay(JEDA_TAHAP_MS);

  Serial.println("-> Selesai! Kembali ke posisi siaga (Pan 100, Tilt 155).\n");
  Serial.println("DONE");
}
// ===========================================================

void setup() {
  Serial.begin(115200);

  pinMode(PIN_RELAY, OUTPUT);
  setRelay(false);

  pinMode(PIN_IR, INPUT);

  // Attach masing-masing servo lalu langsung kunci ke posisi default
  servoPan.setPeriodHertz(50);
  servoPan.attach(PIN_PAN, 500, 2500);
  servoPan.writeMicroseconds(sudutKePulsa(PAN_DEFAULT));

  servoTilt.setPeriodHertz(50);
  servoTilt.attach(PIN_TILT, 500, 2500);
  servoTilt.write(TILT_DEFAULT);

  delay(500);
  Serial.println("\n=== SISTEM KONVEYOR & PEMILAH SAMPAH SIAP ===");
  Serial.println("Pan (MG996R): GPIO 14 | Tilt (MG90S): GPIO 13");
  Serial.println("Ketik angka di Serial Monitor untuk buang:");
  Serial.println("[1] Sampah Organik    (Pan 16)");
  Serial.println("[2] Sampah Anorganik  (Pan 100)");
  Serial.println("[3] Sampah Elektronik (Pan 180 / Max)");
}

void loop() {
  // 1. LOGIKA SENSOR IR & KONVEYOR
  if (digitalRead(PIN_IR) == LOW) {
    if (!konveyorAktif) {
      Serial.println("[IR] Objek terdeteksi -> Relay NYALA (2.5 detik)...");
      setRelay(true);
      konveyorAktif = true;
    }
    waktuMulaiKonveyor = millis();
  }

  if (konveyorAktif && (millis() - waktuMulaiKonveyor >= DURASI_KONVEYOR_MS)) {
    setRelay(false);
    konveyorAktif = false;
    Serial.println("[KONVEYOR] 2.5 detik selesai -> Relay MATI.\n");
    Serial.println("SCAN");
  }

  // 2. LOGIKA PERINTAH SORTING VIA SERIAL
  if (Serial.available() > 0) {
    char perintah = Serial.read();

    switch (perintah) {
      case '1':
        Serial.println("[1] Membuang Sampah Organik...");
        siklusBuang(16);
        break;

      case '2':
        Serial.println("[2] Membuang Sampah Anorganik...");
        siklusBuang(100);
        break;

      case '3':
        Serial.println("[3] Membuang Sampah Elektronik...");
        siklusBuang(180); // Nilai efektif dari 195 pada skala 0-180 (2500 us)
        break;

      case '\n':
      case '\r':
        break;

      default:
        Serial.print("Perintah tidak dikenal: ");
        Serial.println(perintah);
        break;
    }

    while (Serial.available() > 0) {
      Serial.read();
    }
  }
}