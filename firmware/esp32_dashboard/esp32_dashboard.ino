// Firmware bảng đồng hồ ESP32 DevKit — đọc chiết áp (giả lập tốc độ xe), nói chuyện
// Serial JSON với laptop, điều khiển LED/còi/OLED theo mức cảnh báo 0-3.
//
// Sơ đồ nối chân (board ESP32 DevKit):
//   chiết áp: giữa ra GPIO34 (ADC), 2 đầu còn lại 3.3V và GND
//   LED xanh GPIO25, LED vàng GPIO26, LED đỏ GPIO27 (qua điện trở 220 Ohm xuống GND)
//   còi buzzer GPIO14 (+ của còi), - xuống GND
//   OLED SSD1306 0.96" I2C: SDA=GPIO21, SCL=GPIO22, VCC 3.3V, GND
//
// Thư viện cần cài trong Arduino IDE: Adafruit SSD1306, Adafruit GFX, ArduinoJson (v6+).

#include <ArduinoJson.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// ---- chân ----
#define PIN_POT      34   // chiết áp (ADC)
#define PIN_LED_OK   25   // xanh  - mức 0
#define PIN_LED_WARN 26   // vàng  - mức 1
#define PIN_LED_BAD  27   // đỏ    - mức 2/3
#define PIN_BUZZER   14
#define OLED_SDA     21
#define OLED_SCL     22
#define OLED_ADDR    0x3C
#define OLED_W 128
#define OLED_H 64

#define SPEED_MIN_KMH 0
#define SPEED_MAX_KMH 120
#define SEND_PERIOD_MS 100    // gửi tốc độ mỗi 100 ms (~10 lần/giây)
#define LINK_TIMEOUT_MS 2000  // quá 2s không nhận alert -> hiện NO LINK

Adafruit_SSD1306 display(OLED_W, OLED_H, &Wire, -1);

float emaSpeed = 0;          // bộ lọc EMA cho ADC
unsigned long lastSend = 0;
unsigned long lastAlertMs = 0;
int curLevel = 0;
int curLimit = -1;           // -1 = không có giới hạn
float curSpeed = 0;
bool haveAlert = false;

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED_OK, OUTPUT);
  pinMode(PIN_LED_WARN, OUTPUT);
  pinMode(PIN_LED_BAD, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  analogReadResolution(12);   // 0-4095
  Wire.begin(OLED_SDA, OLED_SCL);
  if (!display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR)) {
    // OLED lỗi: vẫn chạy tiếp, chỉ không hiển thị
  }
  display.clearDisplay();
  display.display();
  // KHÔNG in debug ra Serial ở loop (làm hỏng giao thức JSON-lines)
}

static int potToKmh(int raw) {
  float kmh = (float)raw / 4095.0f * (SPEED_MAX_KMH - SPEED_MIN_KMH) + SPEED_MIN_KMH;
  return (int)kmh;
}

static void sendSpeed(float kmh) {
  StaticJsonDocument<96> doc;
  doc["type"] = "speed";
  doc["ts"] = millis();       // millis của ESP32 (ms) — laptop tự quy đổi sang giây
  doc["kmh"] = round(kmh * 10) / 10.0;
  serializeJson(doc, Serial);
  Serial.println();
}

static void readAlerts() {
  while (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.length() == 0) continue;
    StaticJsonDocument<160> doc;
    if (deserializeJson(doc, line)) continue;  // dòng hỏng: bỏ qua
    if (doc["type"] != "alert") continue;
    curLevel = doc["level"] | 0;
    if (doc["limit"].isNull()) curLimit = -1;
    else curLimit = doc["limit"].as<int>();
    curSpeed = doc["speed"] | 0.0;
    lastAlertMs = millis();
    haveAlert = true;
  }
}

static void driveOutputs(unsigned long now) {
  bool noLink = haveAlert && (now - lastAlertMs > LINK_TIMEOUT_MS);
  digitalWrite(PIN_LED_OK,   (!noLink && curLevel == 0) ? HIGH : LOW);
  digitalWrite(PIN_LED_WARN, (!noLink && curLevel == 1) ? HIGH : LOW);
  bool redOn = !noLink && (curLevel == 2 || (curLevel == 3 && (now / 250) % 2 == 0));
  digitalWrite(PIN_LED_BAD, redOn ? HIGH : LOW);   // mức 3: đỏ nhấp nháy 2 Hz
  bool buzzerOn = !noLink && curLevel == 3 && (now / 500) % 2 == 0;  // mức 3: còi ngắt quãng
  digitalWrite(PIN_BUZZER, buzzerOn ? HIGH : LOW);

  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 0);
  if (noLink) {
    display.println("NO LINK");
  } else {
    display.print("Gioi han: ");
    display.println(curLimit < 0 ? "--" : String(curLimit) + " km/h");
    display.print("Toc do:   ");
    display.println(String(curSpeed, 1) + " km/h");
    display.print("Muc canh bao: ");
    display.println(curLevel);
  }
  display.display();
}

void loop() {
  unsigned long now = millis();   // không dùng delay() chặn
  readAlerts();
  int raw = analogRead(PIN_POT);
  float kmh = potToKmh(raw);
  emaSpeed = (emaSpeed == 0) ? kmh : 0.7f * emaSpeed + 0.3f * kmh;  // lọc nhiễu EMA
  if (now - lastSend >= SEND_PERIOD_MS) {
    lastSend = now;
    sendSpeed(emaSpeed);
  }
  driveOutputs(now);
}
