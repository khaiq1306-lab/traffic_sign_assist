// Firmware ESP32-CAM (board: AI Thinker ESP32-CAM) — CHỈ stream MJPEG qua WiFi,
// không chạy nhận diện, không thêm tính năng khác.
// Thư viện cần cài: không cần thêm (WebServer, WiFi, esp_camera của sẵn trong ESP32 core).
// Nạp bằng đế MB/FTDI, chọn board "AI Thinker ESP32-CAM", GPIO0 nối GND khi nạp.

#include "esp_camera.h"
#include <WiFi.h>
#include "WebServer.h"

// ---- cấu hình ----
#define WIFI_SSID      "TEN_WIFI"
#define WIFI_PASSWORD  "MAT_KHAU"
#define FRAME_SIZE     FRAMESIZE_VGA   // đổi SVGA/XGA nếu cần nét hơn (đổi cả ở laptop nếu cần)
#define JPEG_QUALITY   12             // thấp hơn = nét hơn, nhưng nặng hơn (10-63)
#define FRAME_RATE_LIMIT_MS 100       // tối thiểu 100 ms giữa 2 khung
#define HTTP_PORT      81

WebServer server(HTTP_PORT);

static void startCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0 = 11; config.pin_d1 = 9;  config.pin_d2 = 8;  config.pin_d3 = 10;
  config.pin_d4 = 12; config.pin_d5 = 18; config.pin_d6 = 17; config.pin_d7 = 16;
  config.pin_xclk = 0;  config.pin_pclk = 13; config.pin_vsync = 5; config.pin_href = 7;
  config.pin_sccb_sda = 26; config.pin_sccb_scl = 27;
  config.pin_pwdn = 32; config.pin_reset = -1;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAME_SIZE;
  config.jpeg_quality = JPEG_QUALITY;
  config.fb_count = 1;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed: 0x%x — khởi động lại sau 5s\n", err);
    delay(5000);
    ESP.restart();
  }
}

static void streamHandler() {
  WiFiClient client = server.client();
  String header = "HTTP/1.1 200 OK\r\n"
                  "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";
  client.write(header.c_str());
  unsigned long lastFrame = 0;
  while (client.connected()) {
    unsigned long now = millis();
    if (now - lastFrame < FRAME_RATE_LIMIT_MS) { delay(5); continue; }
    lastFrame = now;
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) continue;
    client.write("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ");
    client.write(String(fb->len).c_str());
    client.write("\r\n\r\n");
    client.write((const char *)fb->buf, fb->len);
    client.write("\r\n");
    esp_camera_fb_return(fb);
  }
}

void setup() {
  Serial.begin(115200);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  // tự kết nối lại WiFi khi rớt: thử lại trong 20s, nếu không được thì restart
  int tries = 0;
  while (WiFi.status() != WL_CONNECTED && tries < 40) { delay(500); tries++; }
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi fail — restart sau 5s");
    delay(5000);
    ESP.restart();
  }
  Serial.print("Stream tai: http://");
  Serial.print(WiFi.localIP());
  Serial.println(":81/stream");
  startCamera();
  server.on("/stream", streamHandler);
  server.begin();
}

void loop() {
  server.handleClient();
  if (WiFi.status() != WL_CONNECTED) {  // rớt WiFi -> tự kết nối lại
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  }
}
