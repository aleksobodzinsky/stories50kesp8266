// stories-llama2-50k on ESP8266

#include <Arduino.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include "stories50kq4.h"

extern "C" {
#include "user_interface.h"
}

#define MAX_CTX 176
#define TEMPERATURE 0.45f
#define Q_GROUP_SIZE 2
#define REP_PENALTY 1.18f
#define REP_WINDOW 32

float x[DIM], xb[DIM], xb2[DIM], hb[HIDDEN_DIM], hb2[HIDDEN_DIM], q[DIM];
int16_t in_q16[HIDDEN_DIM > DIM ? HIDDEN_DIM : DIM];
int16_t k_cache[N_LAYERS][MAX_CTX][(DIM * N_KV_HEADS) / N_HEADS];
int16_t v_cache[N_LAYERS][MAX_CTX][(DIM * N_KV_HEADS) / N_HEADS];
float att[N_HEADS][MAX_CTX];
float logits[VOCAB_SIZE];

// Static buffers in RAM
uint8_t w_wq[sizeof(W_WQ)];
uint16_t s_wq[sizeof(S_WQ) / sizeof(uint16_t)];
uint8_t w_wk[sizeof(W_WK)];
uint16_t s_wk[sizeof(S_WK) / sizeof(uint16_t)];
uint8_t w_wv[sizeof(W_WV)];
uint16_t s_wv[sizeof(S_WV) / sizeof(uint16_t)];
uint8_t w_wo[sizeof(W_WO)];
uint16_t s_wo[sizeof(S_WO) / sizeof(uint16_t)];
uint8_t w_w1[sizeof(W_W1)];
uint16_t s_w1[sizeof(S_W1) / sizeof(uint16_t)];
uint8_t w_w2[sizeof(W_W2)];
uint16_t s_w2[sizeof(S_W2) / sizeof(uint16_t)];
uint8_t w_w3[sizeof(W_W3)];
uint16_t s_w3[sizeof(S_W3) / sizeof(uint16_t)];

float f_rms_att[sizeof(F_RMS_ATT) / sizeof(float)];
float f_rms_ffn[sizeof(F_RMS_FFN) / sizeof(float)];
float f_rms_final[sizeof(F_RMS_FINAL) / sizeof(float)];

inline uint8_t read_pgm_byte_fast(const uint8_t* base, uint32_t offset) {
  uint32_t addr = (uint32_t)base + offset;
  uint32_t word = *(const uint32_t*)(addr & ~3U);
  return (uint8_t)(word >> ((addr & 3U) << 3));
}

inline uint16_t read_pgm_u16_fast(const uint16_t* base, uint32_t index) {
  uint32_t addr = (uint32_t)base + (index << 1);
  uint32_t word = *(const uint32_t*)(addr & ~3U);
  return (uint16_t)(word >> ((addr & 3U) << 3));
}

inline int8_t get_nibble(const uint8_t* arr, int idx) {
  uint8_t byte_val = arr[idx >> 1];
  uint8_t nib = (idx & 1) ? (byte_val >> 4) : (byte_val & 0x0F);
  return (int8_t)nib - 7;
}

void rmsnorm(float* o, const float* in, const float* weight, int size) {
  float ss = 0.0f;
  for (int j = 0; j < size; j++) ss += in[j] * in[j];
  ss = 1.0f / sqrtf(ss / size + 1e-5f);
  for (int j = 0; j < size; j++) o[j] = weight[j] * (ss * in[j]);
}

void softmax(float* arr, int size) {
  float max_val = arr[0];
  for (int i = 1; i < size; i++)
    if (arr[i] > max_val) max_val = arr[i];
  float sum = 0.0f;
  for (int i = 0; i < size; i++) {
    arr[i] = expf(arr[i] - max_val);
    sum += arr[i];
  }
  float inv_sum = 1.0f / sum;
  for (int i = 0; i < size; i++) arr[i] *= inv_sum;
}

// Matmul for weights
void matmul_q4_sram(float* out, const float* in, const uint8_t* w_arr, const uint16_t* s_arr, int offset, int n, int d) {
  float max_abs = 0.0f;
  for (int j = 0; j < n; j++) {
    float a = fabsf(in[j]);
    if (a > max_abs) max_abs = a;
  }
  if (max_abs == 0.0f) {
    memset(out, 0, d * sizeof(float));
    return;
  }
  float in_scale = max_abs / 32767.0f;
  float inv_in_scale = 32767.0f / max_abs;
  for (int j = 0; j < n; j++) in_q16[j] = (int16_t)roundf(in[j] * inv_in_scale);

  for (int i = 0; i < d; i++) {
    float val = 0.0f;
    int row_idx = offset + i * n;
    for (int g = 0; g < n; g += Q_GROUP_SIZE) {
      int base = row_idx + g;
      uint8_t packed = w_arr[base >> 1];
      int32_t acc = ((int32_t)(packed & 0x0F) - 7) * (int32_t)in_q16[g]
                    + ((int32_t)(packed >> 4) - 7) * (int32_t)in_q16[g + 1];
      float scale = (float)s_arr[base / Q_GROUP_SIZE] / 1024.0f;
      val += (float)acc * scale;
    }
    out[i] = val * in_scale;
  }
}

// Fast matmul
void matmul_q4_progmem(float* out, const float* in, const uint8_t* w_pgm, const uint16_t* s_pgm, int n, int d) {
  float max_abs = 0.0f;
  for (int j = 0; j < n; j++) {
    float a = fabsf(in[j]);
    if (a > max_abs) max_abs = a;
  }
  if (max_abs == 0.0f) {
    memset(out, 0, d * sizeof(float));
    return;
  }
  float in_scale = max_abs / 32767.0f;
  float inv_in_scale = 32767.0f / max_abs;
  for (int j = 0; j < n; j++) in_q16[j] = (int16_t)roundf(in[j] * inv_in_scale);

  for (int i = 0; i < d; i++) {
    float val = 0.0f;
    int row_idx = i * n;
    uint32_t w_byte_off = row_idx >> 1;
    uint32_t s_idx_off = row_idx / Q_GROUP_SIZE;

    for (int g = 0; g < n; g += Q_GROUP_SIZE) {
      uint8_t packed = read_pgm_byte_fast(w_pgm, w_byte_off + (g >> 1));
      int32_t acc = ((int32_t)(packed & 0x0F) - 7) * (int32_t)in_q16[g]
                    + ((int32_t)(packed >> 4) - 7) * (int32_t)in_q16[g + 1];
      float scale = (float)read_pgm_u16_fast(s_pgm, s_idx_off + (g / Q_GROUP_SIZE)) / 1024.0f;
      val += (float)acc * scale;
    }
    out[i] = val * in_scale;
    if ((i & 0x1FF) == 0) yield();
  }
}

void load_embedding_progmem(float* out, int token) {
  int row_idx = token * DIM;
  uint32_t w_byte_off = row_idx >> 1;
  uint32_t s_idx_off = row_idx / Q_GROUP_SIZE;

  for (int i = 0; i < DIM; i++) {
    uint8_t byte_val = read_pgm_byte_fast(W_TOKEN_EMBEDDING, w_byte_off + (i >> 1));
    uint8_t nib = (i & 1) ? (byte_val >> 4) : (byte_val & 0x0F);
    float scale = (float)read_pgm_u16_fast(S_TOKEN_EMBEDDING, s_idx_off + (i / Q_GROUP_SIZE)) / 1024.0f;
    out[i] = (float)((int8_t)nib - 7) * scale;
  }
}

float* forward(int token, int pos) {
  int kv_dim = (DIM * N_KV_HEADS) / N_HEADS;
  int kv_mul = N_HEADS / N_KV_HEADS;
  int head_size = DIM / N_HEADS;
  float inv_sqrt_head = 1.0f / sqrtf((float)head_size);

  load_embedding_progmem(x, token);
  float k[DIM], v[DIM];

  for (int l = 0; l < N_LAYERS; l++) {
    rmsnorm(xb, x, f_rms_att + l * DIM, DIM);
    matmul_q4_sram(q, xb, w_wq, s_wq, l * DIM * DIM, DIM, DIM);
    matmul_q4_sram(k, xb, w_wk, s_wk, l * DIM * kv_dim, DIM, kv_dim);
    matmul_q4_sram(v, xb, w_wv, s_wv, l * DIM * kv_dim, DIM, kv_dim);

    for (int i = 0; i < DIM; i += 2) {
      int head_dim = i % head_size;
      float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
      float val = pos * freq;
      float fcr = cosf(val), fci = sinf(val);
      int rotn = i < kv_dim ? 2 : 1;
      for (int vec = 0; vec < rotn; vec++) {
        float* target = (vec == 0) ? q : k;
        float v0 = target[i], v1 = target[i + 1];
        target[i] = v0 * fcr - v1 * fci;
        target[i + 1] = v0 * fci + v1 * fcr;
      }
    }

    int16_t* k_i16 = k_cache[l][pos];
    int16_t* v_i16 = v_cache[l][pos];
    for (int i = 0; i < kv_dim; i++) {
      k_i16[i] = (int16_t)(k[i] * 1024.0f);
      v_i16[i] = (int16_t)(v[i] * 1024.0f);
    }

    for (int h = 0; h < N_HEADS; h++) {
      float* q_h = q + h * head_size;
      int16_t q_i16[head_size];
      for (int i = 0; i < head_size; i++) q_i16[i] = (int16_t)(q_h[i] * 1024.0f);
      float* att_h = att[h];
      float qk_scale = (1.0f / (1024.0f * 1024.0f)) * inv_sqrt_head;
      for (int t = 0; t <= pos; t++) {
        int16_t* k_t = k_cache[l][t] + (h / kv_mul) * head_size;
        int32_t score = 0;
        for (int i = 0; i < head_size; i++) score += (int32_t)q_i16[i] * (int32_t)k_t[i];
        att_h[t] = (float)score * qk_scale;
      }
      softmax(att_h, pos + 1);
      float* xb_h = xb + h * head_size;
      memset(xb_h, 0, head_size * sizeof(float));
      for (int t = 0; t <= pos; t++) {
        int16_t* v_t = v_cache[l][t] + (h / kv_mul) * head_size;
        float a = att_h[t] * (1.0f / 1024.0f);
        for (int i = 0; i < head_size; i++) xb_h[i] += a * (float)v_t[i];
      }
    }

    matmul_q4_sram(xb2, xb, w_wo, s_wo, l * DIM * DIM, DIM, DIM);
    for (int i = 0; i < DIM; i++) x[i] += xb2[i];

    rmsnorm(xb, x, f_rms_ffn + l * DIM, DIM);
    matmul_q4_sram(hb, xb, w_w1, s_w1, l * HIDDEN_DIM * DIM, DIM, HIDDEN_DIM);
    matmul_q4_sram(hb2, xb, w_w3, s_w3, l * HIDDEN_DIM * DIM, DIM, HIDDEN_DIM);
    for (int i = 0; i < HIDDEN_DIM; i++) {
      float val = hb[i];
      val *= (1.0f / (1.0f + expf(-val)));
      hb[i] = val * hb2[i];
    }
    matmul_q4_sram(xb, hb, w_w2, s_w2, l * DIM * HIDDEN_DIM, HIDDEN_DIM, DIM);
    for (int i = 0; i < DIM; i++) x[i] += xb[i];
    yield();
  }
  rmsnorm(x, x, f_rms_final, DIM);
  matmul_q4_progmem(logits, x, W_CLS, S_CLS, DIM, VOCAB_SIZE);
  return logits;
}

int str_lookup(const char* str) {
  char buf[64];
  for (int i = 0; i < VOCAB_SIZE; i++) {
    strcpy_P(buf, (PGM_P)pgm_read_ptr(&VOCAB[i]));
    if (strcmp(str, buf) == 0) return i;
  }
  return -1;
}

int encode_prompt(const char* text, int* tokens, int max_tokens) {
  int n_tokens = 0;
  tokens[n_tokens++] = 1;  // BOS token

  char str_buf[64];

// Convert input characters into initial tokens (mapping ' ' -> "Ġ" and '\n' -> "Ċ")
  for (const char* c = text; *c != '\0' && n_tokens < max_tokens; c++) {
    if (*c == ' ') {
      str_buf[0] = '\xC4';
      str_buf[1] = '\xA0';
      str_buf[2] = '\0';  // UTF-8 'Ġ'
    } else if (*c == '\n') {
      str_buf[0] = '\xC4';
      str_buf[1] = '\x8A';
      str_buf[2] = '\0';  // UTF-8 'Ċ'
    } else {
      str_buf[0] = *c;
      str_buf[1] = '\0';
    }
    int id = str_lookup(str_buf);
    if (id != -1) {
      tokens[n_tokens++] = id;
    }
  }

  // Greedy BPE merge loop: repeatedly merge the adjacent pair with the lowest vocab ID
  char pair_buf[64];
  char tok_a[32];
  char tok_b[32];

  while (n_tokens >= 3) {
    int best_id = VOCAB_SIZE;
    int best_idx = -1;

    for (int i = 1; i < n_tokens - 1; i++) {
      strcpy_P(tok_a, (PGM_P)pgm_read_ptr(&VOCAB[tokens[i]]));
      strcpy_P(tok_b, (PGM_P)pgm_read_ptr(&VOCAB[tokens[i + 1]]));

      if (strlen(tok_a) + strlen(tok_b) < sizeof(pair_buf)) {
        strcpy(pair_buf, tok_a);
        strcat(pair_buf, tok_b);

        int id = str_lookup(pair_buf);
        if (id != -1 && id < best_id) {
          best_id = id;
          best_idx = i;
        }
      }
    }
    if (best_idx == -1) break;
    tokens[best_idx] = best_id;
    for (int i = best_idx + 1; i < n_tokens - 1; i++) {
      tokens[i] = tokens[i + 1];
    }
    n_tokens--;
    yield();
  }
  return n_tokens;
}
void apply_repetition_penalty(float* logits_arr, const int16_t* recent, int count) {
  for (int i = 0; i < count; i++) {
    int tok = recent[i];
    if (tok <= 2 || tok >= VOCAB_SIZE) continue;
    if (logits_arr[tok] > 0.0f) logits_arr[tok] /= REP_PENALTY;
    else logits_arr[tok] *= REP_PENALTY;
  }
}
int sample_temp(float* p, int n, float temp) {
  if (temp <= 0.0f) {
    int max_i = 0;
    for (int i = 1; i < n; i++)
      if (p[i] > p[max_i]) max_i = i;
    return max_i;
  }
  for (int i = 0; i < n; i++) p[i] /= temp;
  softmax(p, n);
  float r = (float)random(0, 1000000) / 1000000.0f;
  float cdf = 0.0f;
  for (int i = 0; i < n; i++) {
    cdf += p[i];
    if (r < cdf) return i;
  }
  return n - 1;
}
void setup() {
  Serial.begin(115200);
  delay(1000);
  randomSeed(analogRead(A0));
  wifi_set_opmode(NULL_MODE);
  wifi_fpm_set_sleep_type(MODEM_SLEEP_T);
  wifi_fpm_open();
  wifi_fpm_do_sleep(0xFFFFFFF);
  delay(1);
  Serial.println("\nESP8266 stories-llama2-50k Q4_0");
  memcpy_P(w_wq, W_WQ, sizeof(W_WQ));
  memcpy_P(s_wq, S_WQ, sizeof(S_WQ));
  memcpy_P(w_wk, W_WK, sizeof(W_WK));
  memcpy_P(s_wk, S_WK, sizeof(S_WK));
  memcpy_P(w_wv, W_WV, sizeof(W_WV));
  memcpy_P(s_wv, S_WV, sizeof(S_WV));
  memcpy_P(w_wo, W_WO, sizeof(W_WO));
  memcpy_P(s_wo, S_WO, sizeof(S_WO));
  memcpy_P(w_w1, W_W1, sizeof(W_W1));
  memcpy_P(s_w1, S_W1, sizeof(S_W1));
  memcpy_P(w_w2, W_W2, sizeof(W_W2));
  memcpy_P(s_w2, S_W2, sizeof(S_W2));
  memcpy_P(w_w3, W_W3, sizeof(W_W3));
  memcpy_P(s_w3, S_W3, sizeof(S_W3));
  memcpy_P(f_rms_att, F_RMS_ATT, sizeof(F_RMS_ATT));
  memcpy_P(f_rms_ffn, F_RMS_FFN, sizeof(F_RMS_FFN));
  memcpy_P(f_rms_final, F_RMS_FINAL, sizeof(F_RMS_FINAL));
  Serial.printf("Free SRAM: %d bytes\n", ESP.getFreeHeap());
  Serial.println("Ready! Type a prompt:");
}
void loop() {
  Serial.print("\n> ");
  while (!Serial.available()) delay(10);
  String input = Serial.readStringUntil('\n');
  input.trim();
  Serial.println(input);
  int prompt_tokens[MAX_CTX];
  int num_prompt = encode_prompt(input.c_str(), prompt_tokens, MAX_CTX);
  int token = prompt_tokens[0];
  int generated_tokens = 0;
  int16_t recent_tokens[REP_WINDOW];
  int recent_count = 0;
  uint32_t t0 = millis();
  for (int pos = 0; pos < MAX_CTX; pos++) {
    float* out_logits = forward(token, pos);
    int next;
    if (pos < num_prompt - 1) {
      next = prompt_tokens[pos + 1];
    } else {
      apply_repetition_penalty(out_logits, recent_tokens, recent_count);
      next = sample_temp(out_logits, VOCAB_SIZE, TEMPERATURE);
      if (next <= 2) break;
      if (recent_count < REP_WINDOW) {
        recent_tokens[recent_count++] = (int16_t)next;
      } else {
        memmove(recent_tokens, recent_tokens + 1, (REP_WINDOW - 1) * sizeof(int16_t));
        recent_tokens[REP_WINDOW - 1] = (int16_t)next;
      }
      char buf[64];
      strcpy_P(buf, (PGM_P)pgm_read_ptr(&VOCAB[next]));
      String tok = String(buf);
      tok.replace("\xC4\xA0", " ");
      tok.replace("\xC4\x8A", "\n");
      Serial.print(tok);
      generated_tokens++;
      yield();
    }
    token = next;
  }
  uint32_t dt = millis() - t0;
  int total_steps = num_prompt + generated_tokens - 1;
  float tok_per_sec = (dt > 0) ? (total_steps * 1000.0f / (float)dt) : 0.0f;
  Serial.printf("\n[Done: %d ms | %.2f tok/s (%d gen)]\n", dt, tok_per_sec, generated_tokens);
}