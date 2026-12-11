# Stories-Llama2-50K Q4_0 on ESP8266

Run the **49,554-parameter TinyStories Llama 2 model** ([delphi-suite/stories-llama2-50k](https://huggingface.co/delphi-suite/stories-llama2-50k), `llama2.c` architecture) completely offline on a **$2 ESP8266** microcontroller-with **~7.3 KB of free SRAM** to spare and at **~9.5 tokens/sec**.

No external PSRAM, no SD card, and no Python setup needed-`stories50kq4.h` is prebuilt and included in the repository so you can open the sketch in Arduino IDE and flash it right away.

---

## Features
* **Prebuilt & Ready to Flash:** Includes the pre-quantized `stories50kq4.h` header ready for direct compilation in Arduino IDE.
* **Zero-`malloc` Hybrid SRAM + Flash Execution:** Keeps transformer layer weights (`wq, wk, wv, wo, w1, w2, w3`) and a **176-token `int16_t` KV cache** in static SRAM, while streaming the 4,096-token embedding and classifier tables directly from `PROGMEM` using 32-bit aligned Flash reads.
* **Modem-Sleep Heap Boost:** Disables the Wi-Fi radio at boot via `user_interface.h` to reclaim ~20 KB of system DRAM without external Wi-Fi library overhead.
* **Interactive BPE Prompting & Repetition Penalty:** Type any story starter over USB Serial (`115200` baud) to encode it on-device via greedy BPE merging and generate text with a 32-token sliding-window repetition penalty.

---

## Model Specifications
* **Checkpoint:** `delphi-suite/stories-llama2-50k` (49,554 parameters, Apache-2.0)
* **Architecture:** `1` layer, `dim = 6` (`hidden_size = 6`), `intermediate_size = 16`, `3` query heads, `1` KV head (GQA)
* **Vocabulary:** 4,096 byte-level BPE tokens

---

## Hardware & Software Requirements
* **Board:** NodeMCU 1.0 (ESP-12E), Wemos D1 Mini, or any ESP8266 board with at least 1 MB Flash and 80 KB DRAM
* **IDE:** Arduino IDE with the **esp8266** (`esp8266:esp8266`) board package installed

---

## Quick Start

### 1. Open the Sketch
Clone or download this repository and open `stories50kesp8266.ino` in Arduino IDE (`stories50kq4.h` is already in the same folder).

### 2. Configure & Flash to ESP8266
1. Select **Tools → Board → esp8266 → NodeMCU 1.0 (ESP-12E Module)** (or your ESP8266 variant).
2. Set **CPU Frequency** to **160 MHz** and **lwIP Variant** to **v2 Lower Memory**.
3. Click **Upload** (`→`).

### 3. Generate Stories
1. Open **Serial Monitor** at **115200 baud** with **Newline** line endings enabled.
2. Type a prompt and press **Enter**:

```text
ESP8266 stories-llama2-50k Q4_0
Free SRAM: 7288 bytes
Ready! Type a prompt:

> Once upon a time
, happily ever after. The dog named Tim was sad and wanted to help the big bird. "Hi, Mia said it was a time he day, she had fun at her friends and she could not to play in the dog named Tim looked around. The cat.
[Done: 6069 ms | 9.56 tok/s (54 gen)]
```

---

## Repository Structure

```text
stories50kesp8266/
├── stories50kesp8266.ino   # Main Arduino inference engine, BPE tokenizer & repetition penalty
├── stories50kq4.h          # Prebuilt Q4_0 INT4 weights, UQ6.10 scales, FP32 norms & 4096-token vocab
└── README.md             # Documentation and setup guide
```

---

## Memory Map (80 KB DRAM / Flash)

| Component | Location | Format | Size |
| :--- | :--- | :--- | :--- |
| Embedding & Classifier (`embed`, `cls`, `4096 × 6`) | Flash (`PROGMEM`) | `Q4_0` (group-2 + `uint16_t` scales) | ~72 KB |
| BPE Vocabulary (4,096 tokens) | Flash (`PROGMEM`) | `const char* const` | ~38 KB |
| Layer Weights (`wq, wk, wv, wo, w1, w2, w3`) & RMSNorms | Static SRAM | `Q4_0` + `FP32` | ~0.7 KB |
| Logits Buffer (`4096` floats) | Static SRAM | `FP32` | 16 KB |
| Attention Scores (`3 heads × 176 ctx`) | Static SRAM | `FP32` | ~2.1 KB |
| KV Cache (`1 layer × 176 ctx × 2 kv_dim × K,V`) | Static SRAM | `int16_t` (Q5.10) | ~1.4 KB |
| Activation Buffers & Non-OS SDK Overhead | SRAM | `FP32` / `int16_t` | ~52.5 KB |
| **Remaining Free Heap** | **SRAM** | - | **~7.3 KB** |

---

## Credits & References
* Pretrained weights by Delphi Suite ([delphi-suite/stories-llama2-50k](https://huggingface.co/delphi-suite/stories-llama2-50k))
* Inference architecture inspired by Andrej Karpathy ([llama2.c](https://github.com/karpathy/llama2.c))
* Target hardware: Espressif ESP8266EX (Tensilica L106 32-bit RISC @ 160 MHz, 80 KB user DRAM, 4 MB Flash)
