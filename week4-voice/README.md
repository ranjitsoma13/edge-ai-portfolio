# Week 4: Offline voice assistant on the Jetson, sharing the GPU with the detector

"Hey Jarvis, what do you see?" The Jetson answers out loud, from its own camera, with no network connection. A wake word, speech to text, a small language model that calls tools, and text to speech all run on the same 8 GB board as the week 1–3 detector. The tools read the detector's live MQTT data (weeks 2 and 3), so answers about the scene, the board's temperature or an update in progress come from measurements, not from the model's imagination.

**Goal:** a voice interface that answers in under about two seconds, fits next to the detector in 8 GB, doesn't slow the detector down, and doesn't make things up about the device.

```
mic (C510 webcam, 16 kHz)
  -> openWakeWord "hey jarvis" + a verifier trained on my voice   CPU, 0.2x real time
  -> Silero VAD: end of the question after 1 s of silence          CPU
  -> whisper.cpp small.en                                           GPU, ~0.45 s
  -> llama.cpp Gemma 4 E2B (Q4_K_M), tool calls -> detector data    GPU, first sentence ~1 s
  -> Piper (lessac, medium), sentence by sentence                   CPU, 0.18x real time
  -> monitor speaker over HDMI
```

## Results

> Jetson Orin Nano 8 GB at 25W, JetPack 7.2. The week 3 detector (release 13) runs on the camera throughout, at the camera's 15 FPS, with the week 2 monitoring stack. Microphone: the Logitech C510 webcam's built-in mic. Speaker: an ASUS VE247 monitor over HDMI. "Over the air" means audio played through that speaker and recorded by that mic, in an ordinary room.

### End to end, live

A five-minute conversation (24 turns), after the memory fixes in note 1:

| Stage | Median |
|---|---|
| Speech to text (small.en, GPU) | 442 ms |
| LLM time to first token | 0.20 s |
| First sentence spoken (Piper) | 409 ms |
| **End of question → first audio** | **1.64 s** (p90 2.26 s) |

"End of question" is when the voice-activity detector decides you've stopped, which takes a set silence (700 ms in this session, now 1,000 ms; note 6). So the wait you hear is that silence plus about 1.6 s. Replies start before the LLM has finished: each sentence is spoken as soon as it's complete.

### Choosing the language model

Each model answered the same 30 questions 2–3 times, against fixed fake detector data so every model sees the same facts. 22 questions need a tool (scene, device status, time) and 8 don't (general knowledge, small talk, weather). *Tool choice* = called the right tool, or none when none was needed. *Grounded* = the reply contains the fact from the tool data. Memory = drop in available RAM when the server loads.

| Model (Q4_K_M) | Tool choice | Grounded | First sentence | Decode | Memory |
|---|---|---|---|---|---|
| LFM2.5 1.2B | 68% | 65% | 0.57 s | 66 tok/s | 0.7 GB |
| Qwen3.5 2B | 92% | 97% | 1.06 s | 40 tok/s | 1.5 GB |
| **Gemma 4 E2B** | **97%** | **100%** | **0.92 s** | 28 tok/s | 2.9 GB |
| Qwen3.5 4B | 100% | 100% | 2.10 s | 18 tok/s | 2.9 GB |

Single questions didn't separate Qwen 2B and Gemma enough to justify Gemma's extra 1.4 GB. A **multi-turn test** did (three short conversations, each repeated: small talk after a tool answer, correcting the detector, "and the fan?" follow-ups). Qwen 2B passed 6 of 9 turns. It called a tool on "Okay, that's great", repeated "cell phone" after being told the object was an oscilloscope, and a longer prompt made it claim "I don't have a voice". Gemma passed 27 of 27, and **81 of 81** on the final prompt. Gemma it is, and the memory cost is handled in note 1.

**The final prompt** on the 30 questions plus 6 general-knowledge questions added after a live session (note 4): tool choice **100%**, grounded **94.4%**, speakable (no lists, markdown or emoji) **100%**, first sentence **944 ms** (median; 1,086 ms when a tool is called, 492 ms when not).

### Speech to text

300 LibriSpeech test-clean utterances (35 minutes), as the original files and over the air, with the detector running:

| Model | WER, files | WER, over the air | Median latency (clips ≤ 5 s) | Real-time factor |
|---|---|---|---|---|
| base.en | 4.19% | 6.48% | 248 ms | 0.05 |
| **small.en** (used) | 3.09% | **4.33%** | **428 ms** | 0.09 |
| large-v3-turbo (q5_0) | 2.03% | 2.48% | 866 ms | 0.12 |
| Parakeet TDT 0.6B v3 | 2.04% | 2.55% | batch only | 0.02 (batch); 17 s to load |

small.en is the latency/accuracy middle: half of large-v3-turbo's latency, for 1.9 points more WER over the air. Before the HDMI fix (note 2), the over-the-air WER was 13.3%, 10.9% and 8.6%: the speaker was eating the start of every clip.

### Sharing the GPU with the detector

Each phase ran for a minute with the detector on the camera: the LLM generating continuously, Whisper transcribing 5 s clips continuously, then both at once.

| Phase | Detector FPS (min) | Detector inference, median | GPU load | Power | LLM decode | 5 s clip transcribed in |
|---|---|---|---|---|---|---|
| Idle | 15.0 (14.8) | 16.7 ms | 24% | 4.6 W | – | – |
| LLM | 15.0 (14.9) | 10.8 ms | 93% | 14.8 W | 24.6 tok/s (27.2 without detector) | – |
| Whisper | 15.0 (14.9) | 9.8 ms | 81% | 12.2 W | – | 536 ms (496 without) |
| Both | 15.0 (14.8) | 16.7 ms | 99% | 14.0 W | 13.1 tok/s | 1,084 ms |

**The detector never dropped a frame**, and its inference got *faster* under load: the GPU clocks up when the LLM or Whisper keeps it busy, and the detector at 15 FPS alone doesn't (note 7). The voice side pays about 10% for sharing. In real use the LLM and Whisper never run at the same time (one listens, then the other answers), so the "both" row is a worst case.

### Wake word

openWakeWord's stock "hey jarvis" model, scored with the assistant's own rule (two 80 ms chunks in a row above the threshold), compared with the same model plus a verifier trained on my voice (note 3). Positives: two continuous recordings of me saying "Hey Jarvis" on screen prompts, 20 times at about 1 m and 20 at about 3 m. The verifier never saw these recordings in training.

| Threshold 0.5 | Stock model | With verifier |
|---|---|---|
| Woke at 1 m | 35% | **85%** |
| Woke at 3 m | 5% | **70%** |
| False wakes, 2 min of me talking normally | 0 | 0 |
| False wakes, 0.31 h of LibriSpeech over the air | 0 | 0 |
| False wakes, 1.3 h of LibriSpeech files | 0 | 0 |
| False wakes, 5.4 h of LibriSpeech files (stock only) | 0 | – |

Thresholds 0.4–0.7 give the same detection with the verifier. At 0.3–0.4, both versions pick up an occasional false wake. Some of the remaining misses are takes where I said "Hi Jarvis" or "Hello Jarvis", which shouldn't wake it. Wake-word scoring costs about 0.2× real time on one CPU core.

### Memory

| | RAM |
|---|---|
| Gemma 4 E2B in llama-server (weights, KV cache for 4,096 tokens, CUDA buffers) | 3.8–4.1 GB |
| whisper-server, small.en | 0.9 GB |
| Detector container (week 3) | 0.5 GB |
| Monitoring stack (week 2) | 0.3 GB |
| The assistant itself (wake word, VAD, Piper, MQTT) | 0.27 GB |
| **Available with everything running** | **about 0.8 GB**, plus a 3 GB compressed swap in RAM |

## How it works

**One process, two servers.** `assistant.py` does the audio, wake word, VAD, tools and TTS on the CPU. Speech to text and the LLM run as whisper.cpp's and llama.cpp's HTTP servers on the GPU (`serve.sh`), so they load once and stay warm, can be benchmarked on their own, and can be swapped by changing a URL.

**Tools, not knowledge, for anything about the device.** The model gets three tools: `get_scene` (objects, counts and positions from the detector's `edge/<device>/scene` topic), `get_device_status` (temperature, power, CPU/GPU load, FPS, software version, OTA state) and `get_time`. Each returns a few lines of JSON; data older than 10 s is labelled stale instead of being presented as current. The system prompt says to call a tool for anything about the camera or the device and never guess. A reply can use up to two tool rounds.

**Speaking early.** The LLM's token stream is cut into sentences. Each sentence goes to Piper as soon as it ends, and plays while the next one is generated. Piper runs at 0.18× real time on the CPU, so speech never waits for synthesis after the first sentence.

**Conversation.** After an answer the assistant listens for 4 s for a follow-up without the wake word ("and the fan?"). It remembers the last 3 turns and forgets the conversation after 2 minutes of silence. Before each listen it resets the wake-word model and drains the mic, so its own voice can't wake it.

**Telemetry.** Every turn's timings (STT, each LLM round, first TTS, end of question to first audio) go to `runs/turns.jsonl` and to MQTT `edge/<device>/voice`, next to the detector's metrics from week 2.

## How to run

On the Jetson, with the [week 3](../week3-ota/README.md#how-to-run) detector running (for the tools) and the week 2 broker.

```bash
# whisper.cpp and llama.cpp with CUDA for Orin (sm_87); both built from source
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j6                         # in ~/src/whisper.cpp and ~/src/llama.cpp
~/src/whisper.cpp/models/download-ggml-model.sh small.en    # move to ~/models/whisper/
# LLM: gemma-4-E2B-it-Q4_K_M.gguf from Hugging Face (unsloth/gemma-4-E2B-it-GGUF) into ~/models/llm/
# Piper voice: en_US-lessac-medium.onnx and .onnx.json into week4-voice/models/piper/

python3 -m venv .venv && .venv/bin/pip install openwakeword piper-tts sounddevice soundfile paho-mqtt scikit-learn jiwer

./serve.sh start                                  # whisper-server :8081, llama-server :8082
.venv/bin/python assistant.py                     # say "Hey Jarvis"
.venv/bin/python assistant.py --text              # or type questions

# Optional: a wake-word verifier for your own voice (about 10 minutes of recording)
.venv/bin/python bench/wake_bench.py record --tag 1m    # also --tag 3m: say it on each prompt
.venv/bin/python bench/wake_bench.py talk --tag 1m      # 2 min of normal talk, no wake word
.venv/bin/python bench/wake_verifier.py train && .venv/bin/python bench/wake_verifier.py eval

# Recommended on a board running everything: compressed swap in RAM (note 1)
sudo install -m644 system/zram-swap.service /etc/systemd/system/ && sudo systemctl enable --now zram-swap
```

| File | What it does |
|---|---|
| [`assistant.py`](assistant.py) | The assistant: listen, wake, transcribe, answer, speak; timings to a log and MQTT. `--text` and `--wav` modes for testing without a mic. |
| [`voice/audio.py`](voice/audio.py) | Mic input and a speaker output stream that stays open (note 2). |
| [`voice/listen.py`](voice/listen.py) | Wake word (with the optional verifier) and end-of-speech detection. |
| [`voice/engines.py`](voice/engines.py) | Clients for whisper-server and llama-server (streaming, tool calls), Piper, sentence splitting. |
| [`voice/dialog.py`](voice/dialog.py) | The system prompt and the tool-call loop. |
| [`voice/tools.py`](voice/tools.py) | The tools, backed by the detector's MQTT topics. |
| [`serve.sh`](serve.sh) | Starts and stops the two GPU servers with the flags chosen in notes 1 and 4. |
| [`system/zram-swap.service`](system/zram-swap.service) | 3 GB compressed swap in RAM (note 1). |
| [`bench/llm_bench.py`](bench/llm_bench.py), [`questions.json`](bench/questions.json), [`convo_test.py`](bench/convo_test.py) | LLM scoring: tool choice, grounding, speakability, latency; multi-turn behaviour. |
| [`bench/stt_bench.py`](bench/stt_bench.py) | WER and latency, on files and over the air (plays and records the clips itself). |
| [`bench/contention.py`](bench/contention.py) | Detector FPS, inference time and power while the LLM and Whisper load the GPU. |
| [`bench/wake_bench.py`](bench/wake_bench.py), [`wake_verifier.py`](bench/wake_verifier.py), [`wake_probe.py`](bench/wake_probe.py) | Wake-word recording, scoring, verifier training and a live level/score probe. |
| [`results/`](results/) | Every result quoted above, as JSON. |

## Engineering notes: problems hit and decisions made

**1. The first live session ran out of memory, and the fix was swap, not a smaller model.**
The first live test with everything running was very slow: replies went from 4.9 s to 24 s, then stopped. There was 336 MB of RAM free, no swap, and a load average of 21. With no swap, the only memory Linux can reclaim is file-backed pages, which here means the code of the CUDA and Python libraries the assistant was running. So it kept dropping them and reading them back from disk. Two causes:
- *The servers grow.* After 25 hours, llama-server and whisper-server together held 0.65 GB more than after a restart. Most of that is probably CUDA buffers that grow to their peak size and stay there. llama.cpp also keeps a host-RAM prompt cache, up to 8 GB and 32 checkpoints by default. That's pointless with one conversation at a time, because the slot's own KV cache already reuses the 527-token system prompt (8–10 new tokens per question). `serve.sh` now turns it off (`--cache-ram 0 --ctx-checkpoints 2`), which saved about 50 MB with no latency cost.
- *No swap.* JetPack normally sets up zram (compressed swap in RAM); this install didn't have it. With a 3 GB zram swap (lzo-rle; this Tegra kernel has no lz4), idle memory such as Grafana, Prometheus, Docker and idle server buffers gets compressed instead. In the next session, swap use peaked at 667 MB, load at 3.8, and replies took 0.9–2.3 s.

Choosing Qwen 2B would have saved 1.4 GB, but it failed the multi-turn test. Compressing idle memory cost nothing measurable.

**2. The monitor cut the first word off every reply.**
Every newly opened HDMI audio stream to the VE247 loses its first 0.7–0.85 s while the monitor's audio path locks on. Opening a stream per reply would have cut every reply's first word. It also corrupted the over-the-air speech-to-text test: the first word was wrong in 186 of 300 clips, and WER was 2–3.5× too high. The output stream is now opened once and plays silence between sounds. The assistant also synthesises "Ready." at start-up, so Piper's first, slow call doesn't land on the first reply.

**3. The stock wake-word model mostly ignored my voice; a 5-minute personal verifier fixed it.**
The first wake-word test said 35% detection at 1 m and 55% at 3 m. Better at 3 m than at 1 m was the first clue that the test was wrong. It recorded 2.5 s after a beep, and I started talking during the beep, so the "Hey" was often cut. It was also not how the assistant listens: it hears continuously, with no beep before the wake word. The new test records continuously while a prompt appears every 3.5 s, and scores the stream exactly like the assistant. The result was worse (35% and 5%), but this time it was real. Whisper heard "Hey Jarvis" in nearly every window, and the level was fine (speech around −19 dBFS over a −41 dBFS room, a handful of clipped samples). The stock model, trained on synthetic voices, scored my clear "Hey Jarvis" either 0.9–1.0 or 0.3–0.49.

openWakeWord supports a *custom verifier*: a logistic regression on the same audio embeddings, trained on one speaker. When the stock score passes 0.1, the verifier's probability replaces it. Its own training function keeps only the positive frames that already score 0.5 or more, which are exactly the takes that didn't need help. `wake_verifier.py` keeps every frame above the 0.1 gate instead. Training data: the 40 beep-test takes as positives; 2 minutes of me talking normally and 150 over-the-air LibriSpeech clips as negatives. Testing data: the continuous recordings, a held-out 2 minutes of my talk, and LibriSpeech the verifier never saw. Result: 85% and 70%, with no false wakes. The trade-off is that it now responds mainly to me, since other voices were negatives. For a personal device that's a feature; for a shared one I'd train per user, or train a better base model.

**4. One prompt rule made the model refuse things it knew.**
- *"You have no internet"* was meant to stop it inventing weather and news. With Qwen it also refused "What's the capital of France?". With Gemma, in the live session, it refused the Second Amendment, the Avengers films and, in the benchmark, the Mona Lisa and why the sky is blue (6 of 18 answered). The rule now lists what to answer from memory (history, science, geography, law, books, films) and limits the refusal to things that change day to day. Result: 12 of 18 answered, and news is still declined. Gemma still refuses the Second Amendment, which looks like its own caution about legal texts, so I left it.
- *Rewording one rule moved another answer.* After the change, "describe the person you see" sometimes got "the detector only knows everyday objects, not people", which is wrong. Tightening the "describe" rule made it worse: it invented a person. Naming the categories in the detector rule ("people, animals, vehicles, furniture, household items") fixed it: 81/81 on the multi-turn test. Every prompt change gets the full benchmark and multi-turn test re-run, three times for multi-turn, because single runs at temperature 0.3 hide flaky behaviour.
- *Small models copy the prompt's examples.* LFM answered "about thirty-eight degrees" without calling a tool, because the prompt used thirty-eight as a rounding example. Before I noticed, that example also happened to match the benchmark's fake data and hid wrong answers. Benchmark facts are now values no prompt example uses.

**5. "About two thirty" for 14:35.**
The rounding rule ("say about thirty-eight, not 37.84") also made Gemma round clock times, even with "give times to the minute" in the prompt. The time tool now returns a ready-to-say `say_time` ("2:35 pm") next to `local_time`, and the model reads that out. When a model keeps getting a format wrong, give it the format in the data, not more instructions.

**6. End of speech: 700 ms was too short for real questions.**
In the live session, "Can you…", "What are some of the past" and "Can you tell me how much?" were sent off as separate questions, because I paused for 0.7 s while thinking. The silence that ends a question is now 1.0 s. That adds 0.3 s to every reply, but answering half a question costs much more.

**7. The detector got faster when the GPU was busy.**
The detector's inference took 16.7 ms on its own and 10–11 ms while the LLM or Whisper loaded the GPU. At 15 FPS the detector alone leaves the GPU mostly idle, so the GPU stays at low clocks. A continuous load raises them, and the detector benefits. It's a reminder to report the GPU clock with any latency number. Locking clocks (`jetson_clocks`) would have hidden this and given a misleadingly good idle number.

**8. Choices that kept it simple.**
- *Servers over HTTP* rather than in-process bindings: each model loads once, can be benchmarked and swapped on its own, and a crash in one doesn't take down the assistant.
- *Wake word and VAD on the CPU*: together about a fifth of one core, leaving the GPU to the detector, Whisper and the LLM.
- *A 4,096-token context and one slot*: a voice turn with tools is under 1,000 tokens, and one conversation at a time means one KV cache.
- *No "thinking" (`-rea off`)*: a reasoning model's hidden thinking is seconds of silence in a voice reply.

## What I would do at production scale

- **Fit the memory budget by design.** Set per-service memory limits (cgroups), keep zram, and add an alert when available memory falls below about 300 MB, since that's where this board started thrashing. Restart a server when it passes a size limit, not on a timer.
- **A wake-word model trained for the product**, on many voices and the target rooms, with the per-user verifier as an option rather than the fix.
- **Measure in more rooms.** Everything here is one room, one mic, one day. A far-field mic array with beamforming and echo cancellation would help more than any model change, and would allow barge-in (interrupting a reply).
- **Streaming speech to text** (or a model like Parakeet with a streaming decoder) to start transcribing while the user is still talking, saving most of the 0.45 s.
- **Evaluation in CI**: the LLM benchmark and multi-turn test run on every prompt or model change, with thresholds, the same way the week 3 health gate guards releases.

---

*Built with an AI coding assistant. Hardware setup, design decisions, testing and analysis are my own.*
