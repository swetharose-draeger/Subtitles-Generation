import wave
import json
import re
import math
from difflib import SequenceMatcher
from statistics import mean
from vosk import Model, KaldiRecognizer
import webvtt
import soundfile as sf
import numpy as np

# === CONFIG ===
AUDIO_FILE = "C:\\Users\\maliyaka\\Downloads\\speech1.wav"   # must WAV format
TRANSCRIPT_FILE = "C:\\Users\\maliyaka\\Downloads\\transcripts.txt"
MODEL_PATH = "C:\\Users\\maliyaka\\Downloads\\model-de\\vosk-model-de-0.21"    # german VOSK language model
OUTPUT_VTT = "C:\\Users\\maliyaka\\Downloads\\speech.vtt"

# Parameters
SILENCE_REFINE = True          
SILENCE_WINDOW = 0.03           
SILENCE_MIN_DURATION = 0.08     
SILENCE_THRESHOLD_FACTOR = 0.25 
PAD_EPS = 0.03                  

# -
def sec_to_timestamp(sec: float) -> str:
    if sec is None: sec = 0.0
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

def normalize_token(s: str) -> str:
    # lowercase, remove non-letter characters (keep German letters)
    s = s.lower()
    s = re.sub(r"[^a-zäöüßÄÖÜẞ]", "", s, flags=re.UNICODE)
    return s

def tokenize_line(line: str):
    # extract letter sequences as tokens 
    tokens = re.findall(r"[A-Za-zÄÖÜäöüßẞ]+", line, flags=re.UNICODE)
    return tokens

# ---------- Load transcript lines
with open(TRANSCRIPT_FILE, "r", encoding="utf-8") as f:
    transcript_lines = [ln.strip() for ln in f if ln.strip()]

# Build a full transcript-token list 
transcript_tokens = []
token_to_line = []
for li, line in enumerate(transcript_lines):
    toks = tokenize_line(line)
    for t in toks:
        transcript_tokens.append(normalize_token(t))
        token_to_line.append(li)

if len(transcript_tokens) == 0:
    raise SystemExit("No tokens found in transcript.txt — check file contents.")

# ---------- Run Vosk to get recognized words + timings
# Basic WAV check (error if not PCM mono 16-bit)
wf = wave.open(AUDIO_FILE, "rb")
if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getcomptype() != "NONE":
    raise ValueError("Audio must be WAV PCM mono, 16-bit (convert before running).")

model = Model(MODEL_PATH)
rec = KaldiRecognizer(model, wf.getframerate())
rec.SetWords(True)

results = []
while True:
    data = wf.readframes(4000)
    if len(data) == 0:
        break
    if rec.AcceptWaveform(data):
        results.append(json.loads(rec.Result()))
results.append(json.loads(rec.FinalResult()))

# Collect recognized tokens with timings
rec_words = []
for r in results:
    if "result" in r:
        for w in r["result"]:
            rec_words.append({
                "token": normalize_token(w.get("word", "")),
                "start": float(w.get("start", 0.0)),
                "end": float(w.get("end", 0.0))
            })

if len(rec_words) == 0:
    raise SystemExit("Vosk did not produce any words. Check model and audio.")

rec_tokens = [w["token"] for w in rec_words]

# ---------- Align transcript tokens
sm = SequenceMatcher(None, transcript_tokens, rec_tokens)
opcodes = sm.get_opcodes()

# mapping from transcript token index 
t2r = [None] * len(transcript_tokens)

for tag, i1, i2, j1, j2 in opcodes:
    if tag == "equal":
        for k, t_idx in enumerate(range(i1, i2)):
            t2r[t_idx] = j1 + k
    elif tag == "replace":
        len_t = i2 - i1
        len_r = j2 - j1
        if len_r > 0:
            for k, t_idx in enumerate(range(i1, i2)):
                mapped = j1 + min(len_r - 1, int(round(k * (len_r / max(1, len_t)))))
                t2r[t_idx] = mapped
        else:
            # no recognized tokens 
            pass
    elif tag == "delete":
        # transcript tokens deleted 
        pass
    elif tag == "insert":
        # rec tokens inserted: nothing to map from transcript side
        pass

# ---------- For each transcript line, determine start/end times 
line_token_indices = {}
for i, li in enumerate(token_to_line):
    line_token_indices.setdefault(li, []).append(i)

# compute average per-word duration from rec_words
word_durations = [w["end"] - w["start"] for w in rec_words if (w["end"] - w["start"]) > 0]
avg_word_dur = mean(word_durations) if len(word_durations) else 0.5

# find nearest mapped recognized index around a token index
def nearest_mapped_index(token_idx):
    
    n = len(t2r)
    for d in range(1, n+1):
        left = token_idx - d
        right = token_idx + d
        if left >= 0 and t2r[left] is not None:
            return t2r[left]
        if right < n and t2r[right] is not None:
            return t2r[right]
    return None

# Build captions
captions = []
for li, line in enumerate(transcript_lines):
    toks = line_token_indices.get(li, [])
    mapped_indices = [t2r[t] for t in toks if t2r[t] is not None]

    if mapped_indices:
        start_time = rec_words[min(mapped_indices)]["start"]
        end_time = rec_words[max(mapped_indices)]["end"]
    else:
        # No direct mapping 
        if toks:
            first_token_idx = toks[0]
            nearest = nearest_mapped_index(first_token_idx)
            if nearest is not None:
                # spread estimated duration to the right of the nearest mapped word
                start_time = rec_words[nearest]["end"] + PAD_EPS
                est_len = len(toks) * avg_word_dur
                end_time = start_time + est_len
            else:
                # fallback to beginning with estimated length
                start_time = 0.0
                end_time = len(toks) * avg_word_dur
        else:
            # empty line -> skip
            continue

    # small padding
    start_time = max(0.0, start_time - PAD_EPS)
    end_time = max(start_time + 0.02, end_time + PAD_EPS)

    captions.append({
        "start": float(start_time),
        "end": float(end_time),
        "text": transcript_lines[li]
    })

# ---------- refine boundaries using simple silence detection 
if SILENCE_REFINE:
    # load audio as float32
    data, sr = sf.read(AUDIO_FILE, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    frame_len = max(1, int(SILENCE_WINDOW * sr))
    # compute RMS per-frame
    frames = []
    for i in range(0, len(data), frame_len):
        frame = data[i:i+frame_len]
        if len(frame) == 0: break
        rms = np.sqrt(np.mean(frame**2)) if frame.size > 0 else 0.0
        frames.append((i / sr, rms))  # (time, rms)

    times = np.array([t for t, r in frames])
    rms_vals = np.array([r for t, r in frames])
    mean_rms = float(np.mean(rms_vals))
    silence_thresh = mean_rms * SILENCE_THRESHOLD_FACTOR

    # get silent segments 
    silent_mask = rms_vals < silence_thresh
    silent_segments = []
    i = 0
    while i < len(silent_mask):
        if silent_mask[i]:
            start_i = i
            while i < len(silent_mask) and silent_mask[i]:
                i += 1
            end_i = i - 1
            seg_start = times[start_i]
            seg_end = times[end_i] + (frame_len / sr)
            if seg_end - seg_start >= SILENCE_MIN_DURATION:
                silent_segments.append((seg_start, seg_end))
        else:
            i += 1

    # helper: find nearest silence endpoint within window
    def find_nearest_silence(time_point, window=0.6):
        # return a silence time 
        best = None
        for s, e in silent_segments:
            if abs(e - time_point) <= window:
                # prefer the end boundary for caption starts,
                best = ("end", e)
                break
            if abs(s - time_point) <= window:
                best = ("start", s)
                break
        return best

    # refine each caption
    for c in captions:
        # try to snap start to nearest silence end
        ns = find_nearest_silence(c["start"], window=0.5)
        if ns and ns[0] == "end":
            # move start to silence end plus a tiny pad
            new_start = ns[1] + 0.02
            if 0 <= new_start < c["end"] - 0.02:
                c["start"] = new_start

        # try to snap end to nearest silence start (so caption ends at silence)
        ns2 = find_nearest_silence(c["end"], window=0.5)
        if ns2 and ns2[0] == "start":
            new_end = ns2[1] - 0.02
            if new_end > c["start"] + 0.02:
                c["end"] = new_end

# ---------- Save as VTT 
vtt = webvtt.WebVTT()
for c in captions:
    start_ts = sec_to_timestamp(c["start"])
    end_ts = sec_to_timestamp(c["end"])
    cap = webvtt.Caption(start=start_ts, end=end_ts, text=c["text"])
    vtt.captions.append(cap)

vtt.save(OUTPUT_VTT)
print(f"Saved improved subtitles to {OUTPUT_VTT} ({len(captions)} captions)")
