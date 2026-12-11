"""Speech reconstruction for mispronunciation detection. Run python pipeline.py --help."""

import argparse
import io
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import wavfile
from scipy.signal import resample_poly
from torch import nn

# 39 ARPAbet phones plus silence. CTC blank and the L2 annotator's "err" are separate.
PHONES = ("_ aa ae ah ao aw ay b ch d dh eh er ey f g hh ih iy jh k l m n ng "
          "ow oy p r s sh t th uh uw v w y z zh sil err").split()
CHARS = " abcdefghijklmnopqrstuvwxyz'-,.?!"
HELD_OUT = {"NJS", "TXHC", "SVBI", "YKWK", "ZHAA", "HQTV"}
ALIASES = dict(ax="ah", axr="er", ix="ih", ux="uw", dx="t", el="l", em="m",
               en="n", nx="n", eng="ng", hv="hh", **{"ax-h": "ah"})
for label in ("", "h#", "pau", "epi", "sp", "spn", "pcl", "tcl", "kcl", "bcl", "dcl", "gcl"):
    ALIASES[label] = "sil"


def phone(label):
    label = re.sub(r"[0-9*\s]", "", label.lower())
    label = ALIASES.get(label, label)
    return label if label in PHONES[1:] else "err"


def characters(text):
    return torch.tensor([CHARS.find(c) + 2 for c in text.strip().lower()] or [1])


@dataclass
class Utterance:
    archive: Path
    wav: str
    speaker: str
    prompt: str
    text: str
    canonical: list
    heard: list


@lru_cache(maxsize=32)
def archive(path):
    return ZipFile(path)


def timit_rows(path, demo=False):
    z = archive(path)
    names = sorted(n for n in z.namelist() if n.endswith(".PHN"))
    if demo:  # Four speakers. Reserve the last two for validation and testing.
        speakers = sorted({n.rsplit("/", 1)[0] for n in names})
        names = [next(n for n in names if n.startswith(s + "/") and "/SX" in n)
                 for s in speakers[:4]]
    rows = []
    for name in names:
        stem = name[:-4]
        phones = [phone(line.split()[-1]) for line in z.read(name).decode().splitlines()
                  if line.split() and line.split()[-1] != "q"]
        text = z.read(stem + ".TXT").decode().split(maxsplit=2)[2].strip()
        speaker, prompt = stem.split("/")[-2:]
        rows.append(Utterance(path, stem + ".WAV.wav", speaker, prompt, text, phones, phones))
    return rows


def annotated_phones(grid):
    """Read only the human-annotated phone tier in a long-format Praat TextGrid."""
    tier = next((s for s in re.split(r"item\s*\[\d+\]\s*:", grid)
                 if re.search(r'name\s*=\s*"phones"', s, re.I)), None)
    if tier is None:
        raise ValueError("Missing phones tier")
    canonical, heard = [], []
    for label in re.findall(r'^\s*text\s*=\s*"([^"]*)"', tier, re.M):
        parts = [p.strip().lower() for p in label.split(",")]
        if len(parts) == 1:
            canonical.append(phone(label))
            heard.append(phone(label))
        else:
            intended, actual, edit = parts[:3]
            if edit not in {"s", "a", "d"}:
                raise ValueError(f"Unknown annotation {label!r}")
            if edit != "a":
                canonical.append(phone(intended))
            if edit != "d":
                heard.append(phone(actual))
    if not canonical or not heard:
        raise ValueError("Empty phone tier")
    return canonical, heard


def arctic_rows(folder):
    rows = []
    for path in sorted(folder.glob("*.zip")):
        speaker = path.stem.upper()
        if speaker == "SUITCASE_CORPUS":
            continue
        z = archive(path)
        files = {n.lower(): n for n in z.namelist() if "__MACOSX" not in n}
        for name in files:
            if not re.search(r"(?:^|/)annotation/[^/]+\.textgrid$", name):
                continue
            root, _, filename = name.rpartition("annotation/")
            prompt = filename.split(".")[0]
            canonical, heard = annotated_phones(z.read(files[name]).decode("utf-8-sig"))
            text = z.read(files[f"{root}transcript/{prompt}.txt"]).decode("utf-8-sig").strip()
            rows.append(Utterance(path, files[f"{root}wav/{prompt}.wav"], speaker,
                                  prompt, text, canonical, heard))
    return rows


def split_arctic(rows, condition):
    by_speaker = defaultdict(set)
    counts = defaultdict(Counter)
    for row in rows:
        by_speaker[row.speaker].add(row.prompt)
        counts[row.prompt].update(row.canonical)
    if len(by_speaker) != 24 or not HELD_OUT <= by_speaker.keys():
        raise ValueError("Expected the 24 L2-ARCTIC speaker ZIPs, including all six test speakers")
    common = set.intersection(*by_speaker.values())
    if len(common) < 30:
        raise ValueError("Need 30 common annotated prompts for entropy selection")

    def entropy(counts):
        total = counts.total()
        return -sum(n / total * math.log(n / total) for n in counts.values())

    selected, history = [], Counter()
    for _ in range(30):  # One training, one validation, one test prompt per round.
        best = max(sorted(common), key=lambda p: entropy(history + counts[p]))
        history.update(counts[best])
        common.remove(best)
        selected.append(best)
    valid, test = set(selected[1::3]), set(selected[2::3])
    excluded = valid | test if condition == "unseen" else valid
    train = [r for r in rows if r.speaker not in HELD_OUT and r.prompt not in excluded]
    held = [r for r in rows if r.speaker in HELD_OUT]
    return train, [r for r in held if r.prompt in valid], [r for r in held if r.prompt in test]


def read_audio(data):
    rate, signal = wavfile.read(io.BytesIO(data))
    if signal.dtype == np.uint8:
        signal = (signal.astype(np.float32) - 128) / 128
    elif np.issubdtype(signal.dtype, np.integer):
        signal = signal.astype(np.float32) / float(-np.iinfo(signal.dtype).min)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    if rate != 16000:
        divisor = math.gcd(rate, 16000)
        signal = resample_poly(signal, 16000 // divisor, rate // divisor)
    if len(signal) < 400 or not np.isfinite(signal).all():
        raise ValueError("Expected at least 25 ms of finite audio")
    return torch.tensor(signal, dtype=torch.float32)


def audio(row):
    return read_audio(archive(row.archive).read(row.wav))


@lru_cache
def mel_bank(bands, fft, low, high):
    # Slaney's scale is linear below 1 kHz and logarithmic above it.
    def mel(hz):
        return hz / (200 / 3) if hz < 1000 else 15 + math.log(hz / 1000) * 27 / math.log(6.4)
    ticks = np.linspace(mel(low), mel(high), bands + 2)
    hz = np.where(ticks < 15, ticks * (200 / 3), 1000 * 6.4 ** ((ticks - 15) / 27))
    bins = np.linspace(0, 8000, fft // 2 + 1)
    rising = (bins - hz[:-2, None]) / np.diff(hz)[:-1, None]
    falling = (hz[2:, None] - bins) / np.diff(hz)[1:, None]
    weights = np.maximum(0, np.minimum(rising, falling)) * (2 / (hz[2:] - hz[:-2]))[:, None]
    return torch.tensor(weights, dtype=torch.float32)


def mel_frames(wave, bands):
    speaker = bands == 40
    fft, hop, low, high = (400, 160, 0, 8000) if speaker else (800, 200, 55, 7600)
    if not speaker:
        wave = torch.cat([wave[:1], wave[1:] - 0.97 * wave[:-1]])
    spectrum = torch.stft(wave, fft, hop, window=torch.hann_window(fft),
                          return_complex=True, pad_mode="constant").abs()
    bank = mel_bank(bands, fft, low, high)
    if speaker:
        return (bank @ spectrum.square()).T
    db = 20 * (bank @ spectrum).clamp_min(1e-5).log10() - 20
    return ((db + 100) * 0.08 - 4).clamp(-4, 4).T


class SpeakerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(40, 256, 3, batch_first=True)
        self.linear = nn.Linear(256, 256)

    def forward(self, mel):
        # 160 frames per window, 80-frame stride, zero-pad the last partial window.
        windows = max(1, math.ceil((len(mel) - 160) / 80) + 1)
        mel = F.pad(mel, (0, 0, 0, 160 + 80 * (windows - 1) - len(mel)))
        chunks = mel.unfold(0, 160, 80).transpose(1, 2)
        _, (hidden, _) = self.lstm(chunks)
        vectors = F.normalize(self.linear(hidden[-1]).relu(), dim=-1)
        return F.normalize(vectors.mean(0), dim=0)


class AcousticEncoder(nn.Module):
    def __init__(self, demo, config=None):
        super().__init__()
        self.demo = demo
        if demo:
            self.conv = nn.Conv1d(1, 32, 400, stride=320)
            self.context = nn.TransformerEncoderLayer(32, 4, 64, batch_first=True)
            self.size = 32
        else:
            from transformers import Wav2Vec2Config, Wav2Vec2Model
            if config is not None:
                self.net = Wav2Vec2Model(Wav2Vec2Config.from_dict(config))
            else:
                # Adult LibriSpeech phone recognizer distributed as a SpeechBrain checkpoint.
                from huggingface_hub import hf_hub_download
                path = hf_hub_download("lijialudew/wav2vec_children_ASR", "save_100h/wav2vec2.ckpt")
                state = torch.load(path, map_location="cpu", weights_only=True)
                anchor = "feature_extractor.conv_layers.0.conv.weight"
                prefix = next(k.removesuffix(anchor) for k in state if k.endswith(anchor))
                self.net = Wav2Vec2Model(Wav2Vec2Config())
                self.net.load_state_dict({k.removeprefix(prefix): v for k, v in state.items()
                                          if k.startswith(prefix)})
            self.size = self.net.config.hidden_size
            if self.size != 768:
                raise ValueError("Use a base wav2vec 2.0 checkpoint with 768 hidden units")
        self.phone_head = nn.Linear(self.size, len(PHONES))

    def forward(self, wave):
        wave = F.layer_norm(wave, wave.shape)[None, :]
        if self.demo:
            return self.context(self.conv(wave[:, None]).transpose(1, 2))[0]
        return self.net(wave).last_hidden_state[0]


def prenet(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(0.5),
                         nn.Linear(hidden, outputs), nn.ReLU(), nn.Dropout(0.5))


class ConvStack(nn.Module):
    """Length-preserving convolutions over a single sequence of time-major features."""
    def __init__(self, inputs, width, depth):
        super().__init__()
        layers = []
        for i in range(depth):
            layers.extend([nn.Conv1d(inputs if i == 0 else width, width, 5, padding=2),
                           nn.BatchNorm1d(width), nn.ReLU()])
        self.layers = nn.Sequential(*layers)

    def forward(self, seq):
        # Replicate a single frame so batch normalization also works for a one-letter prompt.
        x = seq.T.unsqueeze(0)
        if len(seq) == 1:
            x = F.pad(x, (0, 1), mode="replicate")
        return self.layers(x)[0].T[:len(seq)]


class Detector(nn.Module):
    def __init__(self, acoustic_size, width):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(acoustic_size, 512), nn.Linear(512, 300))
        self.audio_pre = prenet(300, width, width)
        self.audio_rnn = nn.GRU(width, width // 2, 2, bidirectional=True)
        self.chars = nn.Embedding(64, 2 * width)
        self.text_pre = prenet(2 * width, 2 * width, width)
        self.text_conv = ConvStack(width, width, 3)
        self.text_rnn = nn.LSTM(width, width, bidirectional=True)
        self.key = nn.Linear(2 * width, width)
        self.query = nn.Linear(width, width)
        self.score = nn.Linear(width, 1)
        self.decoder = nn.GRU(3 * width, width)
        self.post = ConvStack(width, width, 3)
        self.post_rnn = nn.LSTM(width, width, bidirectional=True)
        self.phones = nn.Linear(2 * width, len(PHONES))

    def forward(self, acoustic, text):
        speech, _ = self.audio_rnn(self.audio_pre(self.project(acoustic)))
        chars = self.text_pre(self.chars(text))
        memory, _ = self.text_rnn(self.text_conv(chars))
        energy = self.query(speech)[:, None] + self.key(memory)[None, :]
        attention = self.score(energy.tanh()).squeeze(-1).softmax(-1)
        decoded, _ = self.decoder(torch.cat([speech, attention @ memory], dim=-1))
        post, _ = self.post_rnn(self.post(decoded))
        return self.phones(post)


class Highway(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.value = nn.Linear(width, width)
        self.gate = nn.Linear(width, width)

    def forward(self, x):
        return torch.lerp(x, self.value(x).relu(), self.gate(x).sigmoid())


class SynthesisBlock(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.conv = ConvStack(inputs, width, 5)
        self.highways = nn.Sequential(*(Highway(width) for _ in range(4)))
        self.rnn = nn.GRU(width, width // 2, bidirectional=True)

    def forward(self, seq):
        x = self.conv(seq).T.unsqueeze(0)
        x = F.max_pool1d(F.pad(x, (0, 1), mode="replicate"), 2, stride=1)
        return self.rnn(self.highways(x[0].T))[0]


class Reconstructor(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embedding = nn.Linear(len(PHONES), width, bias=False)
        self.pre = prenet(width, width, width)
        self.encoder = SynthesisBlock(width, width)
        self.memory = nn.Linear(width + 256, width)
        self.mel_pre = prenet(80, width // 2, width // 2)
        self.query = nn.Linear(2 * width + width // 2, width)
        self.location = nn.Conv1d(2, width, 31, padding=15, bias=False)
        self.score = nn.Linear(width, 1)
        self.first = nn.LSTMCell(width + width // 2, 2 * width)
        self.second = nn.LSTMCell(2 * width, 2 * width)
        self.mel = nn.Linear(2 * width, 80)
        self.stop = nn.Linear(2 * width, 1)
        self.post = SynthesisBlock(80, width)
        self.residual = nn.Linear(width, 80)

    def forward(self, phones, speaker, frames, target=None):
        encoded = self.encoder(self.pre(self.embedding(phones)))
        memory = self.memory(torch.cat([encoded, speaker.expand(len(encoded), -1)], dim=-1))
        previous = memory.new_zeros(80)
        hidden = memory.new_zeros(self.first.hidden_size)
        state1 = state2 = (hidden, hidden)
        weights = total = memory.new_zeros(len(memory))
        mels, stops = [], []
        for t in range(frames):
            feedback = self.mel_pre(previous)
            query = self.query(torch.cat([state2[0], feedback]))
            location = self.location(torch.stack([weights, total])[None])[0].T
            weights = self.score((memory + query + location).tanh()).flatten().softmax(0)
            total = total + weights
            state1 = self.first(torch.cat([weights @ memory, feedback]), state1)
            state2 = self.second(state1[0], state2)
            frame = self.mel(state2[0])
            mels.append(frame)
            stops.append(self.stop(state2[0]).squeeze(-1))
            if target is None and stops[-1].item() > 0:
                break
            previous = frame if target is None else target[t]
        raw = torch.stack(mels)
        return raw, raw + self.residual(self.post(raw)), torch.stack(stops)


def phone_loss(logits, labels):
    log_probs = logits.log_softmax(-1)[:, None, :]
    return F.ctc_loss(log_probs, labels, [len(logits)], [len(labels)])


def predicted_sequence(logits):
    """CTC collapse in the forward pass, straight-through phone gradients in training."""
    probs = logits.softmax(-1)
    ids = probs.argmax(-1)
    changed = torch.cat([ids.new_ones(1, dtype=torch.bool), ids[1:] != ids[:-1]])
    keep = changed & (ids != 0)
    if not keep.any():  # A blank-only prediction still needs one decoder input.
        return probs.mean(0, keepdim=True)
    hard = F.one_hot(ids[keep], len(PHONES)).to(probs)
    return hard + (probs[keep] - probs[keep].detach())


def reconstruction_loss(tts, phones, speaker, target):
    raw, post, stops = tts(phones, speaker, len(target), target)
    last = torch.zeros_like(stops)
    last[-1] = 1
    return (F.mse_loss(raw, target) + F.mse_loss(post, target)
            + F.binary_cross_entropy_with_logits(stops, last))


def align(reference, prediction):
    """Global minimum-edit alignment with a gap represented by None."""
    m, n = len(reference), len(prediction)
    cost = np.zeros((m + 1, n + 1), dtype=int)
    cost[:, 0], cost[0, :] = range(m + 1), range(n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost[i, j] = min(cost[i-1, j-1] + (reference[i-1] != prediction[j-1]),
                             cost[i-1, j] + 1, cost[i, j-1] + 1)
    pairs = []
    i, j = m, n
    while i or j:
        if i and j and cost[i, j] == cost[i-1, j-1] + (reference[i-1] != prediction[j-1]):
            i, j = i - 1, j - 1
            pairs.append((reference[i], prediction[j]))
        elif i and cost[i, j] == cost[i-1, j] + 1:
            i -= 1
            pairs.append((reference[i], None))
        else:
            j -= 1
            pairs.append((None, prediction[j]))
    return pairs[::-1]


def decode(logits):
    return [PHONES[i] for i, _ in groupby(logits.argmax(-1).tolist()) if i]


def phone_ids(labels, device):
    return torch.tensor([PHONES.index(p) for p in labels], device=device)


def optimizer_step(rows, objective, optimizer):
    """Accumulate one utterance at a time so variable-length sequences need no padding."""
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for row in rows:
        loss = objective(row)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss for {row.speaker}/{row.prompt}")
        (loss / len(rows)).backward()
        total += loss.item()
    optimizer.step()
    return total / len(rows)


def train(args):
    random.seed(7)
    torch.manual_seed(7)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    demo = args.command == "demo"
    single_task = not demo and args.single_task
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    native = timit_rows(args.timit, demo)
    if demo:
        train_rows, valid, test = native[:2], native[2:3], native[3:]
        adaptation = train_rows
        width, batch, tts_batch, tts_steps, epochs = 16, 2, 2, 1, 1
    else:
        adaptation, valid, test = split_arctic(arctic_rows(args.arctic), args.condition)
        if args.limit:
            adaptation, native, valid, test = [
                random.sample(group, min(args.limit, len(group)))
                for group in (adaptation, native, valid, test)]
        train_rows = adaptation + native
        width, batch, tts_batch, tts_steps, epochs = 512, 96, 32, args.tts_steps, args.epochs
    print(f"Training {len(train_rows)}, validation {len(valid)}, test {len(test)}", flush=True)
    acoustic_encoder = AcousticEncoder(demo).to(device)
    speaker = SpeakerEncoder().to(device).eval()
    if not demo:
        # Resemblyzer distributes this GE2E encoder with its source and Python package.
        state = torch.hub.load_state_dict_from_url(
            "https://raw.githubusercontent.com/resemble-ai/Resemblyzer/master/resemblyzer/pretrained.pt",
            model_dir=str(out / "weights"), map_location="cpu", weights_only=True)
        speaker.load_state_dict({k: state["model_state"][k] for k in speaker.state_dict()})

    def adapt_loss(row):
        features = acoustic_encoder(audio(row).to(device))
        logits = acoustic_encoder.phone_head(features)
        return phone_loss(logits, phone_ids(row.heard, device))

    optimizer = torch.optim.Adam(acoustic_encoder.parameters(), lr=1e-5)
    random.shuffle(adaptation)
    for i in range(0, len(adaptation), 2):
        loss = optimizer_step(adaptation[i:i+2], adapt_loss, optimizer)
    print(f"Acoustic adaptation, last batch CTC loss {loss:.3f}")
    del optimizer
    acoustic_encoder.eval().requires_grad_(False)
    speaker.requires_grad_(False)

    # Cache frozen features once. Subsequent epochs only read these small per-utterance files.
    cache = out / "features"
    cache.mkdir(exist_ok=True)
    def feature_path(row):
        return cache / f"{row.speaker}-{row.prompt}.pt"

    with torch.no_grad():
        for row in train_rows + valid:
            wave = audio(row)
            speech_features = acoustic_encoder(wave.to(device)).cpu()
            speaker_vector = speaker(mel_frames(wave, 40).to(device)).cpu()
            target_mel = mel_frames(wave, 80)
            torch.save((speech_features, speaker_vector, target_mel), feature_path(row))

    detector = Detector(acoustic_encoder.size, width).to(device)
    tts = Reconstructor(width).to(device)
    def features(row):
        return torch.load(feature_path(row), map_location=device, weights_only=True)

    def tts_loss(row):
        _, voice, target = features(row)
        phones = F.one_hot(phone_ids(row.heard, device), len(PHONES)).float()
        return reconstruction_loss(tts, phones, voice, target)

    if not single_task:
        optimizer = torch.optim.Adam(tts.parameters(), lr=1e-3)
        schedule = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.01 ** (1 / max(1, tts_steps-1)))
        for step in range(tts_steps):
            loss = optimizer_step(random.sample(adaptation, min(tts_batch, len(adaptation))),
                                  tts_loss, optimizer)
            schedule.step()
            if step == 0 or (step + 1) % 100 == 0:
                print(f"TTS step {step + 1}, reconstruction + stop loss {loss:.3f}", flush=True)
    tts.eval().requires_grad_(False)

    def detection_loss(row):
        acoustic, voice, target = features(row)
        logits = detector(acoustic, characters(row.text).to(device))
        ctc = phone_loss(logits, phone_ids(row.heard, device))
        if single_task:
            return ctc
        rec = reconstruction_loss(tts, predicted_sequence(logits), voice, target)
        return 0.8 * ctc + 0.2 * rec

    optimizer = torch.optim.Adam(detector.parameters(), lr=1e-3)
    best = math.inf
    path = out / "model.pt"
    for epoch in range(epochs):
        detector.train()
        random.shuffle(train_rows)
        for i in range(0, len(train_rows), batch):
            last = optimizer_step(train_rows[i:i+batch], detection_loss, optimizer)
        detector.eval()
        with torch.no_grad():
            validation = sum(detection_loss(row).item() for row in valid) / len(valid)
        print(f"MDD epoch {epoch + 1}, last batch {last:.3f}, validation {validation:.3f}", flush=True)
        if validation >= best:
            break
        best = validation
        checkpoint = dict(demo=demo, width=width, condition="timit-demo" if demo else args.condition,
                          single_task=single_task, config=None if demo else acoustic_encoder.net.config.to_dict(),
                          acoustic=acoustic_encoder.state_dict(), speaker=speaker.state_dict(), detector=detector.state_dict(),
                          tts=None if single_task else tts.state_dict())
        temporary = path.with_suffix(".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    if not math.isfinite(best):
        raise ValueError("No finite validation checkpoint")
    # Use the best checkpoint on a recording held out from training.
    example = test[0]
    recording = out / "example.wav"
    recording.write_bytes(archive(example.archive).read(example.wav))
    print(f"Saved {path}")
    print("Expected phones:", " ".join(example.canonical))
    predict(path, recording, example.text)


@torch.inference_mode()
def predict(path, recording, text, reference=None, mel_path=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    acoustic = AcousticEncoder(saved["demo"], config=saved["config"])
    detector = Detector(acoustic.size, saved["width"])
    acoustic.load_state_dict(saved["acoustic"])
    detector.load_state_dict(saved["detector"])
    acoustic.eval()
    detector.eval()

    wave = read_audio(recording.read_bytes())
    logits = detector(acoustic(wave), characters(text))
    phones = decode(logits)
    print("Sentence:", text)
    print("Predicted phones:", " ".join(phones) or "(none)")
    if reference is not None:
        print("Expected phones:", " ".join(reference))
        for expected, actual in align(reference, phones):
            if expected != actual:
                print(f"  {expected or '-'} -> {actual or '-'}")

    if mel_path:
        if saved["single_task"]:
            raise ValueError("Mel reconstruction needs a multi-task model")
        speaker = SpeakerEncoder().eval()
        tts = Reconstructor(saved["width"]).eval()
        speaker.load_state_dict(saved["speaker"])
        tts.load_state_dict(saved["tts"])
        voice = speaker(mel_frames(wave, 40))
        _, mel, _ = tts(predicted_sequence(logits), voice, frames=2 * len(wave) // 200)
        np.save(mel_path, mel.numpy())
        print(f"Saved {len(mel)} reconstructed Mel frames to {mel_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="run a small TIMIT example")
    training = commands.add_parser("train", help="train on TIMIT and L2-ARCTIC")
    for command, folder in [(demo, "demo"), (training, "train")]:
        command.add_argument("--timit", type=Path, default=Path.home() / "Downloads/archive.zip")
        command.add_argument("--out", type=Path, default=Path("runs") / folder)
    training.add_argument("--arctic", type=Path, default=Path("l2-arctic-release-v5.0"))
    training.add_argument("--condition", choices=["seen", "unseen"], default="unseen")
    training.add_argument("--single-task", action="store_true", help="train the CTC-only baseline")
    training.add_argument("--limit", type=int, help="use a smaller sample from each corpus and split")
    training.add_argument("--tts-steps", type=int, default=300000)
    training.add_argument("--epochs", type=int, default=100)

    prediction = commands.add_parser("predict", help="use the model on a recording")
    prediction.add_argument("--model", type=Path, default=Path("runs/demo/model.pt"))
    prediction.add_argument("--wav", type=Path, required=True)
    prediction.add_argument("--text", required=True)
    prediction.add_argument("--reference", help="expected phones, separated by spaces")
    prediction.add_argument("--mel", type=Path, help="save the reconstructed Mel spectrogram")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))

    if args.command == "predict":
        if not args.text.strip():
            parser.error("Provide the sentence that the speaker read")
        reference = [phone(p) for p in args.reference.split()] if args.reference else None
        predict(args.model, args.wav, args.text, reference, args.mel)
    else:
        if args.command == "train" and min(args.tts_steps, args.epochs, 1 if args.limit is None else args.limit) < 1:
            parser.error("Training counts must be positive")
        train(args)


if __name__ == "__main__":
    main()
