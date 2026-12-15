"""Offline demo: Music Genre Classification using sequential audio features.

Loads the models trained on Kaggle (results/*.pt) and opens an upload page in the browser.
Runs fully offline at http://127.0.0.1:7860 - no internet needed.
Start it with start_demo.bat (or: .venv\\Scripts\\python.exe app.py).
"""
import os
os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'   # no calls home: works without Wi-Fi

import glob
import json
import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
import gradio as gr

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, 'results')
SONGS = os.path.join(BASE, 'demo_songs')

cfg = json.load(open(os.path.join(RESULTS, 'config.json')))
GENRES = cfg['genres']
SR, SEG_LEN = cfg['sr'], cfg['sr'] * cfg['seg_sec']
N_MFCC, N_MELS, N_FFT, HOP = cfg['n_mfcc'], cfg['n_mels'], cfg['n_fft'], cfg['hop']
N_FRAMES = 1 + SEG_LEN // HOP
N_CLASSES = len(GENRES)
norm = np.load(os.path.join(RESULTS, 'normalization.npz'))


# ---------------- features (same as the notebook) ----------------
def fix_frames(a, n=N_FRAMES):
    if a.shape[1] < n:
        a = np.pad(a, ((0, 0), (0, n - a.shape[1])))
    return a[:, :n]


def segment_features(seg):
    mfcc = librosa.feature.mfcc(y=seg, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP)
    mel = librosa.feature.melspectrogram(y=seg, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    logmel = librosa.power_to_db(mel, ref=np.max)
    return fix_frames(mfcc).T.astype(np.float32), fix_frames(logmel).astype(np.float32)


def split_segments(y):
    segs = []
    for i in range(len(y) // SEG_LEN + 1):
        seg = y[i * SEG_LEN:(i + 1) * SEG_LEN]
        if len(seg) < 0.9 * SEG_LEN:
            break
        segs.append(np.pad(seg, (0, SEG_LEN - len(seg))))
    return segs


def prepare(kind, mfcc, mel):
    z = (mfcc - norm['mfcc_mean']) / norm['mfcc_std']
    if kind == 'seq':
        return z.astype(np.float32)
    if kind == 'stats':
        s = np.concatenate([z.mean(axis=1), z.std(axis=1)], axis=1)
        return ((s - norm['stat_mean']) / norm['stat_std']).astype(np.float32)
    return ((mel - norm['mel_mean']) / norm['mel_std']).astype(np.float32)


# ---------------- models (same as the notebook) ----------------
class MLP(nn.Module):
    def __init__(self, d_in, n_cls=N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_cls))

    def forward(self, x):
        return self.net(x)


class LSTMNet(nn.Module):
    def __init__(self, d_in=N_MFCC, hidden=128, layers=2, n_cls=N_CLASSES, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_cls))

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.head(h_n[-1])


class AttentionPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))

    def forward(self, h):
        w = torch.softmax(self.score(h).squeeze(-1), dim=1)
        return (h * w.unsqueeze(-1)).sum(dim=1), w


class BiGRUAttn(nn.Module):
    def __init__(self, d_in=N_MFCC, hidden=128, layers=2, n_cls=N_CLASSES, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(d_in, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.attn = AttentionPool(2 * hidden)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_cls))

    def forward(self, x):
        out, _ = self.gru(x)
        ctx, _ = self.attn(out)
        return self.head(ctx)


class CRNN(nn.Module):
    def __init__(self, n_mels=N_MELS, hidden=128, n_cls=N_CLASSES):
        super().__init__()
        def block(c_in, c_out, pool):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                                 nn.MaxPool2d(pool), nn.Dropout(0.1))
        self.cnn = nn.Sequential(block(1, 32, (2, 2)), block(32, 64, (2, 2)),
                                 block(64, 128, (4, 1)), block(128, 128, (4, 1)))
        self.gru = nn.GRU(128 * (n_mels // 64), hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * hidden, n_cls))

    def forward(self, x):
        x = self.cnn(x.unsqueeze(1))
        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).reshape(b, t, c * f)
        out, _ = self.gru(x)
        return self.head(out.mean(dim=1))


# display name -> (weights file, input kind, constructor), best model first
SPECS = {
    'CRNN (log-mel)':      ('crnn',       'mel',   lambda: CRNN()),
    'BiGRU + Attention':   ('bigru_attn', 'seq',   lambda: BiGRUAttn()),
    'MLP (averaged MFCC)': ('mlp',        'stats', lambda: MLP(2 * N_MFCC)),
    'LSTM':                ('lstm',       'seq',   lambda: LSTMNet()),
}
MODELS = {}
for name, (key, kind, make) in SPECS.items():
    m = make()
    m.load_state_dict(torch.load(os.path.join(RESULTS, f'{key}.pt'), map_location='cpu'))
    MODELS[name] = (m.eval(), kind)

res = pd.read_csv(os.path.join(RESULTS, 'results.csv'))
ACC = {r['Model']: r['Song acc (soft vote)'] for _, r in res.iterrows()}


@torch.no_grad()
def classify(path, model_name):
    if not path:
        return {}, 'Upload a song or pick an example first.'
    y, _ = librosa.load(path, sr=SR, mono=True, duration=120)   # first 2 minutes at most
    if len(y) < SEG_LEN:
        y = np.pad(y, (0, SEG_LEN - len(y)))
    feats = [segment_features(s) for s in split_segments(y)]
    mfcc = np.stack([f[0] for f in feats])
    mel = np.stack([f[1] for f in feats])
    model, kind = MODELS[model_name]
    probs = torch.softmax(model(torch.from_numpy(prepare(kind, mfcc, mel))), dim=1).numpy()
    votes = np.bincount(probs.argmax(1), minlength=N_CLASSES)
    top = probs.mean(axis=0).argmax()
    info = (f'**{GENRES[top]}**: {len(feats)} three-second segments analysed; '
            f'{votes[top]} of {len(feats)} segments voted {GENRES[top]}.')
    return {g: float(p) for g, p in zip(GENRES, probs.mean(axis=0))}, info


examples = sorted(glob.glob(os.path.join(SONGS, '*.wav')))
table = '\n'.join(f'| {n} | {ACC.get(n, float("nan")):.1%} |' for n in SPECS)

with gr.Blocks(title='Music Genre Classifier') as demo:
    gr.Markdown('# Music Genre Classification using Sequential Audio Features\n'
                'Upload a song. It is cut into 3-second segments, every segment is classified, '
                'and the probabilities are averaged into one prediction for the whole song.')
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(type='filepath', label='Song (wav or mp3)')
            model_name = gr.Dropdown(list(SPECS), value='CRNN (log-mel)', label='Model')
            btn = gr.Button('Classify', variant='primary')
            if examples:
                gr.Examples(examples=[[p] for p in examples], inputs=[audio],
                            label='Test-set songs (never seen in training)')
        with gr.Column():
            label = gr.Label(num_top_classes=5, label='Predicted genre')
            info = gr.Markdown()
            gr.Markdown('**Test accuracy per song (150 unseen songs)**\n\n| Model | Accuracy |\n|---|---|\n' + table)
    btn.click(classify, inputs=[audio, model_name], outputs=[label, info])

if __name__ == '__main__':
    demo.launch(server_name='127.0.0.1', server_port=7860, inbrowser=True)
