# Music Genre Classification using Sequential Audio Features

Deep Learning final project (topic 6), Alexandria National University, 2026–2027.
Haneen Hamed (2204151) and Seif Eldin Mansour (2204168). Supervisors: Dr. Fatma Hossam and Eng. Ranim Mohareb.

**Final model:** a CRNN (CNN + bidirectional GRU) on log-mel spectrograms. It classifies 84.1% of 3-second segments and 88.0% of 150 unseen test songs correctly across 10 GTZAN genres.

## Start here

| File | What it is |
|---|---|
| `Music_Genre_Classification_Final.ipynb` | **The complete project in one notebook**: problem, dataset, preprocessing, models, training curves, evaluation, ablation, sample predictions, new-song testing, live demo, conclusions. Saved with all outputs. |
| `Music_Genre_Classification_Final.html` | The same notebook as a web page. Opens in any browser, no Python needed. |
| `Music_Genre_Classification_Report.pdf` | The written report. |
| `start_demo.bat` | Double-click to open the offline demo at http://127.0.0.1:7860. |

## Setup on a new computer

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Then download the GTZAN dataset from Kaggle (*GTZAN Dataset - Music Genre Classification*) and put its `Data` folder in `data/`, so the clips are in `data/Data/genres_original/`. The first run of the notebook extracts the audio features (a few minutes) and caches them in `outputs/`.

## Run the notebook

1. Open `Music_Genre_Classification_Final.ipynb` in VS Code and select the `.venv` kernel.
2. Click **Run All**. With `RETRAIN = False` (the default) it loads the trained weights from `results/` and runs in a few minutes on a normal laptop.
3. To test a new song, copy an MP3 or WAV file into `new songs/` and re-run section 10, or upload it in the demo in section 11.

To retrain from scratch, set `RETRAIN = True` and run on Kaggle with a GPU and the *GTZAN Dataset - Music Genre Classification* dataset added.

## Folders

| Folder / file | Contents |
|---|---|
| `results/` | Trained weights (`*.pt`), normalisation statistics, training histories, result tables (including the ablation, `ablation_*.csv`) and all figures |
| `ablation/ablation.ipynb` | The ablation study (6 variants × 3 seeds, run on a Kaggle GPU). Its result tables are `results/ablation_*.csv` |
| `new songs/` | Songs from outside GTZAN used to test on unseen, unlabeled data |
| `demo_songs/` | One test-set song per genre, used for the sample predictions and the demo |
| `data/` | The GTZAN dataset |
| `outputs/` | Cached audio features (`features.npz`) so feature extraction runs only once |
| `app.py` | The standalone demo (used by `start_demo.bat`) |
