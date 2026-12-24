# CodeAlpha Artificial Intelligence

Artificial Intelligence and Machine Learning tasks and projects completed during
the CodeAlpha Internship Program.

## Music Generation with an LSTM

A small LSTM that learns note/chord sequences from MIDI files and generates new
music, rendered back to a playable `.mid` file.

### Project layout

```
.
├── preprocess.py        # MIDI files -> data/notes.pkl
├── train.py             # notes.pkl -> models/music_model.keras + vocabulary.pkl
├── generate_music.py    # model + notes -> output/generated_notes.pkl
├── midi_player.py       # generated_notes.pkl -> output/generated_music.mid
├── model.py             # LSTM architecture
├── paths.py             # shared, repo-relative file locations
└── data/                # put your .mid/.midi files here
```

### Setup

Requires Python 3.9 or newer (developed and tested on Python 3.11).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If you do not need GPU support, `pip install tensorflow-cpu` is a smaller
alternative to `tensorflow`.

### Usage

```bash
# 1. Put .mid/.midi files in data/, then extract tokens
python preprocess.py

# 2. Train the model
python train.py

# 3. Generate new music
python generate_music.py --seed 42 --temperature 1.0

# 4. Render the result to MIDI
python midi_player.py
```

Every script accepts `--help`. Useful options include `--epochs`, `--batch-size`,
`--sequence-length`, `--val-split`, `--length`, `--temperature`, and `--seed`.

### Outputs

| File | Contents |
| --- | --- |
| `data/notes.pkl` | Tokenized notes/chords extracted from the MIDI dataset. |
| `models/music_model.keras` | Trained Keras model. |
| `models/vocabulary.pkl` | Token vocabulary; must match the model. |
| `output/generated_notes.pkl` | Tokens produced by `generate_music.py`. |
| `output/generated_music.mid` | Playable MIDI file. |

### Token format

- **Notes** are pitch names: `C4`, `F#5`, `B-3` (`-` means flat).
- **Chords** are dot-joined pitch names: `C4.E4.G4`.

Keeping the octave in the token preserves voicing and register when the MIDI is
rendered.

### Dataset

Place `.mid`/`.midi` files in `data/` (subfolders are searched, extensions are
matched case-insensitively). Classical, piano, or instrumental MIDI works best;
use several files for better results. Datasets and generated artifacts are
git-ignored — see `.gitignore`.

> **Security note:** `notes.pkl`, `vocabulary.pkl`, and `.keras` files are loaded
> with `pickle`/Keras, which can execute arbitrary code. Only open artifacts that
> you generated yourself or obtained from a trusted source.

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

### License

MIT — see [LICENSE](LICENSE).
