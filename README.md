# Keystroke Dynamics Authentication Using an Artificial Neural Network

Identify a person by **how** they type, not just **what** they type. This project trains a feed-forward ANN (TensorFlow/Keras) on the CMU Keystroke Dynamics Benchmark to recognise 51 users from the timing of a single password-typing attempt, and includes a Streamlit app that accepts or rejects simulated logins.

Built as a CIE-II activity for the subject *Artificial Neural Networks*, Department of Artificial Intelligence and Data Science, Zeal College of Engineering and Research, Pune.

## How it works

When a user types a password, the time each key is held down and the gaps between keys form a rhythm that is hard to copy. The model takes 31 timing features and outputs a probability for each of the 51 users.

- **Identification:** the user with the highest probability is the prediction.
- **Authentication:** a login claimed for user *U* is accepted if the model's probability for *U* is at least a chosen threshold.

## Dataset

[CMU Keystroke Dynamics Benchmark Data Set](https://www.cs.cmu.edu/~keystroke/) (`DSL-StrongPasswordData.csv`).

- 51 users, each typed the same password (`.tie5Roanl`) 400 times over 8 sessions
- 20,400 rows and 34 columns: `subject` (label), `sessionIndex`, `rep`, and 31 timing features
- Feature types: `H.` (hold time), `DD.` (key-down to key-down), `UD.` (key-up to key-down)

Citation: K. S. Killourhy and R. A. Maxion, "Comparing Anomaly-Detection Algorithms for Keystroke Dynamics," *Proc. IEEE/IFIP International Conference on Dependable Systems and Networks (DSN-09)*, 2009, pp. 125-134.

## Model

```
Input (31) -> Dense(128, ReLU) -> BatchNorm -> Dropout(0.3)
           -> Dense(64, ReLU)  -> BatchNorm -> Dropout(0.3)
           -> Dense(51, Softmax)
```

- Optimiser: Adam (learning rate 0.001), loss: sparse categorical cross-entropy
- Batch size 64, up to 100 epochs, 15% validation split, early stopping (patience 10)
- Features standardised with `StandardScaler` fitted on the training set only
- Split: stratified 80/20 (16,320 train, 4,080 test, `random_state=42`)

## Results

| Evaluation | Result |
|---|---|
| Test accuracy, random 80/20 split (128-64 model) | 93.41% |
| Macro and weighted precision / recall / F1 | 0.93 |
| 256-128 model, mean over 3 seeds | 93.41% ± 0.39 |
| Equal Error Rate (EER) | 1.22% (threshold 0.018) |
| **Session-based accuracy** (train sessions 1-6, test sessions 7-8) | **53.82%** |

Hyperparameter comparison (random split, single run each):

| Configuration | Test accuracy |
|---|---|
| Baseline (128-64, dropout 0.3) | 93.41% |
| Bigger (256-128) | 93.63% |
| Low dropout (0.2) | 92.92% |
| Small learning rate (0.0005) | 93.19% |
| Small network (64-32) | 92.28% |

### How to read these numbers

The random split is optimistic because samples from the same typing session appear in both training and test data. The session-based test is more realistic: the model must recognise users on days it has not seen, and accuracy drops to 53.82% (random guessing over 51 users would be about 2%). The EER is computed from the model's probability for every user on every test sample (each genuine score is compared with 50 impostor scores), so it is also favourable and should be read together with the session-based result.

## Project structure

```
.
├── keystroke_dynamic.ipynb     # training, evaluation, EER and session-based test (Google Colab)
├── app.py                      # Streamlit demo
├── keystroke_ann.keras         # trained model
├── scaler.pkl                  # fitted StandardScaler
├── label_encoder.pkl           # fitted LabelEncoder (user IDs)
├── DSL-StrongPasswordData.csv  # dataset (download from the CMU link above)
├── requirements.txt
└── README.md
```

## Setup and run

```bash
git clone https://github.com/Kunal-Arun-Patil/<repo-name>.git
cd <repo-name>

python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. Keep `app.py`, `keystroke_ann.keras`, `scaler.pkl`, `label_encoder.pkl` and `DSL-StrongPasswordData.csv` in the same folder.

### Using the demo

1. Pick a **claimed user** in the sidebar.
2. Choose whether the typist is the **genuine user** or an **impostor**.
3. Set the **acceptance threshold** (higher is stricter).
4. Press **Simulate login attempt** to see the match score, the accept/reject decision and the model's top 5 guesses.

Moving the threshold shows the trade-off: a stricter threshold lets fewer impostors in (lower FAR) but rejects more genuine users (higher FRR).

### Retraining

Open `keystroke_dynamic.ipynb` in Google Colab or Jupyter, run all cells, and download the regenerated `keystroke_ann.keras`, `scaler.pkl` and `label_encoder.pkl`.

## Screenshots

Add your screenshots to an `images/` folder and they will show here.

![Genuine login accepted](images/demo_genuine.png)
![Impostor rejected](images/demo_impostor.png)

## Troubleshooting

- **`Unrecognized keyword arguments passed to Dense: {'quantization_config': None}`** when loading the model: the model was saved with a newer Keras than the one installed locally. Run `pip install --upgrade keras tensorflow`, or retrain locally.
- **scikit-learn warning when loading `scaler.pkl` or `label_encoder.pkl`:** run `pip install --upgrade scikit-learn joblib`.

## Limitations

- One fixed password and 51 users; a new user cannot be added without retraining.
- The demo replays recorded dataset rows, some of which were used for training, so it looks better than the held-out test results. Use the table above for real performance.
- Accuracy falls sharply on unseen sessions (53.82%).

## Future work

- Capture live keystrokes (for example with `pynput` or browser key events) with an enrolment step, so new users can register and be verified with a per-user model.
- Use the session-based split as the main evaluation, retrain as new sessions arrive, and add explainability (for example SHAP) to show which timing features matter most.

## Author

Kunal Patil, B.Tech AI & Data Science, Zeal College of Engineering and Research, Pune
[GitHub](https://github.com/Kunal-Arun-Patil) | [LinkedIn](https://www.linkedin.com/in/kunal-patil-551608332)
