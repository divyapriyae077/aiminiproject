
# Single-file app with multi-mode fallback
import sys
import threading
import os
import argparse

# Try to import GUI libraries; if not available, we'll fallback
try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    TK_AVAILABLE = True
except Exception:
    TK_AVAILABLE = False

# Try Flask as a web fallback
try:
    from flask import Flask, request, render_template_string, redirect, url_for
    FLASK_AVAILABLE = True
except Exception:
    FLASK_AVAILABLE = False

# Try ML libraries
try:
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
    import joblib
    ML_AVAILABLE = True
except Exception as e:
    ML_AVAILABLE = False
    _ML_IMPORT_ERROR = str(e)
else:
    _ML_IMPORT_ERROR = None

# -------------------- Demo dataset --------------------
DEMO_DATA = [
    ("Win a $1000 Walmart gift card now", "spam"),
    ("Lowest price for cheap meds, buy now", "spam"),
    ("Meeting at 10am tomorrow, please confirm", "ham"),
    ("Can you review the attached report?", "ham"),
    ("You have been selected for a prize", "spam"),
    ("Lunch at 1?", "ham"),
]

# -------------------- Model container --------------------
class SpamModel:
    def __init__(self):
        self.pipeline = None

    def train(self, texts, labels, test_size=0.2, random_state=42):
        if not ML_AVAILABLE:
            raise RuntimeError(f"Missing ML libraries: {_ML_IMPORT_ERROR}")
        X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=test_size, random_state=random_state)
        self.pipeline = make_pipeline(TfidfVectorizer(stop_words='english', max_df=0.9), MultinomialNB())
        self.pipeline.fit(X_train, y_train)
        preds = self.pipeline.predict(X_test)
        metrics = {
            'accuracy': float(accuracy_score(y_test, preds)),
            'precision': float(precision_score(y_test, preds, pos_label='spam', zero_division=0)),
            'recall': float(recall_score(y_test, preds, pos_label='spam', zero_division=0)),
            'report': classification_report(y_test, preds)
        }
        return metrics

    def predict(self, text):
        if self.pipeline is None:
            raise RuntimeError("Model not trained or loaded")
        return self.pipeline.predict([text])[0]

    def save(self, path):
        if not ML_AVAILABLE:
            raise RuntimeError(f"Missing ML libraries: {_ML_IMPORT_ERROR}")
        joblib.dump(self.pipeline, path)

    def load(self, path):
        if not ML_AVAILABLE:
            raise RuntimeError(f"Missing ML libraries: {_ML_IMPORT_ERROR}")
        self.pipeline = joblib.load(path)

# -------------------- Tkinter GUI (same as before, but guarded) --------------------
class TkSpamApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Email Spam Detector - Mini Project (Tkinter)")
        self.geometry("880x640")
        self.resizable(True, True)

        self.model = SpamModel()
        self.dataset_path = None
        self._build_ui()

    def _build_ui(self):
        frm_top = ttk.Frame(self, padding=12)
        frm_top.pack(side=tk.TOP, fill=tk.X)

        btn_load = ttk.Button(frm_top, text="Load CSV Dataset", command=self.load_csv)
        btn_load.grid(row=0, column=0, padx=6)

        btn_demo = ttk.Button(frm_top, text="Use Built-in Demo Data", command=self.use_demo)
        btn_demo.grid(row=0, column=1, padx=6)

        btn_train = ttk.Button(frm_top, text="Train Model", command=self.train_model)
        btn_train.grid(row=0, column=2, padx=6)

        btn_save = ttk.Button(frm_top, text="Save Model", command=self.save_model)
        btn_save.grid(row=0, column=3, padx=6)

        btn_load_model = ttk.Button(frm_top, text="Load Model", command=self.load_model)
        btn_load_model.grid(row=0, column=4, padx=6)

        mid_paned = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        mid_paned.pack(fill=tk.BOTH, expand=True, padx=12, pady=8)

        left_frame = ttk.Labelframe(mid_paned, text="Dataset preview / Messages", width=420)
        self.txt_messages = tk.Text(left_frame, wrap=tk.WORD, height=25)
        self.txt_messages.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        mid_paned.add(left_frame)

        right_frame = ttk.Labelframe(mid_paned, text="Model & Predict", width=420)
        lbl = ttk.Label(right_frame, text="Enter email content to classify:")
        lbl.pack(anchor='w', padx=6, pady=(6,0))

        self.txt_input = tk.Text(right_frame, height=8)
        self.txt_input.pack(fill=tk.X, padx=6, pady=6)

        btn_predict = ttk.Button(right_frame, text="Predict", command=self.predict_text)
        btn_predict.pack(padx=6, pady=(0,6), anchor='w')

        self.lbl_prediction = ttk.Label(right_frame, text="Prediction: (model not loaded)")
        self.lbl_prediction.pack(anchor='w', padx=6)

        sep = ttk.Separator(right_frame, orient='horizontal')
        sep.pack(fill='x', pady=8, padx=6)

        metrics_frame = ttk.Frame(right_frame)
        metrics_frame.pack(fill='both', expand=True, padx=6, pady=6)

        self.lbl_accuracy = ttk.Label(metrics_frame, text="Accuracy: N/A")
        self.lbl_accuracy.pack(anchor='w')
        self.lbl_precision = ttk.Label(metrics_frame, text="Precision: N/A")
        self.lbl_precision.pack(anchor='w')
        self.lbl_recall = ttk.Label(metrics_frame, text="Recall: N/A")
        self.lbl_recall.pack(anchor='w')

        mid_paned.add(right_frame)

        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN, anchor='w')
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        if not ML_AVAILABLE:
            self.write_message("WARNING: ML libraries missing. Install scikit-learn, pandas, joblib to enable training/prediction.")

    def write_message(self, text):
        self.txt_messages.insert(tk.END, text + "\n")
        self.txt_messages.see(tk.END)

    def set_status(self, text):
        self.status_var.set(text)

    def load_csv(self):
        path = filedialog.askopenfilename(title="Select dataset CSV", filetypes=[("CSV files","*.csv"), ("All files","*.*")])
        if not path:
            return
        try:
            if not ML_AVAILABLE:
                raise RuntimeError("Missing pandas/scikit-learn: {}".format(_ML_IMPORT_ERROR))
            df = pd.read_csv(path)
            if 'text' not in df.columns or 'label' not in df.columns:
                messagebox.showerror("Invalid CSV", "CSV must contain 'text' and 'label' columns")
                return
            self.dataset = df[['text', 'label']].dropna().reset_index(drop=True)
            self.dataset_path = path
            self.write_message(f"Loaded dataset from {path} — {len(self.dataset)} rows")
            preview = self.dataset.head(5).to_string(index=False)
            self.write_message("Preview:\n" + preview)
        except Exception as e:
            messagebox.showerror("Load error", str(e))
            self.write_message(f"Failed to load CSV: {e}")

    def use_demo(self):
        if ML_AVAILABLE:
            self.dataset = pd.DataFrame(DEMO_DATA, columns=['text', 'label'])
        else:
            self.dataset = None
        self.dataset_path = None
        self.write_message("Using built-in demo dataset ({} rows)".format(len(DEMO_DATA)))
        if ML_AVAILABLE and self.dataset is not None:
            self.write_message(self.dataset.to_string(index=False))

    def train_model(self):
        if not ML_AVAILABLE:
            messagebox.showerror("Missing libraries", "scikit-learn / pandas / joblib are not installed.\nInstall them using: pip install scikit-learn pandas joblib")
            return
        if not hasattr(self, 'dataset') or self.dataset is None or len(self.dataset) < 2:
            messagebox.showwarning("No dataset", "Please load a CSV with columns 'text' and 'label' or use demo data.")
            return
        threading.Thread(target=self._train_worker, daemon=True).start()

    def _train_worker(self):
        try:
            self.set_status("Training model...")
            texts = self.dataset['text'].astype(str).tolist()
            labels = self.dataset['label'].astype(str).tolist()
            metrics = self.model.train(texts, labels)
            self.set_status("Training completed")
            self.write_message("Training finished — metrics:\nAccuracy: {accuracy:.3f}\nPrecision: {precision:.3f}\nRecall: {recall:.3f}\nReport:\n{report}".format(**metrics))
            self.lbl_accuracy.config(text=f"Accuracy: {metrics['accuracy']:.3f}")
            self.lbl_precision.config(text=f"Precision: {metrics['precision']:.3f}")
            self.lbl_recall.config(text=f"Recall: {metrics['recall']:.3f}")
            self.lbl_prediction.config(text="Prediction: (model trained)")
        except Exception as e:
            self.set_status("Training failed")
            messagebox.showerror("Training error", str(e))
            self.write_message(f"Training error: {e}")

    def save_model(self):
        if not ML_AVAILABLE:
            messagebox.showerror("Missing joblib", "Install joblib: pip install joblib")
            return
        if self.model.pipeline is None:
            messagebox.showwarning("No model", "Train a model first or load one before saving.")
            return
        path = filedialog.asksaveasfilename(defaultextension='.pkl', filetypes=[('Pickle','*.pkl'), ('All files','*.*')])
        if not path:
            return
        try:
            self.model.save(path)
            self.write_message(f"Model saved to {path}")
            self.set_status(f"Model saved: {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Save error", str(e))
            self.write_message(f"Failed to save model: {e}")

    def load_model(self):
        if not ML_AVAILABLE:
            messagebox.showerror("Missing joblib", "Install joblib: pip install joblib")
            return
        path = filedialog.askopenfilename(title="Load model", filetypes=[('Pickle','*.pkl'), ('All files','*.*')])
        if not path:
            return
        try:
            self.model.load(path)
            self.write_message(f"Model loaded from {path}")
            self.lbl_prediction.config(text="Prediction: (model loaded)")
            self.set_status(f"Model loaded: {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Load error", str(e))
            self.write_message(f"Failed to load model: {e}")

    def predict_text(self):
        text = self.txt_input.get('1.0', tk.END).strip()
        if not text:
            messagebox.showwarning("Empty", "Please type or paste the email text to classify.")
            return
        try:
            pred = self.model.predict(text)
            self.lbl_prediction.config(text=f"Prediction: {pred.upper()}")
            self.write_message(f"Predicted: {pred} — for text preview: {text[:80]!r}")
        except Exception as e:
            messagebox.showerror("Prediction error", str(e))
            self.write_message(f"Prediction failed: {e}")

# -------------------- Flask Web UI (simple) --------------------
FLASK_TEMPLATE = """
<!doctype html>
<title>Email Spam Detector</title>
<h1>Email Spam Detector - Web UI</h1>
<form method=post action="/train" enctype="multipart/form-data">
  <p>Upload CSV (columns: text,label): <input type=file name=csvfile></p>
  <p><button type=submit>Upload & Train</button></p>
</form>
<hr>
<form method=post action="/predict">
  <p>Enter email text to classify:</p>
  <textarea name=text rows=6 cols=80></textarea><br>
  <button type=submit>Predict</button>
</form>
<hr>
<div>{{ message|safe }}</div>
"""

class FlaskAppWrapper:
    def __init__(self, port=5000):
        self.app = Flask(__name__)
        self.model = SpamModel()
        self.message = ''
        self.port = port
        self._setup_routes()

    def _setup_routes(self):
        @self.app.route('/', methods=['GET'])
        def index():
            return render_template_string(FLASK_TEMPLATE, message=self.message)

        @self.app.route('/train', methods=['POST'])
        def train():
            if 'csvfile' not in request.files or request.files['csvfile'].filename == '':
                self.message = '<p style="color:orange">No file uploaded — using demo data for training.</p>'
                df = pd.DataFrame(DEMO_DATA, columns=['text', 'label']) if ML_AVAILABLE else None
            else:
                file = request.files['csvfile']
                try:
                    df = pd.read_csv(file)
                except Exception as e:
                    self.message = f'<p style="color:red">Failed to read CSV: {e}</p>'
                    return redirect(url_for('index'))
                if 'text' not in df.columns or 'label' not in df.columns:
                    self.message = '<p style="color:red">CSV must contain text and label columns.</p>'
                    return redirect(url_for('index'))
            if not ML_AVAILABLE:
                self.message = f'<p style="color:red">ML libraries missing: {_ML_IMPORT_ERROR}</p>'
                return redirect(url_for('index'))
            texts = df['text'].astype(str).tolist()
            labels = df['label'].astype(str).tolist()
            metrics = self.model.train(texts, labels)
            self.message = f'<pre>Training finished\nAccuracy: {metrics["accuracy"]:.3f}\nPrecision: {metrics["precision"]:.3f}\nRecall: {metrics["recall"]:.3f}\n\n{metrics["report"]}</pre>'
            return redirect(url_for('index'))

        @self.app.route('/predict', methods=['POST'])
        def predict():
            text = request.form.get('text','').strip()
            if not text:
                self.message = '<p style="color:orange">No text provided for prediction.</p>'
                return redirect(url_for('index'))
            try:
                pred = self.model.predict(text)
                self.message = f'<p>Prediction: <strong>{pred.upper()}</strong></p>'
            except Exception as e:
                self.message = f'<p style="color:red">Prediction failed: {e}</p>'
            return redirect(url_for('index'))

    def run(self):
        print(f"Starting Flask web UI on http://127.0.0.1:{self.port}")
        self.app.run(port=self.port)

# -------------------- Console fallback --------------------
def console_app():
    print("Running in console mode. This provides minimal interaction if GUI libraries are missing.")
    model = SpamModel()
    dataset = None
    while True:
        print('\nOptions:')
        print(' 1) Use built-in demo dataset')
        print(' 2) Load CSV (text,label)')
        print(' 3) Train model')
        print(' 4) Save model')
        print(' 5) Load model')
        print(' 6) Predict sample text')
        print(' 7) Run automated tests')
        print(' 0) Quit')
        choice = input('Choose: ').strip()
        if choice == '1':
            if not ML_AVAILABLE:
                print('ML libraries missing. Install scikit-learn, pandas, joblib to use demo dataset for training.')
            else:
                dataset = pd.DataFrame(DEMO_DATA, columns=['text','label'])
                print('Loaded demo dataset')
        elif choice == '2':
            path = input('CSV path: ').strip()
            try:
                df = pd.read_csv(path)
                if 'text' not in df.columns or 'label' not in df.columns:
                    print("CSV must contain 'text' and 'label' columns")
                else:
                    dataset = df[['text','label']].dropna().reset_index(drop=True)
                    print(f'Loaded dataset: {len(dataset)} rows')
            except Exception as e:
                print('Failed to load CSV:', e)
        elif choice == '3':
            if not ML_AVAILABLE:
                print('ML libraries missing:', _ML_IMPORT_ERROR)
                continue
            if dataset is None or len(dataset) < 2:
                print('Please load a dataset first (demo or CSV)')
                continue
            texts = dataset['text'].astype(str).tolist()
            labels = dataset['label'].astype(str).tolist()
            metrics = model.train(texts, labels)
            print('Training finished')
            print('Accuracy: {:.3f}'.format(metrics['accuracy']))
            print('Precision: {:.3f}'.format(metrics['precision']))
            print('Recall: {:.3f}'.format(metrics['recall']))
            print(metrics['report'])
        elif choice == '4':
            path = input('Save path (.pkl): ').strip()
            try:
                model.save(path)
                print('Saved model to', path)
            except Exception as e:
                print('Save failed:', e)
        elif choice == '5':
            path = input('Load path (.pkl): ').strip()
            try:
                model.load(path)
                print('Model loaded')
            except Exception as e:
                print('Load failed:', e)
        elif choice == '6':
            text = input('Enter text to classify: ').strip()
            try:
                pred = model.predict(text)
                print('Prediction:', pred)
            except Exception as e:
                print('Prediction failed:', e)
        elif choice == '7':
            run_tests()
        elif choice == '0':
            break
        else:
            print('Unknown option')

# -------------------- Basic tests (added as requested) --------------------
def run_tests():
    print('Running basic tests...')
    m = SpamModel()
    if not ML_AVAILABLE:
        print('SKIPPING tests: ML libs missing:', _ML_IMPORT_ERROR)
        return
    df = pd.DataFrame(DEMO_DATA, columns=['text','label'])
    texts = df['text'].tolist()
    labels = df['label'].tolist()
    metrics = m.train(texts, labels, test_size=0.5, random_state=1)
    print('Train metrics:', metrics)
    # Quick predictions
    examples = [
        ("Free prize, click here", 'spam'),
        ("Can we meet tomorrow for lunch?", 'ham')
    ]
    for txt, expected in examples:
        pred = m.predict(txt)
        print(f"Text: {txt!r} => Pred: {pred} (expected: {expected})")

# -------------------- Entrypoint and auto-selection --------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['tk','flask','console','auto'], default='auto', help='Force mode')
    parser.add_argument('--port', type=int, default=5000, help='Flask port')
    args = parser.parse_args()

    mode = args.mode
    if mode == 'auto':
        if TK_AVAILABLE:
            mode = 'tk'
        elif FLASK_AVAILABLE:
            mode = 'flask'
        else:
            mode = 'console'

    if mode == 'tk':
        if not TK_AVAILABLE:
            print('Tkinter not available in this environment. To enable GUI, install python3-tk or use a Python build that includes Tk support.')
            print('Falling back to console mode.')
            console_app()
            return
        app = TkSpamApp()
        app.mainloop()
    elif mode == 'flask':
        if not FLASK_AVAILABLE:
            print('Flask is not installed. Install it with: pip install flask')
            print('Falling back to console mode.')
            console_app()
            return
        if not ML_AVAILABLE:
            print('Warning: ML libraries missing. Training/prediction will not work until you install scikit-learn, pandas, joblib.')
        wrapper = FlaskAppWrapper(port=args.port)
        # Run Flask in the main thread (suitable for local dev)
        wrapper.run()
    else:
        console_app()

if __name__ == '__main__':
    main()


# Short troubleshooting notes (printed if tkinter missing):
# - Linux (Debian/Ubuntu): sudo apt install python3-tk
# - Fedora: sudo dnf install python3-tkinter
# - macOS/Windows: use the official CPython installer that includes Tk support
# - If you are in a headless server / CI / sandbox (no display), neither Tkinter nor Flask (with browser) may be useful.
#   In that case run the script with --mode console to interact via terminal, or run on a local machine with GUI support.
