# Banking Intent Assistant — Replit Demo

A simple demonstration web application built with Streamlit. It classifies short banking requests into 30 categories and displays the detected intent, confidence score, and selected model.

## Quick Start on Replit

1. Visit https://replit.com/ and sign in.
2. Create a new Repl using the **Python** template.
3. Upload the contents of this ZIP archive (or extract the archive and upload the files while preserving the folder structure).
4. Replit should install the dependencies from `requirements.txt`. If it does not, open the Shell and run:
   ```bash
   pip install -r requirements.txt
   ```
5. Click **Run**. The application will open in the Webview.

## Project Structure

- `app.py` — Streamlit chat interface.
- `src/assistant.py` — demonstration TF-IDF + Logistic Regression classifier and rule-based classifier.
- `requirements.txt` — project dependencies.
- `.replit` — application launch command.

## Integrating Your Research Code

This archive is a runnable starter project, not an exact packaging of all source modules mentioned in your message. To integrate your `data.py`, `rules.py`, `classical.py`, `neural.py`, `transformer.py`, `metrics.py`, `stats.py`, `mcdm.py`, `human_eval.py`, and `run_experiments.py` modules, add them to the project and replace the demonstration logic in `src/assistant.py` with calls to your trained models.

## Important Notice

This is an educational prototype. The built-in examples are synthetic and are intended only to demonstrate the interface. The application is not connected to banking systems, cannot access accounts, and cannot make payments. Do not enter real card numbers, passwords, PINs, IBANs, or personal data. Before any real-world use, proper quality evaluation, security controls, data protection, and integration through official banking APIs would be required.
