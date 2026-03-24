# Sentiment Analysis Using NLP

This project provides a simple sentiment analysis web app with:

- A Flask backend
- An NLP pipeline built with `TfidfVectorizer` and `LogisticRegression`
- A browser UI for entering text and viewing sentiment predictions

## Run

```bash
python3 app.py
```

Then open `http://127.0.0.1:5000`.

## API

Send a `POST` request to `/predict` with JSON:

```json
{
  "text": "This app is clean and easy to use."
}
```
