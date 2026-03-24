from __future__ import annotations

from dataclasses import dataclass

from flask import Flask, jsonify, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class PredictionResult:
    sentiment: str
    confidence: float
    scores: dict[str, float]


class SentimentAnalyzer:
    def __init__(self) -> None:
        self.pipeline = Pipeline(
            [
                ("vectorizer", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
        self._train()

    def _train(self) -> None:
        samples = [
            ("I absolutely love this product, it is fantastic and useful.", "positive"),
            ("The movie was brilliant, emotional, and beautifully made.", "positive"),
            ("This service exceeded my expectations in every way.", "positive"),
            ("I am very happy with the results and the support team.", "positive"),
            ("The experience was smooth, pleasant, and surprisingly good.", "positive"),
            ("What a wonderful day, everything feels exciting and inspiring.", "positive"),
            ("The interface is clean, fast, and easy to use.", "positive"),
            ("I hate this item, it is broken and disappointing.", "negative"),
            ("The food was cold, bland, and overpriced.", "negative"),
            ("This was a terrible experience and I want a refund.", "negative"),
            ("The app keeps crashing and makes me frustrated.", "negative"),
            ("Customer support was rude and completely unhelpful.", "negative"),
            ("I am unhappy with the quality and performance.", "negative"),
            ("This is the worst purchase I have made this year.", "negative"),
            ("The meeting happened as scheduled and covered the agenda.", "neutral"),
            ("The package arrived this afternoon at the front desk.", "neutral"),
            ("I have completed the report and sent it to the team.", "neutral"),
            ("The phone is available in black, blue, and silver.", "neutral"),
            ("We discussed the timeline and assigned the tasks.", "neutral"),
            ("The store opens at 9 AM and closes at 8 PM.", "neutral"),
            ("The update includes bug fixes and performance changes.", "neutral"),
        ]
        texts = [text for text, _ in samples]
        labels = [label for _, label in samples]
        self.pipeline.fit(texts, labels)

    def predict(self, text: str) -> PredictionResult:
        probabilities = self.pipeline.predict_proba([text])[0]
        labels = self.pipeline.named_steps["classifier"].classes_
        scores = {label: float(score) for label, score in zip(labels, probabilities)}
        sentiment = max(scores, key=scores.get)
        return PredictionResult(
            sentiment=sentiment,
            confidence=scores[sentiment],
            scores=scores,
        )


app = Flask(__name__)
analyzer = SentimentAnalyzer()


@app.get("/")
def index() -> str:
    return render_template("index.html")


@app.post("/predict")
def predict() -> tuple[dict[str, object], int] | tuple[object, int]:
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Please enter some text to analyze."}), 400

    result = analyzer.predict(text)
    return (
        jsonify(
            {
                "sentiment": result.sentiment,
                "confidence": round(result.confidence, 4),
                "scores": {label: round(score, 4) for label, score in result.scores.items()},
            }
        ),
        200,
    )


if __name__ == "__main__":
    app.run(debug=True)
