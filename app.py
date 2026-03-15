from flask import Flask, render_template, request
import whisper
import os
from textblob import TextBlob

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = whisper.load_model("base")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/transcribe", methods=["POST"])
def transcribe():

    file = request.files["audio"]

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    result = model.transcribe(filepath)

    text = result["text"]

    # Sentiment Analysis
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity

    if polarity > 0:
        sentiment = "Positive 😊"
    elif polarity < 0:
        sentiment = "Negative 😔"
    else:
        sentiment = "Neutral 😐"

    return render_template("index.html",
                           transcription=text,
                           sentiment=sentiment)

if __name__ == "__main__":
    app.run(debug=True)