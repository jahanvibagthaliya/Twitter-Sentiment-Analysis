from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load pickle model, tfidf, and label encoder
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("vectorizer.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict_page')
def predict_page():
    return render_template('predict.html')


@app.route('/predict', methods=['POST'])
def predict():
    entity = request.form['entity']
    tweet = request.form['tweet']

    # Combine entity + tweet (same as training)
    final_text = "Entity: " + entity + " | Tweet: " + tweet
    
    # Vectorize
    vector = tfidf.transform([final_text])

    # Predict label
    pred = model.predict(vector)[0]
    sentiment = le.inverse_transform([pred])[0]

    return render_template('predict.html',
                           sentiment=sentiment,
                           entity=entity,
                           tweet=tweet)

if __name__ == "__main__":
    app.run(debug=True)
