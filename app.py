from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib

app = Flask(__name__)
CORS(app)

model = joblib.load('language_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')
le = joblib.load('label_encoder.pkl')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/detector')
def detector():
    return render_template('detector.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)

        if not data or 'sentence' not in data:
            return jsonify({'error': 'Missing "sentence" in request'}), 400

        sentence = data['sentence']

        vec = vectorizer.transform([sentence])
        predicted_label = model.predict(vec)[0]
        predicted_language = le.inverse_transform([predicted_label])[0]

        return jsonify({'language': predicted_language})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)
