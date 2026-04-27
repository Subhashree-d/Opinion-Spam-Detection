from flask import Flask, render_template, request
import joblib
import os
import sys

# Add root project directory to path to import preprocess
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from preprocess import clean_text

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load('../models/model.pkl')
vectorizer = joblib.load('../models/vectorizer.pkl')

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    review = ""
    if request.method == 'POST':
        review = request.form['review']
        cleaned = clean_text(review)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]
        result = "Fake Review" if prediction == 'deceptive' else "Genuine Review"
    return render_template('index.html', result=result, review=review)

if __name__ == '__main__':
    app.run(debug=True)
