from flask import Flask,render_template, url_for, redirect, request, session
from dotenv import load_dotenv
load_dotenv()
from werkzeug.security import generate_password_hash, check_password_hash
import mysql.connector,os ,re , joblib
import pandas as pd
import speech_recognition as sr
from googletrans import Translator
import threading
from gtts import gTTS
# Import libraries
import nltk
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stop_words = set(ENGLISH_STOP_WORDS)
from nltk.stem import PorterStemmer
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(
    os.path.join(BASE_DIR, 'gynecological_reviews.csv')
)





app = Flask(__name__)

# Secure secret key from environment variables
app.secret_key = os.environ.get("SECRET_KEY", "development-only-key")

# Railway MySQL database connection

def get_db_connection():
    host = os.environ.get("MYSQLHOST")
    user = os.environ.get("MYSQLUSER")
    password = os.environ.get("MYSQLPASSWORD")
    port = os.environ.get("MYSQLPORT")
    database = os.environ.get("MYSQLDATABASE")

    required = {
        "MYSQLHOST": host,
        "MYSQLUSER": user,
        "MYSQLPASSWORD": password,
        "MYSQLPORT": port,
        "MYSQLDATABASE": database
    }

    missing = [key for key, value in required.items() if value is None]

    if missing:
        raise RuntimeError(
            "Missing database variables: " + ", ".join(missing)
        )

    return mysql.connector.connect(
        host=host,
        user=user,
        password=password,
        port=int(port),
        database=database
    )


def init_db():
    connection = get_db_connection()
    cursor = connection.cursor()

    try:
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                name VARCHAR(100) NOT NULL,
                email VARCHAR(150) NOT NULL UNIQUE,
                password VARCHAR(255) NOT NULL
            )
        """)
        connection.commit()
    finally:
        cursor.close()
        connection.close()




def executionquery(query, values):
    connection = get_db_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(query, values)
        connection.commit()
    finally:
        cursor.close()
        connection.close()


def retrivequery1(query, values):
    connection = get_db_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(query, values)
        return cursor.fetchall()
    finally:
        cursor.close()
        connection.close()


def retrivequery2(query):
    connection = get_db_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(query)
        return cursor.fetchall()
    finally:
        cursor.close()
        connection.close()
        
# Initialize database
init_db()

###################################

@app.route("/")
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/register', methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form['email'].strip().lower()
        name = request.form['name'].strip()
        password = request.form['password']
        c_password = request.form['c_password']

        if password != c_password:
            return render_template(
                'register.html',
                message="Confirm password does not match!"
            )

        hashed_password = generate_password_hash(password)

        try:
            connection = get_db_connection()
            cursor = connection.cursor()

            cursor.execute(
                "INSERT INTO users (name, email, password) VALUES (%s, %s, %s)",
                (name, email, hashed_password)
            )
            connection.commit()

            cursor.close()
            connection.close()

            return render_template(
                'login.html',
                message="Successfully Registered!"
            )

        except mysql.connector.IntegrityError:
            return render_template(
                'register.html',
                message="This email already exists!"
            )

    return render_template('register.html')


@app.route('/login', methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form['email'].strip().lower()
        password = request.form['password']

        connection = get_db_connection()
        cursor = connection.cursor()

        cursor.execute(
            "SELECT id, password FROM users WHERE email = %s",
            (email,)
        )

        user = cursor.fetchone()

        cursor.close()
        connection.close()

        if user and check_password_hash(user[1], password):
            session['user_id'] = user[0]
            session['user_email'] = email
            return render_template('home.html')

        return render_template(
            'login.html',
            message="Invalid email or password!"
        )

    return render_template('login.html')

@app.route('/home')
def home():
    return render_template('home.html')



@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    if request.method == 'POST':
        try:
            feature_names = [
                'Nausea', 'Lumber', 'Urine', 'Micturition',
                'Urethra', 'Itch', 'Swelling', 'Inflammation',
                'Nephritis', 'Irregular', 'No_Periods',
                'Excessive_Hair_Growth', 'Buttocks',
                'Belly_Fat', 'Hair_Loss', 'Acne'
            ]

            # Collect all 16 numerical inputs
            features = [
                int(request.form[name])
                for name in feature_names
            ]

            # Load trained model
            model_path = os.path.join(
                BASE_DIR,
                'random_forest_model.joblib'
            )

            model = joblib.load(model_path)

            # Generate prediction
            prediction_result = int(
                model.predict([features])[0]
            )

            results = {
                0: 'Healthy',
                1: 'PCOS',
                2: 'UTI'
            }

            result = results.get(
                prediction_result,
                'Unable to determine'
            )

            return render_template(
                'prediction.html',
                result=result
            )

        except (ValueError, KeyError) as error:
            return render_template(
                'prediction.html',
                error="Invalid symptom input. Please try again."
            )

    return render_template('prediction.html')



@app.route('/voice', methods=["GET", "POST"])
def voice():
    if request.method == "POST":
        language_code = request.form.get("language", "").strip()
        my_text = request.form.get("transcript", "").strip()

        supported_languages = {
            'hi': 'Hindi',
            'bn': 'Bengali',
            'ta': 'Tamil',
            'te': 'Telugu',
            'kn': 'Kannada',
            'ml': 'Malayalam',
            'gu': 'Gujarati',
            'mr': 'Marathi',
            'or': 'Odia',
            'pa': 'Punjabi',
            'as': 'Assamese',
            'sd': 'Sindhi',
            'ur': 'Urdu',
            'ne': 'Nepali',
            'de': 'German',
            'en': 'English'
        }

        if language_code not in supported_languages:
            return render_template(
                'voice.html',
                error="Please select a valid language."
            )

        if not my_text:
            return render_template(
                'voice.html',
                error="No speech was detected. Please try again."
            )

        try:
            translator = Translator()

            # English input does not need translation.
            if language_code == 'en':
                translated_text = my_text
            else:
                translated_text = translator.translate(
                    my_text,
                    dest="en"
                ).text

            # Preprocess text for review comparison
            def preprocess_text(text):
                ps = PorterStemmer()
                words = wordpunct_tokenize(
                    re.sub(r'[^a-zA-Z]', ' ', text.lower())
                )
                processed = [
                    ps.stem(word)
                    for word in words
                    if word not in stop_words
                ]
                return ' '.join(processed)

            # Find the most similar English review
            def find_most_similar_review(input_text, reviews_df):
                processed_input = preprocess_text(input_text)

                processed_reviews = reviews_df['Review'].fillna('').apply(
                    preprocess_text
                )

                if not processed_input or processed_reviews.empty:
                    return "No similar review was found."

                vectorizer = TfidfVectorizer()
                review_vectors = vectorizer.fit_transform(
                    processed_reviews.tolist() + [processed_input]
                )

                similarities = cosine_similarity(
                    review_vectors[-1],
                    review_vectors[:-1]
                )

                best_index = similarities.argmax()
                return reviews_df['Review'].iloc[best_index]

            most_similar_review = find_most_similar_review(
                translated_text, df
            )

            # Translate the review into the selected language.
            if language_code == 'en':
                translated_text2 = most_similar_review
            else:
                translated_text2 = translator.translate(
                    most_similar_review,
                    dest=language_code
                ).text

            # Generate spoken response
            audio_directory = os.path.join(
                BASE_DIR, 'static', 'saves_audio'
            )
            os.makedirs(audio_directory, exist_ok=True)

            audio_path = os.path.join(
                audio_directory, 'output.mp3'
            )

            output = gTTS(
                text=translated_text2,
                lang=language_code,
                slow=True
            )
            output.save(audio_path)

            return render_template(
                'voice.html',
                my_text=my_text,
                translated_text=translated_text,
                most_similar_review=most_similar_review,
                audio_ready=True
            )

        except Exception:
            app.logger.exception("Voice processing failed")
            return render_template(
                'voice.html',
                error="Voice processing failed. Please try again."
            )

    return render_template('voice.html')




@app.route('/model',methods =['GET','POST'])
def model():

    if request.method == 'POST':
        algorithams = request.form["algo"]
        if algorithams == "1":
            accuracy = 99
            msg = 'Accuracy  for DecisionTree Classifier is ' + str(accuracy) + str('%')
        elif algorithams == "2":
            accuracy = 99
            msg = 'Accuracy  for RandomForestClassifier is ' + str(accuracy) + str('%')
        elif algorithams == "3":
            accuracy = 74
            msg = 'Accuracy  for Support Vector Machine(SVM) is ' + str(accuracy) + str('%')
        elif algorithams == "4":
            accuracy = 66
            msg = 'Accuracy  for KNeighborsClassifier is ' + str(accuracy) + str('%')
        elif algorithams == "5":
            accuracy = 67
            msg = 'Accuracy  for GradientBoostingClassifier is ' + str(accuracy) + str('%')
        return render_template('model.html',msg=msg,accuracy = accuracy)
    return render_template('model.html')



    
if __name__ == '__main__':
    app.run(debug=True)