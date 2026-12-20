from flask import Flask,render_template, url_for, redirect, request, session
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

    print("MYSQLHOST configured:", bool(host))
    print("MYSQLUSER configured:", bool(user))
    print("MYSQLPASSWORD configured:", bool(password))
    print("MYSQLPORT configured:", bool(port))
    print("MYSQLDATABASE configured:", bool(database))

    required = {
        "MYSQLHOST": host,
        "MYSQLUSER": user,
        "MYSQLPASSWORD": password,
        "MYSQLPORT": port,
        "MYSQLDATABASE": database
    }

    missing = [key for key, value in required.items() if not value]

    if missing:
        raise RuntimeError(
            "Missing Railway database variables: " + ", ".join(missing)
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

@app.route('/voice', methods = ["GET", "POST"])
def voice():
    my_text = None
    translated_text = None
    if request.method == "POST":
        language = request.form["language"]

        # Dictionary of Indian languages
        indian_languages = {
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
            'ne': 'Nepali'
        }

        # Print available languages for the user to choose
        print("Available Indian languages:")
        for code, lang in indian_languages.items():
            print(f"{code}: {lang}")

        # Get user input for the language code
        language_code = language.strip()

        # Validate user input
        if language_code not in indian_languages:
            print("Invalid language code.")
            exit()

        # Create a speech recognition object
        r = sr.Recognizer()

        # Use the microphone as the audio source
        with sr.Microphone() as source:
            print(f"Please say something in {indian_languages[language_code]}:")
            audio = r.listen(source)

        # Save the audio file
        with open("input.wav", "wb") as f:
            f.write(audio.get_wav_data())

        # Recognize the speech
        try:
            my_text = r.recognize_google(audio, language=f"{language_code}-IN")
            print("You said: " + my_text)
        except sr.UnknownValueError:
            print("Could not understand audio")
        except sr.RequestError as e:
            print("Could not request results; {0}".format(e))
            exit()

        # Translate the text to English
        translator = Translator()
        translated_text = translator.translate(my_text, dest="en").text
        print("Translated text To English : " + translated_text)

        # Convert the translated text to speech
        # output = gTTS(text=translated_text, lang="en", slow=True)
        # output.save("static/saves_audio/output.mp3")
        # os.system("start output.mp3")
        



        # For Reviews Comparision

        def preprocess_text(text):## ["revn ["rnbnnfn"]p"]
            """
            Preprocesses the input text by removing non-alphabetic characters,
            converting to lowercase, tokenizing, stemming, and removing stopwords.
            
            Parameters:
            text (str): The input text to preprocess.
            
            Returns:
            str: The processed text.
            """
            ps = PorterStemmer()
            
            # Download required NLTK resources
            nltk.download('stopwords', quiet=True)
            nltk.download('punkt', quiet=True)
            nltk.download('punkt_tab', quiet=True)

            stop_words = set(stopwords.words('english'))
            
            # Remove non-alphabetic characters
            text = re.sub('[^a-zA-Z]', ' ', text)
            
            # Convert to lowercase
            text = text.lower()
            
            # Tokenize the text
            words = word_tokenize(text)
            
            # Remove stopwords and apply stemming
            processed_words = [ps.stem(word) for word in words if word not in stop_words]
            
            # Join the processed words back into a string
            processed_text = ' '.join(processed_words)
            
            return processed_text

        def find_most_similar_review(input_text, df):
            """
            Finds the review most similar to the input text based on cosine similarity.
            
            Parameters:
            input_text (str): The input text to compare with the reviews.
            df (pd.DataFrame): DataFrame containing a 'clean_review' column with reviews.
            
            Returns:
            str: The most similar review from the dataframe.
            """
            # Preprocess the input text
            input_text_processed = preprocess_text(input_text)
            
            # Preprocess the reviews in the dataframe
            df['processed_review'] = df['Review'].apply(preprocess_text)
            
            # Create a list of processed reviews
            reviews = df['processed_review'].tolist()
            
            # Append the input text to the list of reviews
            reviews.append(input_text_processed)
            
            # Compute TF-IDF vectors
            vectorizer = TfidfVectorizer()
            tfidf_matrix = vectorizer.fit_transform(reviews)
            
            # Compute cosine similarity
            cosine_sim = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
            
            # Get the index of the most similar review
            most_similar_index = cosine_sim.argmax()
            
            # Return the most similar review
            return df['Review'].iloc[most_similar_index]


        input_text = translated_text
        # Find the most similar review
        most_similar_review = find_most_similar_review(input_text, df)
        print(f"Most similar review: {most_similar_review}")


        # Translate the text to user language
        translator2 = Translator()
        translated_text2 = translator2.translate(most_similar_review, dest=language_code).text
        print("Translated text to user lang: " + translated_text2)

        # Convert the translated text to speech
        output2 = gTTS(text=translated_text2, lang=language_code, slow=True)
        output2.save("static/saves_audio/output.mp3")
        # os.system("start output.mp3")



        return render_template('voice.html', my_text = my_text, translated_text = translated_text, most_similar_review = most_similar_review)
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