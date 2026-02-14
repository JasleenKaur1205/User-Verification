from flask import Flask, render_template, request, redirect, flash
import mysql.connector
import numpy as np
import pickle
import cv2
import base64
import os
from keras_facenet import FaceNet
from tensorflow.keras.preprocessing.image import img_to_array

# ✅ Initialize Flask app
app = Flask(__name__, static_url_path='/static', static_folder='static')
app.secret_key = "your_secret_key"  # Replace with a secure key for production

# ✅ Load FaceNet model
facenet = FaceNet()
print("✅ FaceNet model loaded")

# ✅ Connect to MySQL
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="1234",
    database="ml_authentication"
)
cursor = db.cursor()

# ✅ List of secret questions
questions = [
    "What is your favorite color?",
    "What is your pet's name?",
    "What was your childhood nickname?",
    "What is your mother's maiden name?",
    "What is your favorite dish?"
]

# ✅ Home route
@app.route('/')
def home():
    return "Welcome to ML Authentication System"

# ✅ Register route
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        try:
            # Get form data
            user_id = request.form['user_id']
            password = request.form['password']
            email = request.form['email']
            phone = request.form['phone']
            face_data = request.form['face_image_data']

            selected_questions = request.form.getlist('selected_questions')
            answers = request.form.getlist('answers')

            # Validate secret questions
            if len(selected_questions) != 3 or len(answers) != 3:
                flash("❌ Please select and answer exactly 3 secret questions.")
                return redirect('/register')

            # ✅ Decode and save face image
            if ',' in face_data:
                face_data = face_data.split(',')[1]

            img_bytes = base64.b64decode(face_data)
            face_dir = os.path.join("static", "face_data")
            os.makedirs(face_dir, exist_ok=True)
            save_path = os.path.join(face_dir, f"{user_id}.jpg")

            with open(save_path, "wb") as f:
                f.write(img_bytes)
            print(f"✅ Face image saved to: {save_path}")

            # ✅ Read saved image and preprocess
            image = cv2.imread(save_path)
            if image is None:
                flash("❌ Failed to read the saved face image.")
                return redirect('/register')

            image = cv2.resize(image, (160, 160))
            image = img_to_array(image)
            image = np.expand_dims(image, axis=0)
            image = image.astype('float32') / 255.0

            # ✅ Generate embedding
            embedding = facenet.embeddings(image).flatten()
            embedding_pickled = pickle.dumps(embedding)

            # ✅ Insert into database
            insert_query = """
                INSERT INTO users (
                    user_id, password, email, phone, face_embedding,
                    secret_q1, secret_a1,
                    secret_q2, secret_a2,
                    secret_q3, secret_a3
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """
            values = (
                user_id, password, email, phone, embedding_pickled,
                selected_questions[0], answers[0],
                selected_questions[1], answers[1],
                selected_questions[2], answers[2]
            )
            cursor.execute(insert_query, values)
            db.commit()

            flash("✅ Registration successful!", "success")
            return redirect('/register')

        except Exception as e:
            print("⚠️ Exception during registration:", e)
            flash("❌ Registration failed. Please try again.", "danger")
            return redirect('/register')

    return render_template("register.html", questions=questions)

# ✅ Run Flask app
if __name__ == '__main__':
    app.run(debug=True)
