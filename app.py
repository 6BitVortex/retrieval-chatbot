from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

with open("data.txt", "r", encoding="utf-8") as file:
    documents = file.readlines()

vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(documents)

def chatbot_response(question):
    question_vector = vectorizer.transform([question])
    similarity = cosine_similarity(question_vector, doc_vectors)

    best_match = similarity.argmax()
    score = similarity[0][best_match]

    if score < 0.1:
        return "Sorry, I could not find an answer."

    return documents[best_match]

@app.route("/", methods=["GET", "POST"])
def home():
    answer = ""
    question = ""

    if request.method == "POST":
        question = request.form["question"]
        answer = chatbot_response(question)

    return render_template("index.html", question=question, answer=answer)

if __name__ == "__main__":
    app.run(debug=True)