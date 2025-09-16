from flask import Flask, render_template, request
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = Flask(__name__)

# Initialize model
model = SentenceTransformer('paraphrase-MiniLM-L6-v2')

# Predefined career categories with skill descriptions and advice
career_data = {
    "Data Scientist": {
        "description": "Analyze data, use Python, SQL, Machine Learning, Statistics, and Data Analysis skills.",
        "advice": "Focus on data analysis, ML projects, and visualization tools like Tableau."
    },
    "Web Developer": {
        "description": "Build websites and web apps using HTML, CSS, JavaScript, React, and Node.js.",
        "advice": "Work on small web projects and contribute to open-source."
    },
    "Chess Player / Coach": {
        "description": "Play chess professionally, develop strategy, critical thinking, patience, and coaching skills.",
        "advice": "Participate in tournaments, practice daily, and teach beginners."
    },
    "Musician / Performer": {
        "description": "Create music, perform, practice discipline, creativity, and teamwork.",
        "advice": "Practice regularly and perform publicly to gain experience."
    },
    "Entrepreneur": {
        "description": "Lead teams, solve problems, manage business, and apply creativity and strategy.",
        "advice": "Learn business fundamentals and build a network."
    }
}

# Precompute embeddings for career descriptions
career_embeddings = {career: model.encode(data["description"]) for career, data in career_data.items()}

@app.route("/", methods=["GET", "POST"])
def home():
    recommendations = None
    user_skills = None
    if request.method == "POST":
        user_input = request.form.get("skills")
        user_skills = [skill.strip() for skill in user_input.split(",") if skill.strip()]
        skill_embeddings = model.encode(user_skills)
        
        recommendations = []

        # Check each career for similarity with each skill
        for career, career_emb in career_embeddings.items():
            matched_skills = []
            for skill, skill_emb in zip(user_skills, skill_embeddings):
                similarity = cosine_similarity([skill_emb], [career_emb])[0][0]
                if similarity >= 0.4:  # Threshold to consider a skill relevant
                    matched_skills.append(skill)
            if matched_skills:
                match_percent = (len(matched_skills) / len(user_skills)) * 100
                recommendations.append({
                    "career": career,
                    "matched_skills": matched_skills,
                    "match_percent": round(match_percent, 2),
                    "advice": career_data[career]["advice"]
                })
        
        # Sort recommendations by match percent
        recommendations.sort(key=lambda x: x["match_percent"], reverse=True)

    return render_template("index.html", recommendations=recommendations, user_skills=user_skills)

if __name__ == "__main__":
    app.run(debug=True)
