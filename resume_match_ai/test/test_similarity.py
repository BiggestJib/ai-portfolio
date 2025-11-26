from utils.embeddings import get_embeddings, compute_similarity

resume_text = "I am a software engineer with experience in Python and machine learning."
jd_text = "Looking for a Python developer with strong ML background."

resume_embed = get_embeddings(resume_text)
jd_embed = get_embeddings(jd_text)

match_score = compute_similarity(resume_embed, jd_embed)

print(f"Match Score: {match_score}%")