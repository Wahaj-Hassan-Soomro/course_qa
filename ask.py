"""Answer questions from lecture notes by retrieving the closest passage."""
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_passages(folder=Path(__file__).parent / "notes"):
    out = []
    for f in sorted(folder.glob("*.txt")):
        for p in f.read_text(encoding="utf-8").split("\n\n"):
            if p.strip():
                out.append((f.name, p.strip()))
    return out

passages = load_passages()
if not passages:
    raise SystemExit("Add .txt files to the notes folder.")
vec = TfidfVectorizer(stop_words="english")
matrix = vec.fit_transform([p for _, p in passages])

def answer(question, threshold=0.15):
    scores = cosine_similarity(vec.transform([question]), matrix)[0]
    i = scores.argmax()
    if scores[i] < threshold:
        return "Not found in the notes."
    source, text = passages[i]
    return f"{text}\n[source: {source}, match {scores[i]:.2f}]"

if __name__ == "__main__":
    while True:
        try:
            q = input("\nQuestion (blank to quit): ").strip()
        except EOFError:
            break
        if not q:
            break
        print(answer(q))
