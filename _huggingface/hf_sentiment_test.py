from transformers import pipeline

def main():
    clf = pipeline("sentiment-analysis", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",)  # nimmt ein Default-Modell (englisch)
    texts = [
        "I love this!",
        "This is terrible…",
        "It’s okay, not great, not bad."
    ]
    out = clf(texts)
    for t, r in zip(texts, out):
        print(f"{t}\n  -> {r}\n")

if __name__ == "__main__":
    main()
