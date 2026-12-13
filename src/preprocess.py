import re
import string


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
    "from", "has", "have", "he", "her", "hers", "him", "his", "i", "in",
    "is", "it", "its", "me", "my", "of", "on", "or", "our", "ours", "she",
    "that", "the", "their", "them", "they", "this", "to", "was", "we",
    "were", "what", "when", "where", "which", "who", "will", "with", "you",
    "your", "yours", "such", "so", "very", "just", "really", "too",
}


def _simple_lemma(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def clean_text(text: str) -> str:
    """Normalize user text without requiring external NLP downloads."""
    text = str(text or "").lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    tokens = re.findall(r"[a-z0-9']+", text)
    tokens = [_simple_lemma(token) for token in tokens if token not in STOPWORDS]
    return " ".join(tokens)


def preprocessing_steps(text: str) -> dict:
    return {
        "original": str(text or ""),
        "processed": clean_text(text),
    }
