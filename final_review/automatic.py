"""Conservative literal-span protection around the frozen R06 predictor."""
import re

# Use ASCII boundaries so that a Korean particle can directly follow a filename.
TECHNICAL = re.compile(
    r"(?<![a-zA-Z0-9_])(?:[a-zA-Z0-9_-]+\.)+(?:json|ya?ml|toml|py|swift|[jt]sx?|csv|txt|md|pdf|pptx?|xlsx?|zip|png|jpe?g|html|css|sql|ipynb)(?![a-zA-Z0-9_])"
    r"|(?<![a-zA-Z0-9_])[a-zA-Z][a-zA-Z0-9]*(?:_[a-zA-Z0-9]+)+(?![a-zA-Z0-9_])",
    re.IGNORECASE | re.ASCII,
)
FUNCTION_WORDS = frozenset("so to do an go for in is as at of by on or if it be".split())
GRAMMAR = re.compile(r"\s+(?:바로\s*)?(?:앞|뒤|다음)(?:에|에는|에서|으로|은|는)?\s*(?:오는\s*)?(?:형용사|부사|동사|명사|주어|목적어|전치사|관사|분사|대명사)")
MAIL = re.compile(r"(?:메일|이메일|전자우편)(?:\s*양식)?(?:의|에서|에는|에|은|는)?\s*$")
FIELD = re.compile(r"\s+(?:칸|필드|항목)(?:[이가을를은는에]|\s|$)")
# A line made entirely of the chat expression "go"/"go go" has no
# surrounding words. Keep the literal, including its case and punctuation.
STANDALONE_GO = re.compile(r"[\s!?.…,！？。，]*(?:go[\s!?.…,！？。，]*)+", re.IGNORECASE | re.ASCII)

def automatic_result(model, sentence):
    if STANDALONE_GO.fullmatch(sentence):
        return sentence
    baseline, details = model.correct(sentence)
    if not any(d["changed"] for d in details):
        return baseline
    literals = [m.span() for m in TECHNICAL.finditer(sentence)]
    result = sentence
    for d in reversed(details):
        if not d["changed"]:
            continue
        start, end = d["start"], d["end"]
        token = d["target"].lower()
        if any(start < b and end > a for a, b in literals):
            continue
        right = sentence[end:]
        if token in FUNCTION_WORDS and GRAMMAR.match(right):
            continue
        if token in {"to","cc","bcc","from"} and MAIL.search(sentence[:start]) and FIELD.match(right):
            continue
        result = result[:start] + d["output"] + result[end:]
    return result
