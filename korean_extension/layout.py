"""Standard two-set keyboard conversion.

en_to_ko is a Python adaptation of Inko.js 1.1.2's state machine.
Copyright (c) 2018 Jon Jee; MIT license: vendor/INKO-LICENSE.txt.
Upstream: https://github.com/738/inko/blob/master/index.js
"""
import unicodedata

INITIAL = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
VOWEL = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
FINAL = "ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"
INITIAL_KEYS = "r R s e E f a q Q t T d w W c z x v g".split()
VOWEL_KEYS = "k o i O j p u P h hk ho hl y n nj np nl b m ml l".split()
FINAL_KEYS = "r R rt s sw sg e f fr fa fq ft fx fv fg a q qt t T d w c z x v g".split()
JAMO_TO_KEY = dict(zip(INITIAL, INITIAL_KEYS))
JAMO_TO_KEY.update(zip(VOWEL, VOWEL_KEYS))
JAMO_TO_KEY.update(zip(FINAL, FINAL_KEYS))
ENGLISH = "rRseEfaqQtTdwWczxvgASDFGZXCVkoiOjpuPhynbmlYUIHJKLBNM"
KOREAN = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎㅁㄴㅇㄹㅎㅋㅌㅊㅍㅏㅐㅑㅒㅓㅔㅕㅖㅗㅛㅜㅠㅡㅣㅛㅕㅑㅗㅓㅏㅣㅠㅜㅡ"
KEY_TO_JAMO = dict(zip(ENGLISH, KOREAN))
JOIN_CONSONANT = dict(zip("ㄱㅅ ㄴㅈ ㄴㅎ ㄹㄱ ㄹㅁ ㄹㅂ ㄹㅅ ㄹㅌ ㄹㅍ ㄹㅎ ㅂㅅ".split(), "ㄳㄵㄶㄺㄻㄼㄽㄾㄿㅀㅄ"))
JOIN_VOWEL = dict(zip("ㅗㅏ ㅗㅐ ㅗㅣ ㅜㅓ ㅜㅔ ㅜㅣ ㅡㅣ".split(), "ㅘㅙㅚㅝㅞㅟㅢ"))


def ko_to_en(text):
    result = []
    for char in unicodedata.normalize("NFC", text):
        index = ord(char) - 0xAC00
        if 0 <= index < 11172:
            result.append(INITIAL_KEYS[index // 588])
            result.append(VOWEL_KEYS[index % 588 // 28])
            if index % 28:
                result.append(FINAL_KEYS[index % 28 - 1])
        else:
            result.append(JAMO_TO_KEY.get(char, char))
    return "".join(result)


def _combine(chars):
    groups = []
    for char in chars:
        if not groups or (groups[-1][0] in VOWEL) != (char in VOWEL):
            groups.append([])
        groups[-1].append(char)
    parts = [JOIN_CONSONANT.get(s, JOIN_VOWEL.get(s, s))
             for s in ("".join(group) for group in groups)]
    if len(parts) == 1:
        return parts[0]
    indexes = [alphabet.find(part) for alphabet, part in zip((INITIAL, VOWEL, FINAL), parts)]
    if len(indexes) == 2:
        indexes.append(-1)
    return chr(0xAC00 + indexes[0] * 588 + indexes[1] * 28 + indexes[2] + 1)


def en_to_ko(text):
    lengths = [0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5]
    transitions = [[1,1,2,2], [3,1,4,4], [1,1,5,2], [3,1,4,-1],
                   [6,1,7,2], [1,1,2,2], [9,1,4,4], [9,1,2,2],
                   [1,1,4,4], [10,1,4,4], [1,1,4,4]]
    state, previous = 0, ""
    pending, result = [], []
    for char in text:
        current = KEY_TO_JAMO.get(char)
        if current is None:
            if pending:
                result.append(_combine(pending))
            pending = []
            state = 0
            result.append(char)
            continue
        last_vowel, current_vowel = previous in VOWEL and bool(previous), current in VOWEL
        pair = previous + current
        if not current_vowel:
            if last_vowel:
                transition = 1 if current in "ㄸㅃㅉ" else 0
            elif state == 1:
                transition = 1
            else:
                transition = 0 if pair in JOIN_CONSONANT else 1
        elif last_vowel:
            transition = 2 if pair in JOIN_VOWEL else 3
        else:
            transition = 2
        next_state = transitions[state][transition]
        pending.append(current)
        diff = len(pending) - lengths[next_state]
        if diff:
            result.append(_combine(pending[:diff]))
            pending = pending[diff:]
        state, previous = next_state, current
    if pending:
        result.append(_combine(pending))
    return "".join(result)


if __name__ == "__main__":
    cases = {"dkssud": "안녕", "dkssudgktpdy": "안녕하세요", "rhkwp": "과제", "go": "해"}
    for keys, korean in cases.items():
        assert en_to_ko(keys) == korean
        assert ko_to_en(korean) == keys
        print(f"{keys} → {korean} → {ko_to_en(korean)}")
    print("한국어 자판 변환 검사 통과")
