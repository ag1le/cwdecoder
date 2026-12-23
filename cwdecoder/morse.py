"""International Morse code table."""

CODE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
    "G": "--.", "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..",
    "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
    "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    "/": "-..-.", "?": "..--..", ".": ".-.-.-", ",": "--..--", "=": "-...-",
    "+": ".-.-.", "-": "-....-",
}

# Procedural signs: two letters keyed as one character, written <AS>.
PROSIGNS = {
    "<AS>": ".-...",        # wait; W1AW sends it before each identification within a bulletin
}

DECODE = {v: k for k, v in {**CODE, **PROSIGNS}.items()}
UNKNOWN = "*"


def symbols(text):
    """The characters of a text, a procedural sign counting as one."""
    out, i = [], 0
    while i < len(text):
        sign = next((p for p in PROSIGNS if text.startswith(p, i)), None)
        out.append(sign or text[i])
        i += len(out[-1])
    return out


def pattern(symbol):
    """Dots and dashes of a character or procedural sign."""
    return PROSIGNS.get(symbol) or CODE[symbol]
