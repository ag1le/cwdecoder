"""What CW traffic usually says: the prior used to settle doubtful elements.

The decoder asks `Lexicon.score` how plausible a few alternative readings of
the same stretch of keying are. The figures are in the same units as the
decoder's timing costs (roughly standard deviations of an operator's timing),
so a word has to be worth more than the timing evidence against it.
"""
import re

from . import english
from .morse import UNKNOWN

CALL_RE = re.compile(
    r"(?<![A-Z0-9/])(?:[A-Z0-9]{1,4}/)?(?:[A-Z]{1,2}|\d[A-Z]{1,2})\d{1,4}[A-Z]{1,4}"
    r"(?:/[A-Z0-9]{1,4})?(?![A-Z0-9/])")

UNKNOWN_COST = 2.0       # a pattern that is not a Morse character
# A callsign in the database: 4 characters or fewer, 5, 6 or more. Short callsigns are
# worth less because so many of them exist that a wrong reading is often one too.
KNOWN_CALL = (1.5, 2.5, 3.0)
HEARD_WORD = 2.5         # a word copied elsewhere in the same traffic
WORD_BASE, WORD_PER_CHAR = 0.5, 0.4
CALL_SHAPED = 0.5
SHORT_WORD = 0.8         # a two-letter word, when a row of letters is divided into words

# Procedural signals, abbreviations and Q codes
_CW = """
CQ DE TEST TU QST 73 88 KN BK SK AR AS BT CL QRZ QRL QRS QRQ QRM QRN QSB QSL QSO QSY QTH QRT QRV QRX QRP QRO QTC QNI
QNS QRU QSK QSP QTR QNC QND QNY UR ES RR GM GA GE GN GD GL GB OP NAME RST ANT RIG WX HR FB 5NN 599 579 559 589
449 569 DX PSE AGN TNX TKS THX OM YL XYL CUL CU HW CPY CPI BCNU VY DR SRI NR NW HI SIG SIGS RPT RPRT INFO CFM
ABT ADR AGE BURO CALL CLG CONDX CUAGN DWN FER FM GND GUD HPE HV INV LID LOTW LSN MNI MSG NIL OB OC OT PWR
RCVR RCVD RFI RX TX SAE SASE SED SEZ SKED SN SSB STN SUM SWL SWR TMW TRX TT TVI UFB VERT WKD WRK WRKD WUD XCVR
XMTR YDAY YR YRS ZL TEMP WATT WATTS WTS DIPOLE YAGI LOOP BEAM KEYER BUG PADDLE STRAIGHT KEY SES SST CWT POTA
SOTA SKCC FISTS NAQCC CWOPS FD IOTA WWFF QCX IC FT TS KX K3 K2 K1 EFHW GP INV VEE LW
"""

# Ordinary words that turn up in conversation and in traffic handling
_WORDS = """
THE AND FOR YOU ARE ALL NOT BUT CAN HAS HAD HER HIS HOW ITS MAY NEW NOW OLD OUR OUT SEE TWO WAS WAY WHO DAY GET
USE MAN ANY HERE HAVE THIS THAT WITH FROM YOUR NAME GOOD VERY WELL NICE FINE BEST MUCH MANY MORE SOME TIME WHEN
WHAT WILL BEEN WERE THEY THEM THEN THAN ONLY OVER ALSO BACK JUST LIKE LONG MAKE MADE MOST NEXT ONCE SAME TAKE
WEEK YEAR YEARS LAST INTO DOWN EVEN GIVE HOPE KEEP KNOW LOOK MEET NEAR NEED OPEN PART SOON STILL SURE TELL THANK
THANKS THERE THESE THINK THOSE TODAY UNTIL WANT WORK WOULD WRITE ABOUT AFTER AGAIN BEING COULD EVERY FIRST GREAT
HEARD HELLO LATER NEVER OTHER RIGHT SINCE THEIR THING THREE UNDER WHERE WHICH WHILE WORLD AGAINST ALWAYS BEFORE
BETTER CALLING COPY COPIED RADIO SIGNAL SIGNALS STATION REPORT WEATHER SUNNY CLOUDY CLOUDS RAIN RAINY SNOW WIND
WINDY COLD WARM HOT COOL CLEAR FOG DEG TEMPERATURE ANTENNA POWER RUNNING AGE BAND BANDS CONDITIONS NOISE STRONG
WEAK FADING CONTACT CALL CALLED HOME HOUSE CITY TOWN NORTH SOUTH EAST WEST NEAR MILES STATE COUNTY HAM HAMS
OPERATOR MORNING AFTERNOON EVENING NIGHT TONIGHT TOMORROW YESTERDAY MONDAY TUESDAY WEDNESDAY THURSDAY FRIDAY
SATURDAY SUNDAY HAPPY MERRY CHRISTMAS XMAS HOLIDAY HOLIDAYS BIRTHDAY EASTER WISHES WISH HEALTH HEALTHY FAMILY
FRIEND FRIENDS LUCK LOVE PLEASE SORRY AGAIN REPEAT SOLID STOP MESSAGE MESSAGES NUMBER CHECK ROUTINE PRIORITY
WELFARE EMERGENCY TRAFFIC NET RELAY LIST ZERO ONE FOUR FIVE SIX SEVEN EIGHT NINE TEN FINDS FIND HEAR HEARING
FIRST SECOND MINUTE MINUTES HOUR HOURS OKAY YES RETIRED WORKING WORKED LITTLE BIG SMALL HIGH LOW FEET FOOT WIRE
TOWER ROOF TREE TREES CODE SPEED SLOW FAST READY GOING COME COMING BYE CHEERS REGARDS DEAR ENJOY ENJOYED PLEASURE
"""

VOCABULARY = frozenset((_CW + _WORDS).split())


class Lexicon:
    """Known callsigns and words. Both are optional."""

    def __init__(self, calls=(), words=VOCABULARY):
        self.calls = calls if isinstance(calls, (set, frozenset)) else frozenset(calls)
        self.words = words

    def is_call(self, word):
        """True for a callsign in the database, with or without portable designators."""
        if word in self.calls:
            return True
        return "/" in word and any(len(p) >= 3 and p in self.calls for p in word.split("/"))

    def is_word(self, word, words=None):
        """True for a word of the list, also in the plural or with -D, -ED, -ING or -LY."""
        words = self.words if words is None else words
        if word in words:
            return True
        for end, least in (("S", 3), ("D", 3), ("ED", 4), ("ING", 4), ("LY", 4), ("ER", 4), ("EST", 4)):
            stem = word[:-len(end)]
            if word.endswith(end) and (len(stem) >= least and stem in words or len(end) > 1 and end != "LY" and stem + "E" in words):
                return True
        return False

    def score(self, words, heard=()):
        """Plausibility of a reading; higher is better, 0 is neutral."""
        total = 0.0
        for w in words:
            unknown = w.count(UNKNOWN)
            if unknown:
                total -= UNKNOWN_COST * unknown
            elif len(w) < 2:
                pass
            elif len(w) >= 3 and self.is_call(w):
                total += KNOWN_CALL[min(max(len(w), 4), 6) - 4]
            elif len(w) >= 3 and w in heard:
                total += HEARD_WORD
            elif self.is_word(w):
                total += WORD_BASE + WORD_PER_CHAR * len(w)
            elif CALL_RE.fullmatch(w):
                total += CALL_SHAPED
        return total


    def worth(self, word, heard=()):
        """What a row of letters is worth as one word, when keying is divided into words.

        As `score`, but with the common words of english.py as well: the
        letters are settled by now, so a large list does no harm.
        """
        word = word.rstrip(",.?") or word
        s = self.score([word], heard)
        if s > 0 or UNKNOWN in word:
            return s
        if word in english.SHORT:
            return SHORT_WORD
        if len(word) >= 3 and self.is_word(word, english.WORDS):
            return WORD_BASE + WORD_PER_CHAR * len(word)
        return s


DEFAULT = Lexicon()
