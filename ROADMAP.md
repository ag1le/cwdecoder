# Roadmap

What is planned, roughly in the order it would pay off. Items move out of
this file when they are done; the README describes what exists.

## Measuring

Everything under "Decoding" is hard to judge without these, so they come first.

1. **More ground truth.** There is a set now: seventeen W1AW bulletins
   recorded off the air in June 2026 with transcripts in `truth/`, scored
   by `tools/cer.py` (the table is in the README). It is one
   station at 18 WPM on 40 m. Wanted: other speeds (W1AW practice runs,
   which `tools/record.py` can record on schedule; their text has to be
   corrected from the decoder's own copy), other bands, hand keying, and
   weak signals. Five June recordings hold a Field Day bulletin whose text
   has not been fetched. Twenty transcripts of December 2026 (80 m and
   40 m, practice runs from 5 to 35 WPM) have been added since.
2. **A harsher synthetic channel in `tools/bench.py`.** Periodic fading is
   in. Still missing: static crashes, an interfering signal 50–100 Hz away,
   and bug-style keying with short dots and long dashes.
3. **Benchmark text the word list has not seen.** The ARRL practice files
   scored by `tools/cer.py` are such text (QST prose), and
   `tools/cer.py --no-lexicon` shows what settling doubtful elements is
   worth on it. Still missing: text from real contacts, with callsigns and
   exchanges, which is what the word list is for.

## Decoding

The element network (`--nn`, described in the README) is the newest part
and the least tested. What it needs, in order:

- **A test it has not been tuned on.** Fresh W1AW recordings, scored once,
  thresholds against network.
- **Slow code with long pauses.** It was trained on letters three units
  apart and makes 5 and 7.5 WPM practice runs worse. Either such spacing
  goes into the training examples, or those transmissions stay with the
  thresholds.
- **Hand keying.** Its reading is taken only where the marks are as regular
  as a machine's. Measured on strong signals off the air, what the training
  examples call hand keying is not what operators do: real irregularity is
  mostly in the spaces between letters and words and in a tempo that
  wanders, on top of elements a keyer made exact. Recordings of straight
  keys and bugs are wanted, to measure fists from and to test on.
- **Static.** A steady 18 WPM signal at −9 dB gets 13.5% errors in real
  band noise, against 0.9% in white noise (`nn/NOTES.md`); how much of
  what is lost under static anything could read is not known.
- **Run time.** A pass takes about twice as long with it.

4. **Fading, the rest of it.** Strong signals are covered: a second
   threshold, and from 30 dB a short filter with a threshold 24 dB below the
   neighbouring elements. About 400 errors of the 860 left in the June set
   are still elements lost in fades deeper than that. The signal there is
   mostly 10 dB above the noise, so a threshold set from the noise upward
   would reach them, but at the strongest signals something 30 to 35 dB
   down sits in the gaps (the channel filter's own ringing is the suspect)
   and gets keyed. Below about 20 dB nothing is done: the synthetic fading
   table is 0% at 20 dB and 40% at 5 dB at 12 WPM. Elements that vanish
   altogether need the word list or repeats.
   Slow code with long pauses is done: the pieces that a pause of over a
   second (`TX_GAP_S`) cuts it into are joined again when their letters are
   far apart and they are alike in speed and strength.
5. **Context beyond single words.** `NEW YEAR` after `HAPPY`, `5NN` after a
   callsign, `DE` before one. A small table of word pairs and of QSO
   structure would settle cases a word alone cannot.
6. **Separate stations closer than 45 Hz.** After the carrier is located to
   a few Hz, a narrower filter per signal could split two stations in a
   pile-up that are now decoded as one.
7. **Decoding that is incremental in fact.** Each live pass still decodes the
   whole 45-second window. Passing the speed forward saves about 5%; the
   time goes into the filter bank and into frequencies that hold nothing
   readable. Remembering which frequencies were empty, and not re-reading
   transmissions that ended long ago, would cut the load several times over
   and allow a shorter interval between passes.
8. **Tune the word list and its weights.** The figures in `lexicon.py` and
   the `SOFT_*` constants in `decoder.py` were set by hand on synthetic
   signals. With item 1 they can be fitted. On real prose the word list
   is worth next to nothing so far: 281 errors against 285 on the ARRL
   practice text at −6 dB, 2 854 against 2 900 on the June set before the
   keying was fixed.
9. **Act on callsign suggestions.** A suggestion is shown, never used. Once
   its accuracy off the air is known (item 1), a suggestion that later
   copies confirm could be merged into the count of the known callsign.

10. **Recordings without noise.** A studio file decodes to nothing because
    `noise_gain` takes the signal's own skirt for the receiver's noise.
11. **More procedural signs.** `<AS>` is in `morse.py`; `SK`, `KN` and the
    rest are missing and print as `*`.

## Features

12. **Spots over telnet.** A server in DX-cluster format, so that N1MM and
    other loggers can connect. Reverse Beacon Network format after that.
13. **Mark stations calling CQ** on the waterfall and in the list.
14. **A log file** of spots: time, frequency, callsign, speed, strength, as CSV.
15. **Audio controls.** Pitch, filter width and volume; a choice of following
    the tuned station or staying on a fixed frequency.
16. **Try a receiver in 20.25 kHz mode.** The code asks for the sample rate
    and adapts, and tests pass on synthetic 20.25 kHz streams, but it has
    not met a real one. The waterfall is coarser there (30 Hz per row
    against 23 Hz); a taller picture may be wanted.
17. **Several receivers or bands at once**, one page.

## Housekeeping

18. `kiwisdr/` and `media/` are untracked: add them to `.gitignore` or commit them.
19. Run the tests on more than one Python version; only 3.14 has been tried.
20. Continuous integration for the test suite.
