# cwdecoder

A multi-signal Morse code (CW) decoder in Python. It finds every CW signal in a slice of
radio spectrum, decodes each one, picks out the callsigns, and shows the
traffic in a browser, either from a recording or live from a KiwiSDR.

The decoder was written from scratch and is tested against synthetic
signals and against off-air recordings of text that is known. A small
neural network can be switched on with `--nn` to read the keying of
machine-sent code in place of the thresholds; on the recordings it was
measured on it leaves four errors in ten (see
[The element network](#the-element-network)).

![The live view on 40 m during a contest: waterfall with each transmission outlined, and the callsigns heard on each frequency](https://raw.githubusercontent.com/ag1le/cwdecoder/main/docs/screenshot.png)

A two-minute video shows it running live on 40 m and 20 m:
[cwdecoder: decoding every Morse signal in a band at once](https://youtu.be/4cTkuB8ytZ0).
How it works, how it was tested and what it still gets wrong is written up
in a blog post:
[Fourteen years of Morse decoders: what finally worked was measuring](https://ag1le.blogspot.com/2026/12/fourteen-years-of-morse-decoders-what.html).

## Status

Experimental. It copies clean and moderately weak signals well and is honest
about the rest by not showing them. Known weak points are listed under
[Limitations](#limitations), and what is planned next in
[ROADMAP.md](https://github.com/ag1le/cwdecoder/blob/main/ROADMAP.md).

## Setup

On a Mac, with [Homebrew](https://brew.sh/):

```sh
brew install pipx
pipx install cwdecoder
pipx ensurepath        # once, then open a new terminal
```

A Mac has no `pip` command of its own, and Homebrew's Python does not let
`pip3` install into it; `pipx` gives the program an environment to itself.
On Linux and Windows, or inside a virtual environment:

```sh
pip install cwdecoder
```

It needs Python 3.10 or newer (the `python3` that comes with macOS is
older), and brings NumPy, SciPy and websocket-client with it. That gives
five commands:

| Command | Same as | What it does |
| --- | --- | --- |
| `cwdecoder-live` | `python -m cwdecoder.live` | the live view, from a KiwiSDR or a recording replayed |
| `cwdecoder` | `python -m cwdecoder` | decodes a recording in the terminal |
| `cwdecoder-view` | `python -m cwdecoder.ui` | makes a page of a recording |
| `cwdecoder-pipe` | `python -m cwdecoder.pipe` | decodes audio that another SDR program pipes in |
| `cwdecoder-db` | `python -m cwdecoder.db` | says what a database made with `--db` holds |

To work on the code, clone the repository instead; the examples below are
written that way:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Callsign validation uses data files that are not in the package or the repository:

- `MASTER.DTA`, a Super Check Partial callsign database, from
  supercheckpartial.com;
- `Patt3Ch.lst`, the list of callsign patterns seen on the air that the
  Reverse Beacon Network publishes and keeps up to date
  (www.reversebeacon.net/pages/patt3ch.lst+36). Its format is explained in
  the network's article "How Skimmer Server Decides What to Spot"
  (reversebeacon.blogspot.com, September 2021);
- `PortPref.lst`, a list of prefixes used as portable designators, in the
  same format. The network does not publish this one.

Put them in one directory and pass it with `--data-dir`; the default is
`data`. Each file is optional. Without any of them everything still works,
and callsigns are shown unvalidated.

## Use

### Live from a KiwiSDR

```sh
.venv/bin/python -m cwdecoder.live --host kiwisdr.local --freq 7033.82
```

`--freq` is the centre of the passband in kHz; the decoder covers 5 kHz either
side of it (8.4 kHz on a receiver set up for three 20.25 kHz channels: the
program asks the receiver for its sample rate and lays itself out to match).
A page opens at `http://127.0.0.1:8765/` with:

- a scrolling waterfall (60 seconds), with a box around each decoded
  transmission;
- an **Anti-click** button that hides the key clicks around strong signals
  on the waterfall (on by default; it changes the picture only, not the
  decoding);
- an **Audio** button that plays the frequency you are tuned to (off by
  default; see [Audio](#audio));
- a **Receiver** button (or `R`) that lists the public KiwiSDRs covering
  the dial frequency, from the list behind kiwisdr.com/public, with a search
  box. Click one to listen there instead, on the same frequency; "Your
  receiver" at the top leads back. The order is by the signal-to-noise ratio
  each receiver reports, or by distance from your own receiver. Receivers
  with every channel in use are greyed out. These are other people's
  receivers: many limit how long one listener may stay, and a password is
  only ever sent to the receiver named on the command line;
- a **Save** button (or `S`) that writes the last five minutes of what the
  receiver sent to `captures/` as an I/Q recording, with a `.json` file of
  the copy made of it beside it: for when the copy is bad and the reason
  is worth finding. A dial change starts the five minutes afresh;
- a **gain** box: the receiver's manual gain in dB, starting at `--gain`.
  With **auto** ticked, as it is at the start, the decoder sets it: down at
  once when a peak comes within 3 dB of full scale, to put that peak 12 dB
  below it (by 24 dB if the peak was cut off), and up again 6 dB at a time
  after a quiet minute, never above the gain that was last typed or given. Typing a gain
  unticks it; `--fixed-gain` starts without it. This is the level of the
  stream the receiver sends, after its converter: it cannot cure a receiver
  whose antenna overloads the converter itself;
- the stations heard, labelled at their frequencies and coloured by how well
  the callsign validated. A callsign followed by another with a question mark
  (`N7UU N7US?`) was copied once and is one dot or dash away from that known
  callsign;
- one line of running text per frequency, newest text on the right, `·`
  between transmissions. Click a frequency to see its transmissions one per
  row.

#### Tuning

The box in the header shows the operating frequency in kHz. Everything on the
10 kHz of the waterfall is decoded all the time; tuning picks the frequency
whose transmissions are listed, and moves the receiver when the frequency is
somewhere else.

| To | Do |
| --- | --- |
| tune at a frequency | click on the waterfall (a click near a station lands on it) |
| tune at a station | click its label, or its frequency in the list |
| jump to the next station up or down | Up / Down arrow keys |
| enter a frequency | press F, type it in kHz (or MHz) and press Enter |
| move the dial half a waterfall (5 kHz) | PgUp / PgDn, or the ▲ ▼ buttons |
| go to the bottom of the band | End |
| change band | Shift-PgUp / Shift-PgDn, or Shift-click ▲ ▼ |
| show all frequencies again | Esc |
| turn the audio on or off | A |

Moving the dial starts the waterfall and the decoded text afresh on the new
frequency. A replayed recording has no dial, so the dial and band rows do not
work there.

#### Audio

With **Audio** on, the page plays whatever frequency is tuned: a station, or
any spot clicked on the waterfall. The signal is put at a 600 Hz pitch
through a 400 Hz wide filter, with automatic gain so that weak and strong
stations come out equally loud. It runs about half a second behind the
receiver. Nothing plays while no frequency is picked. The sound is made by
the decoder from the same I/Q stream, so it needs no second receiver channel
and works on a replayed recording too.

The receiver is set to I/Q mode with its AGC off. `--gain` sets the gain to
start with (default 70 dB), which then follows the input unless `--fixed-gain`
is given; the page warns when the input clips. The connection uses one
of the receiver's user channels and reconnects by itself if it drops.

Press Ctrl-C in the terminal to stop it; that also frees the receiver channel.

To run the same page from a file instead of a receiver:

```sh
.venv/bin/python -m cwdecoder.live --replay recording_iq.wav
```

### A recording, in the terminal

```sh
.venv/bin/python -m cwdecoder recording.wav
```

Mono WAV is treated as audio, stereo WAV as I/Q (left = I, right = Q;
`--swap-iq` for the other way round). The dial frequency is read from a
KiwiSDR-style file name (`..._7033.82_iq.wav`) or given with `--lo` in Hz.
Each signal is printed with its frequency, strength, speed and elected
callsigns, followed by its transmissions.

I/Q recordings are the better input: they cover 10 kHz instead of the 2–3 kHz
of an SSB audio recording, and have no audio filter edges. Record with AGC off.

### A recording, as a page

```sh
.venv/bin/python -m cwdecoder.ui recording.wav
```

Writes a self-contained HTML file to `views/` with the waterfall, the decoded
stations and text, and the audio with a cursor that follows playback.

### Behind another SDR program

```sh
some-sdr-program | .venv/bin/python -m cwdecoder.pipe -r 12000
```

`cwdecoder.pipe` reads audio samples from standard input (32-bit float, or
16-bit integers with `-i`, at the rate given with `-r`) and prints a line
for each frequency as its text settles:

```
700:12:CQ CQ DE OH2XYZ
1500:8:W1ABC W1ABC K
```

That is the audio frequency in Hz, the signal-to-noise ratio in dB and the
new words. It is the line format of `csdr-cwskimmer`, the skimmer of
OpenWebRX+, and `-r`, `-f` and `-i` mean what they mean there. A word is
printed once it is 8 seconds old (`--settle`), because a pipe cannot take a
word back and the decoder still revises its latest copy. `--data-dir` is
accepted as elsewhere.

### Into a database

```sh
.venv/bin/python -m cwdecoder recording.wav --db log.sqlite
.venv/bin/python -m cwdecoder.live --host kiwisdr.local --freq 7033.82 --db log.sqlite
```

`--db` also writes what is copied to an SQLite database, which is made if
it is not there; several recordings and live runs can go into one file.
Every transmission is a row with its frequency, time, speed, strength and
text. Its words are rows too, each marked as a callsign, a CQ, a report and
so on, and every callsign in it is a *sighting*. The view `heard` has one
line for each sighting:

```sh
# who called CQ, where, how often and when last
sqlite3 -column log.sqlite "SELECT call, khz, count(*), max(utc) FROM heard
                            WHERE role = 'cq' GROUP BY call, khz ORDER BY max(utc) DESC"
# everything copied from one station
sqlite3 log.sqlite "SELECT DISTINCT utc, khz, text FROM heard WHERE call = 'W1AW'"
```

A callsign is not always copied the same way. The readings on one
frequency are put to a vote, and one that lost counts as the one that won:
`copied` in `heard` is what was read and `call` what it counts as. A
station that has called CQ on a frequency over and over has that
frequency, and a callsign copied calling CQ there once or twice counts as
its callsign too if it could be a poor copy of it, such as a piece
(`W9E` of `W9RNY`). A station that answers is left as it is.

The live view writes while it runs, and other programs can read the file
meanwhile. Its latest transmissions are still being read again on every
pass: they have `final` = 0 and are replaced until they have left the
45 seconds that are decoded again. `python -m cwdecoder.db log.sqlite`
says what a file holds, and with `--reread` makes the words and sightings
again from the text, after a change to the rules or the callsign data;
words that were sent as one and are now taken apart are divided in the
stored text too. The tables are described at the top of `cwdecoder/db.py`.

#### Checked against the Reverse Beacon Network

The skimmers of the [Reverse Beacon Network](https://www.reversebeacon.net/)
spot every station they hear calling CQ, and the spots of each day can be
had as one file (Raw data on their site). `tools/rbn.py`, which is in the
repository and not in the installed package, compares a database with
them:

```sh
.venv/bin/python tools/rbn.py log.sqlite 20261227.zip
```

It answers two questions. Are the callsigns right: each callsign of the
database is looked for among the spots, on its frequency and around its
time. And what was missed: each station that nearby skimmers spotted
inside the passband while the database was listening is looked for in the
database, by signal strength. The skimmers are chosen as the three whose
stations are most nearly the ones copied (`--spotters` names others); one
far away spots many stations that cannot be heard here.

One day of 40 m during a contest (20 hours, a vertical antenna near
Boston, with `--nn`) gave this. Of the sightings of stations calling CQ,
96 % were of a callsign the network had on that frequency, and 2 % of one
where it had another (88 callsigns, mostly copied once; before poor copies
were counted as the station that has the frequency there were 180). The speed agreed
with the skimmers' (median difference 0 WPM). Of the stations that
three skimmers in New Hampshire spotted, the database had 92 % of those
they heard at 20 dB or more and 55 % of those at 10 to 20 dB (a portable
callsign written to another length, `W1AW/4` for `W1AW/4FL`, counts as
the same station). A
skimmer's dB is measured in a much narrower bandwidth than the 2500 Hz
used here, so its 30 dB is a moderate signal, not a strong one. Neither
figure is exact: a skimmer spots only stations calling CQ, and misreads
callsigns too.

### Options

| Option | Meaning |
| --- | --- |
| `--data-dir DIR` | directory with the callsign data files |
| `--level minimal\|normal\|aggressive\|paranoid` | how strict callsign validation is (default `normal`; not in `cwdecoder.pipe`) |
| `--nn [NPZ]` | read machine-sent code with the element network (`cwdecoder`, `cwdecoder.live` and `cwdecoder.pipe`); `NPZ` is another set of weights than the one supplied |

`--nn` is off unless asked for. It needs nothing installed beyond the
above: the network runs in numpy from `cwdecoder/elements.npz`. A pass
takes about twice as long with it.

Run any of the commands with `-h` for the full list.

## How it works

1. **Filter bank.** A short-time Fourier transform (47 Hz bins, 8× overlap)
   gives signal power per frequency and time.
2. **Noise floor.** Estimated per frequency from the quiet part of the power
   distribution, with a per-frame correction so that a receiver's AGC does not
   look like signal. That is one figure for the whole recording, taken from
   the channels around. Each signal's own frequency is measured as well, a
   few seconds at a time, in the moments its key is up; where that comes
   out far higher (four times the power and more) it is used instead.
   Interference passing through a frequency then counts as noise while it
   is there, and is not keyed in the pauses of the signal.
3. **Detection.** Frequencies whose strong moments stand well above the noise
   are candidates, including at the dial frequency itself. Detections closer
   than 45 Hz are treated as one signal.
4. **Per-signal baseband.** Each candidate is mixed down to zero frequency,
   resampled to 1 kHz, and its carrier located to within a few Hz.
5. **Transmissions.** The signal is cut at silences of a second or more. Each
   transmission is decoded on its own, since stations sharing a frequency
   differ in speed and strength.
6. **Keying.** A filter matched to the dot length recovers the envelope; the
   dot length is not known in advance, so a ladder of speeds (10–56 WPM) is
   tried and the best-fitting one kept. The key-down threshold follows the
   signal's level, element by element when the signal is strong enough to
   allow it. A strong signal also gets a second, lower threshold: off the
   air its gaps are 35 to 50 dB down, while fading takes 10 dB and more off
   part of a dash within a tenth of a second. What stays above the lower
   threshold next to a key-down stretch is the same element, so a dash keeps
   its faded end and one that a dip had cut in two is whole again. Edges of
   sound elements stay where the upper threshold put them. The lower
   threshold is kept above what the filter leaves in a short gap, which
   rules it out above about 30 WPM. A signal stronger still (30 dB and up)
   is looked at through a filter of half a dot as well. That one leaves
   nothing of an element in the gap beside it, so its threshold sits 24 dB
   below the strongest element nearby, at any speed: where elements were
   lost in the recordings there was still that much signal, 10 to 20 dB
   above the noise, while the gaps were at the noise. None of these
   thresholds goes nearer than 12 dB to the least the envelope reaches
   within the last and next half second or so: when a steady carrier sits
   under the keying, that least is the carrier, and it is not keyed.
   How deep the fading is, is measured: the dashes of a steady signal are
   all of one level, give or take the noise, and in fading they lie 10 dB
   and more apart within ten seconds. Where they do, elements are judged
   against their neighbours on a weaker signal than otherwise, and the
   threshold sits lower. A steady signal keeps the higher thresholds, which
   noise and interference seldom reach.
7. **Timing.** Dots, dashes, element gaps, letter gaps and word gaps are each
   measured from the transmission rather than assumed to be 1:3:1:3:7. Hand
   keys, bugs in particular, are far from those proportions. The word gap is
   placed where an operator's spaces fall into two groups, so that the wide
   letter spacing used when passing traffic is not read as word breaks. In a
   long transmission a few spaces always land between the groups; one in
   twenty may, without hiding the break. A steady sender makes no marks
   between a dot and a dash in length; one that turns up beside a space too
   long by what the mark lacks is a dash that lost an end in a fade, and
   gets it back, provided the signal in that part of the space was faint
   and not gone. (An echo that stretches a dot into the letter space
   gives the same lengths, which is why timing alone does not decide.)
8. **Text.** Elements become characters and words. A group of elements that
   is not a Morse character is cut at its widest gap, which recovers letters
   an operator ran together. Procedural words sent
   without a gap (`CQCQ DEK2P`) are separated, and so is a contest
   exchange run together (`TU5NNON` is `TU 5NN ON`) and a CQ sent as one
   word with the contest and the callsign (`CQRACKA8JBK` is
   `CQ RAC KA8JBK`).
9. **Doubtful elements.** A mark close to the boundary between dot and dash,
   or a space close to the boundary between letter and word space, could be
   either. Each gets a cost for being read the other way: its distance from
   the boundary, measured in how unevenly this operator keys. The few
   cheapest in each group of words are tried the other way round, and a
   reading is taken when it is better text by more than the timing it goes
   against. Better text means a known callsign, a word sent twice in the
   same transmission (callsigns nearly always are), a word from a list of
   CW abbreviations and common words, or fewer patterns that are not
   characters. Cleanly keyed code has no doubtful elements and is never
   touched. This turns `HOL IDAYS` into `HOLIDAYS` and `K2PBK` into `K2P BK`.
   Where fading was measured (step 6), elements that a fade took whole are
   looked for as well, since half of them are down in the noise where no
   threshold finds them. A dot gone from inside a letter leaves two letters
   and a space as long as a letter space; a dash that lost an end leaves a
   dot beside a space two units too long; a dash cut in two leaves two
   dots. In a stretch that does not read as words each is tried, alone and
   in pairs, and the reading is taken that does: `BEENORE` is `BEFORE`,
   `AB WUT` is `ABOUT`. Only a word that stands in the lists as it is
   counts, and elements are only given back, never taken away.
10. **Readability check.** A transmission is dropped if it is too weak (below
   −8 dB), too ragged in timing, mostly isolated dots and dashes, broken into
   single letters, or full of patterns that are not characters. Showing
   nothing is preferred to showing noise as text.
11. **Callsigns.** Callsign-shaped words are classified (known, typical
    pattern, unusual, unallocated prefix) and repeats of the same call on a
    frequency vote, so that `N7US` copied three times outweighs one `N7U`.
    Traffic words run together with a greeting or a report among them
    (`ES73DE`, `UR5NN`) have the shape of a callsign and are not counted,
    unless the database lists them.
    A winner that is not a known callsign and was copied only once is
    compared with the database: if exactly one known callsign is a single
    dot, dash or letter space away, or the copy is the beginning of exactly
    one, that callsign is shown beside it as a suggestion. It is never
    substituted. In a test that corrupted one element of known callsigns the
    right one came back 73% of the time and a wrong one never; the remainder
    had more than one candidate.

### The element network

With `--nn`, step 6 has a second reader. Once the speed of a transmission
is known, a small convolutional network (ten blocks of two layers, 40
channels, 160 000 weights) is given what the decoder already has of that
signal and says for every eighth of a dot length what the key was doing
there: dot, dash, or the space between elements, letters or words. Its
inputs are worked out from the baseband, not learned:

- the power in a filter one dot long, in dB over the measured noise;
- the same in a filter half as long;
- the first against the key-down level around it, which is what a fade
  changes;
- how far the phase turned since the last step: steady under a carrier,
  anything at all in noise;
- the power a little way off the frequency on both sides, where keying
  leaves nothing and static and neighbours do.

So the network never has to learn speed, gain or frequency, and what it
looks at spans about 40 dot lengths either way, three or four characters. Only where the key was
down and up is taken from it. The timing fit, the word list and everything
else in steps 7 to 11 work on its marks as they do on the thresholds'.

It has learned machine timing, so its reading is taken only where its
marks are as regular as a machine's; a hand-keyed transmission goes back to
the thresholds. Where both readings exist and the thresholds' words are
clearly the more plausible ones, those words are taken. With the network,
transmissions are reported down to −13 dB in place of −8 dB.

In a pause the network now and then takes a bump of the noise for a dot,
and an `E` stands where nothing was sent (`= WEEKLY` came out as
`=E WEEKLY`). A dot that was sent is about as strong as the marks around
it. One that stands alone, under 2.8 times the noise and under 35% of its
neighbours, is left out; dots inside a letter and dashes are not touched.
Where the network's reading of a piece does not pass the readability
check, the thresholds' reading is tried before the piece is given up.

The network was trained on simulated signals only (`nn/`): random text at
10 to 45 WPM, from −12 to 48 dB, through simulated fading of several
kinds, with static, a carrier nearby or a neighbouring station on some of
them. No recording was used in training. Results are under
[With the network](#with-the-network).

Live mode re-decodes the last 45 seconds every 2 seconds and merges the result
into what was already copied. Three things are carried from one pass to the
next for each frequency:

- the speeds heard there, which are tried before the ladder of step 6;
- the letter and word spacing of the longer transmissions, which a short one
  at the same speed borrows (`TU K` has too few spaces to show that its
  operator leaves six units between letters);
- callsigns copied there at least twice, which count as known when doubtful
  elements are settled.

A transmission that lasts longer than the 45 seconds is kept as it was read
while all of it was in view, and each pass adds what has been sent since.

Signal strengths are key-down power over noise in a 2500 Hz bandwidth.

## Layout

```
cwdecoder/
  decoder.py     the signal processing and decoding (steps 1–10)
  elements.py    the element network that reads the keying with --nn (weights: elements.npz)
  lexicon.py     words and callsigns that settle doubtful elements (step 9)
  english.py     common English words, for dividing words that were run together
  callsign.py    validation data, classification, voting and suggestions
  morse.py       the code table
  wavio.py       WAV input
  __main__.py    command line for recordings
  ui.py          static HTML viewer (template: viewer.html)
  kiwi.py        KiwiSDR WebSocket client
  receivers.py   the public list of KiwiSDRs
  live.py        live engine, audio and web server (page: live.html)
  pipe.py        audio on standard input, text lines out, for other SDR programs
  db.py          what was copied, in an SQLite database (--db)
  synth.py       synthetic CW for tests and benchmarks
  score.py       transcripts, and scoring a copy against one
tests/           pytest suite
truth/           transcripts of recordings (what was actually sent); only the recipe is kept here
tools/bench.py   character error rate on synthetic signals, by speed and strength, with jitter and fading
tools/cer.py     character error rate against the transcripts in truth/ (-k: errors by kind)
tools/w1aw.py    fetches the ARRL code practice files, audio and text
tools/record.py  records I/Q from a KiwiSDR, at once or at a set time
tools/bulletins.py   rebuilds the W1AW bulletin transcripts from the ARRL's pages
tools/snr2013.py     the fldigi noise test of January 2013, repeated on this decoder
tools/simfade.py     compares the decoder's errors on simulated fading with those on a recording
tools/rbn.py         checks a database written with --db against the spots of the Reverse Beacon Network
nn/              training of the element network: examples, model, training, export (needs PyTorch; NOTES.md: what was tried)
nn/planted.py    the decoder's errors on known text planted in recordings, with and without the network (no PyTorch)
trainer/         a practice page for single characters (open reflex.html in a browser)
```

## Tests and benchmark

```sh
.venv/bin/python -m pytest tests
.venv/bin/python tools/bench.py
```

The benchmark decodes synthetic signals and reports the character error rate.
On machine-sent code the decoder is essentially error-free down to −3 dB at
speeds up to 30 WPM, degrades through −6 dB (about 1% at 30 WPM, 17% at
50 WPM), and reports nothing at −9 dB. With 15% timing jitter the error rate
is 1–2% down to −3 dB at speeds up to 30 WPM (2.3% in one cell). Settling doubtful elements
(step 9) accounts for a good part of that: without it the same signals give
1–3%, and on three longer test texts it cut the errors of jittered keying by
half to two thirds. Those texts are made of callsigns, abbreviations and
ordinary words, most of which are in the word list, so the gain on text the
list has never seen will be smaller.

A third table has machine keying that fades by 10 dB three times a second,
so that part of every dash is well below the rest of it. With a strong
signal (20 dB) that is copied with 0 to 1% errors at every speed from 12
to 50 WPM; at 10 dB, 0 to 0.4% at 12 and 20 WPM, 23% at 30, 4% at 40 and
at 50; at 5 dB, 1% at 12 WPM and 18% at 20. The lower thresholds that
measured fading brings (step 6) took the 10 dB figures at 30 and 40 WPM
down from 35% and 14%, and put a character or two in error at 20 dB,
where there were none. Following the fades that far down costs a steady
signal a little as well: at 5 dB two cells of the first table show 0.4%
and 1.6% where there were no errors before.

These are synthetic results: made-up text, keyed by `synth.py`.

### Against text that was really sent

```sh
.venv/bin/python tools/w1aw.py                  # fetch the ARRL's practice files
.venv/bin/python tools/cer.py --snr 20,0,-6     # score every transcript in truth/
.venv/bin/python tools/cer.py truth/arrl_260304_10wpm.txt -d    # one, with the differences
```

`tools/cer.py` decodes a recording, lines the copy up with a transcript of
what was sent, and reports the character error rate: substitutions,
characters lost and characters added, over the characters sent, spaces
included. Text copied before the transcript starts or after it ends is not
counted. `-d` prints each place where the two differ.

A transcript is a text file in `truth/`; its recording is the WAV file of
the same name in `captures/`, or the one named in a `# recording:` line.
For part of an I/Q recording, `# freq:` gives the station's frequency in
kHz and `# from:` / `# to:` the seconds it covers. The full format is at
the top of `cwdecoder/score.py`.

Two sources of transcripts:

- **ARRL code practice files.** W1AW's practice runs are published as MP3
  with the exact text beside each. `tools/w1aw.py` fetches them (it needs
  `ffmpeg`). They are studio files, without noise or fading, so
  `tools/cer.py` adds white noise at the levels given with `--snr`. The
  text is QST prose, not the callsigns and abbreviations the word list was
  built from. It is the ARRL's and is not kept in this repository.
- **Off-air recordings.** `tools/record.py` records I/Q from a KiwiSDR, at
  once or at a set time (`--at 20:58 --minutes 92`), and
  `tools/cer.py --draft recording.wav --freq 3581.5 --from 300 --to 660`
  prints the decoder's copy as a transcript to correct by hand. W1AW sends
  practice and bulletins on a fixed schedule
  (www.arrl.org/w1aw-operating-schedule), on 3581.5, 7047.5 and 14047.5 kHz
  among others.

On the eleven practice files of March 2026 (43 000 characters over three
noise levels):

| Speed | +20 dB | 0 dB | −6 dB |
| --- | --- | --- | --- |
| 5 WPM | 0.6% | 0.6% | 0.6% |
| 7.5 WPM | 0 | 0 | 0 |
| 10 WPM | 0 | 0 | 0 |
| 13 WPM | 0.2% | 0.2% | 0.2% |
| 15 WPM | 0 | 0 | 0 |
| 18 WPM | 0 | 0 | 0.1% |
| 20 WPM | 0 | 0 | 0.3% |
| 25 WPM | 0 | 0 | 0.7% |
| 30 WPM | 0 | 0 | 1.8% |
| 35 WPM | 0 | 0 | 3.9% |
| 40 WPM | 0 | 0 | 6.2% |

From 13 WPM up this agrees with the synthetic benchmark. Below that the
files send 15 WPM characters with long pauses between them, and the pauses
between words pass one second, where the decoder ends a transmission; at
5 WPM the letters themselves come a second and a half apart. The pieces
are put back together: a row of them, each with its letters far apart or
too short to tell, close in time and alike in speed and strength, is one
sender and is decoded again as a whole. (Before that, 10 WPM gave 10%
errors and 5 WPM copied nothing.) Off the air, a W1AW 10 WPM practice run
on 80 m went from 12.5% to 1.2%. The two errors at 13 WPM are a procedural
sign the code table does not have, printed as `*`.

On this text the word list makes no difference to speak of. At −6 dB, with
nothing but noise against perfect keying, the 20 to 40 WPM files give 281
errors with it and 285 without (`--no-lexicon`). Its gain on the synthetic
benchmark comes from jittered keying of text it does know.

This is real text but not a real channel.

### Off the air

Seventeen recordings of W1AW's 18 WPM code bulletins on 7047.5 kHz, made in
June 2026 through four KiwiSDRs 100 to 200 km from the transmitter, have
transcripts in `truth/` (`w1aw_*.txt`): 40 666 characters. The text is the
published bulletin, corrected to what W1AW keys: `DASH` for a hyphen, `=`
between paragraphs, `<AS> QST DE W1AW` inserted every ten minutes. Only
differences that recurred in several copies were changed. Each transcript
is cut to the part of the bulletin its recording holds.

The bulletins are the ARRL's text and are not in this repository.
`truth/bulletins.json` holds how each transcript is made from the bulletin
as the ARRL publishes it, and `tools/bulletins.py` fetches the pages and
writes the transcripts, checking each against a checksum. The recordings
are kiwirecorder files and are not in the repository either;
`truth/captures.txt` lists the directories where `tools/cer.py` looks for
them.

| Recording (UTC) | Receiver | Bulletin | Signal | Sent | Errors | CER |
| --- | --- | --- | --- | --- | --- | --- |
| Jun 22 2058 | Carmel NY | ARLP025 | 34 dB | 2013 | 3 | 0.15% |
| Jun 22 2118 | Carmel NY | ARLP025 | 36 dB | 843 | 0 | 0.00% |
| Jun 22 2358 | Carmel NY | ARLP025 | 30 dB | 2599 | 7 | 0.27% |
| Jun 23 0259 | MA/CT border | ARLP025 | 25 dB | 2761 | 12 | 0.43% |
| Jun 23 2059 | MA/CT border | ARLP025 | 26 dB | 2960 | 15 | 0.51% |
| Jun 24 0001 | Sutton MA | ARLP025 | 31 dB | 3114 | 6 | 0.19% |
| Jun 24 0301 | Sutton MA | ARLP025 | 24 dB | 2925 | 24 | 0.82% |
| Jun 24 2058 | Carmel NY | ARLP025 | 34 dB | 2862 | 7 | 0.24% |
| Jun 24 2358 | Carmel NY | ARLP025 | 34 dB | 2167 | 20 | 0.92% |
| Jun 25 0259 | MA/CT border | ARLP025 | 19 dB | 2343 | 43 | 1.84% |
| Jun 25 2359 | MA/CT border | ARLD025 | 25 dB | 1927 | 11 | 0.57% |
| Jun 26 0259 | MA/CT border | ARLD025 | 17 dB | 1927 | 27 | 1.40% |
| Jun 26 2059 | MA/CT border | ARLD025 | 28 dB | 1927 | 334 | 17.33% |
| Jun 29 2101 | Sutton MA | ARLP035 | 25 dB | 2341 | 6 | 0.26% |
| Jun 29 2359 | MA/CT border | ARLP035 | 26 dB | 2825 | 75 | 2.65% |
| Jun 30 0259 | MA/CT border | ARLP035 | 17 dB | 2481 | 73 | 2.94% |
| Jun 30 2059 | MA/CT border | ARLP035 | 22 dB | 2651 | 63 | 2.38% |
| All | | | | 40666 | 726 | 1.79% |

Every one of these signals is far stronger than anything the synthetic
tables call difficult, and strength does not predict the error rate: the
channel does. The recordings near 0300 UTC fade by 10 dB and more within a
single dash. When this set was first scored the figure was 7.2%, and those
recordings stood at 14 to 16%; the lower thresholds and the short filter
of step 6 and the word-gap search of step 7 came out of it. In the Jun 26 2059 recording
the signal drops by 35 dB twelve minutes in, and what follows, at −7 dB, is
mostly lost.

What is left, by cause: that weak stretch, about 300 errors; elements or
parts of them lost in fades, about 350, in places where the signal is 20 dB
and more below the elements next to it; unreadable patterns, half of them
commas, about 70. In two recordings from one receiver a steady carrier
comes up near the frequency for seconds at a time. On Jun 26 it is within
1 Hz of W1AW and 12 to 20 dB below it, and that is copied now. On Jun 29
it is 3 Hz away and as strong as W1AW or stronger, and about 50 errors
fall where it is on: two signals 3 Hz apart are one signal to this decoder.

Interference of another kind was recorded on 80 m in December 2026:
something 500 Hz wide and 25 dB below W1AW, drifting upward across its
frequency in four minutes. With one noise figure for the whole recording
it was keyed in every pause of the signal, and of the 350 characters W1AW
sent while it passed, 60 were wrong. With the noise measured on the
frequency itself (step 2) it is 40. What is left are elements lost where
W1AW fades down into it.

It is one station, one speed and one band. The settings were not pushed to
the best figure for that reason, but they have not met other signals yet.

### With the network

```sh
.venv/bin/python tools/cer.py truth/w1aw_06*.txt --nn
.venv/bin/python tools/bench.py --nn
```

The same recordings and transcripts, read with `--nn`:

| Set | Sent | Thresholds | Network |
| --- | --- | --- | --- |
| W1AW bulletins, June 2026, 40 m, four receivers (the table above) | 40 666 | 726 (1.79%) | 295 (0.73%) |
| W1AW bulletins and practice runs, December 21 and 22, 2026, 80 m and 40 m, one receiver | 20 123 | 256 (1.27%) | 102 (0.51%) |
| W1AW bulletin, December 28 and 29, 2026, 80 m, the second in fast, deep fading | 4 052 | 194 (4.79%) | 86 (2.12%) |
| ARRL practice files with white noise, −6 dB | 14 481 | 308 (2.13%) | 202 (1.39%) |
| the same, 0 dB | 14 481 | 9 (0.06%) | 50 (0.35%) |
| the same, +20 dB | 14 481 | 5 (0.03%) | 57 (0.39%) |

Where the gain is: fading and weak signals. The five June recordings near
0300 UTC, which fade within single dashes, go from 179 errors to 50; the
weak stretch of Jun 26 2059 from 334 to 128; the December practice runs at
20 to 35 WPM from 117 to 24. The bulletin of December 29 fades by 18 dB
for a fraction of a second at a time, with sound elements either side:
172 errors in 2509 characters with the thresholds, 80 with the network. In white noise at −6 dB the 30 to 40 WPM
files go from 283 errors to 161.

Where it loses: slow code sent with long pauses. Most of the errors it
adds on clean and 0 dB practice files are in three of them (5 WPM at
+20 dB: 3 errors become 48; 13 WPM at 0 dB: 2 become 24; 7.5 WPM at 0 dB:
0 become 11), and off the air the 5 and 7.5 WPM runs go from 20 errors to
53. The network was trained on letters three units apart and has not seen
that spacing. Part of it was noise taken for a dot in the long pauses:
with such dots left out (see [The element network](#the-element-network))
the 7.5 WPM file at 0 dB went from 48 errors to 11. Elsewhere on strong
signals it adds an error in a few thousand characters.

What these figures are not: a test on recordings the method had never
seen. The network itself saw no recording, but the rules around it (when
its reading is taken, how a dash it cut in two is mended) were settled
while looking at these same June and December recordings. Hand-sent code
is not in them at all; there the network's reading is seldom taken and it
changes little.

#### Known text planted in real noise

`nn/planted.py` finds an empty frequency in a recording, adds machine-sent
code of random text there at a known strength, and decodes that frequency.
In ten off-air recordings from 80 m and 40 m, steady code at 18 WPM gave
these character error rates (key-down strength, in 2500 Hz):

| | 0 dB | −3 dB | −6 dB | −9 dB | −12 dB |
| --- | --- | --- | --- | --- | --- |
| Thresholds | 1.8% | 7.5% | 14.8% | 97.4% | 98.7% |
| Network | 0.2% | 0.9% | 5.4% | 13.5% | 63.5% |

With simulated fading, modelled on the night recordings, the network gives
14.2% at 0 dB and 44.2% at −6 dB; the thresholds give 57.7% and 90.5%. To
try it on a recording of your own:

```sh
.venv/bin/python -m nn.planted net=cwdecoder/elements.npz -- recording_iq.wav
```

A recording named more than once gets another signal each time. The table
is from ten recordings named three times each, 30 signals to a figure. The
recordings are not in the repository.

### Training the network

Training needs PyTorch, which the decoder does not; a second environment
keeps it apart:

```sh
python3 -m venv .venv-nn
.venv-nn/bin/pip install numpy scipy torch
mkdir -p nn/runs
.venv-nn/bin/python -m nn.data train 24000 nn/runs/train.pkl   # simulated examples
.venv-nn/bin/python -m nn.data test nn/runs/test.pkl           # a test set, made as audio
.venv-nn/bin/python -m nn.train E 12000                        # input E: all five channels
.venv-nn/bin/python -m nn.evaluate E
.venv-nn/bin/python -m nn.export E my_elements.npz
.venv/bin/python -m cwdecoder recording.wav --nn my_elements.npz
```

On an Apple M-series machine the training itself takes about ten minutes. The weights
supplied were trained on machine keying only. `nn/data.py` as it stands
makes half its examples with uneven, hand-like keying; a network trained
on that mix did no better on the recordings, so it was not kept. `nn/NOTES.md` records what else was tried.

## Limitations

- Fading within an element is handled for strong signals (step 6): from
  about 30 dB at any speed, from about 17 dB up to 25 WPM, and from weaker
  than that where the fading is deep enough to be measured. Below that
  there is not the room above the noise, and a dash that arrives at half
  its length still gives `NER` for `NEW`. An element more than about 24 dB
  below its neighbours is lost at any strength, unless the words around it
  give it back (step 9), and the word lists are short: `EXCELLENT` and
  `SUNRISE` are not in them.
- Word breaks are a judgement call when an operator's word gaps are close to
  the letter gaps. The word list settles the cases it knows; a missed or
  added break in a word it does not know stays.
- Settling doubtful elements can pick a wrong reading that happens to be a
  word or a known callsign. Short known callsigns are the likeliest case,
  since so many exist; they are given less weight for that reason.
- Off-air accuracy has been measured on one station (W1AW, mostly 18 WPM,
  40 m and 80 m); see [Off the air](#off-the-air).
- The element network (`--nn`) helps with machine-sent code only. It makes
  slow code with long pauses (5 and 7.5 WPM practice runs) worse, adds an
  occasional error on strong clean signals, and about doubles the work.
  Its figures come from recordings that were looked at while the rules
  around it were written.
- Slow code sent with long pauses is rejoined only when at least three
  pieces follow each other within five seconds; a lone short word after a
  longer silence is still dropped.
- A recording with no noise in it, such as a code practice MP3, gives "no CW
  signals found": the gain correction for a receiver's AGC follows the
  signal itself and levels the keying away. A little added noise cures it.
- Procedural signs other than `=` and `+` are not in the code table and come
  out as `*`.
- The default gain of 70 dB leaves little headroom: on a quiet band the noise
  alone peaked 8 to 12 dB below full scale, so a strong local station clips.
  Lower `--gain` for those.
- Weak, fading signals are mostly hidden by the readability check rather than
  copied.
- Signals below about −8 dB are not reported at all.
- Two stations less than 45 Hz apart are treated as one.
- A transmission already under way when decoding starts loses its first word,
  which is dropped rather than shown cut, and the next few characters may be
  wrong.
- Carrying the speed from pass to pass saves little time, about 5%: most of
  a pass goes into frequencies that turn out to hold nothing readable.
- 12 kHz is the only sample rate exercised off the air. 20.25 kHz and 48 kHz
  decode correctly in tests on synthetic signals, but no receiver in its
  20.25 kHz mode has been tried.
- The audio has one fixed pitch and filter width, and no volume control of
  its own.
- The KiwiSDR client covers what this program needs and nothing more.

## Licence

Copyright (C) 2026 Mauri Niininen, AG1LE.

This program is free software: you can redistribute it and/or modify it
under the terms of the GNU General Public License as published by the Free
Software Foundation, either version 3 of the License, or (at your option)
any later version. It is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](https://github.com/ag1le/cwdecoder/blob/main/LICENSE)
for the full text.

The transcripts, recordings and callsign data it works with belong to
others and are not part of it.
