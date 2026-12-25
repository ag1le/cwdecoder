# Notes on the element network

What was tried and what came of it, so that it is not tried again without a reason.

## Noise off the air in the training examples (24 December 2026): no gain

**Question.** The training examples use white noise with simulated static
on a fifth of them. Would noise cut from real recordings do better?

**What was done.** Clips of 40 s were cut from frequencies where the decoder
detects nothing within 100 Hz, brought to the baseband rate, and divided by
the decoder's own noise figure, so that the level is one throughout and only
the character of the noise is left. Half the examples were given such a clip
in place of white noise. Three networks of the shipped size were trained in
the same way (machine keying only, 24,000 examples, 12,000 steps): white
noise only; with clips from the December recordings of the home receiver;
with those and clips from the June 22 to 24 recordings.

**The test.** A keyed carrier of known random text was added to an empty
frequency of a recording, at a set strength over the noise measured there,
and that frequency decoded as any other: 840 signals at 18 and 30 WPM, steady
and fading, 10 to -12 dB in 2500 Hz, in ten recordings no clip came from
(June 25 to 30, and three of the home receiver).

| reader | all | 18 WPM steady -6 dB | 18 WPM steady -9 dB |
| --- | --- | --- | --- |
| thresholds | 50.6 % | 14.8 % | 97.4 % |
| shipped network (v2) | 27.3 % | 5.4 % | 13.5 % |
| retrained, white noise | 28.6 % | 5.2 % | 15.1 % |
| retrained, + December clips | 28.9 % | 5.7 % | 15.3 % |
| retrained, + December and June clips | 28.4 % | 4.9 % | 13.8 % |

**What was learned.**

- Training on real noise changes nothing that can be measured. Training the
  same network again moves the result by about a point, which is more than
  the noise does.
- The home receiver's winter noise is close to white once the decoder has
  taken out the level: mean power 1.2 times its figure, samples 10 dB up
  0.36 % of the time, and a signal planted at -6 dB reads as it does in
  white noise.
- Summer static on the June recordings is another matter: mean power 3.0
  times the decoder's figure, a half second 6 dB up in 23 % of the clips.
  A steady 18 WPM signal at -9 dB that the shipped network reads with 0.9 %
  errors in white noise gets 13.5 % there.
- The network keeps its lead over the thresholds in real noise: about half
  the errors, as in the simulated tests.
- Not found out: what is lost in the static, letters under a crash that no
  reader could recover, or stretches the gate hands back to the thresholds.
  That is the question to answer before anything else is tried against
  static.

**Limits.** Machine-sent random text only, nothing about hand keying. Clips
are from frequencies clear of any station by 100 Hz, so the clicks beside a
strong signal are not in them. The December clips include the 80 m and 40 m
W1AW recordings of 21 December, off the W1AW frequency.

**Worth keeping from it.** Planting known signals in real recordings is a
better test of weak-signal reading than white noise, and the recordings by
date are the split to use (train on some days, test on others). The test is
`nn/planted.py`, and `nn/noise.py` finds the empty frequencies for it. The
changes that trained on the clips were not kept, and the recordings are not
in the repository.
