# Is the six-body twin the right model?

> **Older study.** Every model here is fitted to the thermometers and one tracked surface feature; the ranking was not
> repeated with the image fit used in `METHOD.md`.

Short answer: it is good enough to be useful, but it is not the only model that works and not always the best one. With simulated instruments alone, nobody can show which model is right for a real AFM.

## The test

- **16 new stand-in instruments.** Eight resemble the twin: same diagram plus one body, scattered values, extra heat loss. Eight are built differently: eight bodies wired at random, more scatter, and creep that outlasts the temperature change.
- **Same information for every model:** the sensor readings and the tracked feature from one heating run.
- **Four heating programmes for scoring,** never used for fitting: hot and fast, gentle, short spike, two pulses. "Hot and fast" equals the held-out programme of the summary; the other three are new.
- **Score:** error in the predicted movement during one 256 s scan, for scans started every minute. That is what distorts an image. Values below are height errors: geometric mean over programmes, median over instruments.

48 models were run: the twin, 24 reduced or changed versions of it, 20 with random wiring, and 3 without heat physics (`reports/7_model_comparison.png`).

## What matters and what does not

| Model | Like the twin (nm) | Built differently (nm) |
| --- | ---: | ---: |
| No correction | 423 | 521 |
| Nothing fitted | 63 | 206 |
| **Full twin** | **9** | **43** |
| Without sample / tip mount / frame | 9 / 10 / 20 | 43 / 61 / 62 |
| Without holder / scanner | 18 / 27 | 39 / 91 |
| Without the stage to holder link | 126 | 137 |
| 3 bodies / 2 bodies | 33 / 63 | 104 / 136 |
| Links fitted, nm/K not | 92 | 188 |
| nm/K fitted, links not | 11 | 83 |
| Perfect stage, no controller | 62 | 144 |
| Only one thermometer, S1 (holder top) | 6 | 35 |
| No physics: delayed copies of the setpoint | 65 | 162 |
| No physics: Gaussian process | 143 | 171 |
| No physics: live sensor readings | 19 | 19 |

- **Needed:** a path from stage to holder, a slow body behind it, passive cooling, and fitting the nm/K values.
- **Hardly needed for prediction:** the sample or the tip mount, one at a time. Leaving out the frame doubles the error on instruments like the twin. Removing all but two or three bodies hurts more.
- **More sensors did not help this fit.** S1 alone did as well or better. With a wrong diagram, extra sensors can pull the links the wrong way. This came out of the comparison itself, so it needs a fresh test before anyone relies on it.

## Other models that give the same answer

- **Wrong diagrams.** Of 20 random wirings, 6 came within 25 % of the twin's height error or beat it on instruments like the twin, and 6 on instruments built differently. Others were up to 22 times worse.
- **Same diagram, other values.** Thirty fits of one record, started from disturbed textbook values, agree on the peak drift to about 1 %. They put the peak temperature of the tip mount anywhere from 1 to 31 K (`reports/8_many_fits_same_drift.png`).

So the twin predicts movement. It does not reveal how heat flows inside the microscope.

## How to choose and validate a model

1. **Rank models without touching the test:** fit on heating and hold, then forecast the cooling part of the same run. This ranking agreed moderately with the real one (rank correlation 0.59 and 0.45). It did not pick the best model in either group, so it is a rough guide only.
2. **Score once on programmes nobody has used.** Done here, but on simulated instruments.
3. **Measure a real AFM.** Record two heating runs with a tracked feature, fit on one and predict the other. This is the only step that can show that the model holds in reality, and it has not been done.

"Best" always means best among the models tried, for this score. Several models beat the full twin somewhere in the table. With 48 models and 8 instruments per group, some of those wins are luck, so the twin was not swapped for a winner.

## A promising next model

The twin can forecast a scan before it starts. The live-sensor regression cannot, but it copes better with an unknown instrument. Combining them, with the twin forecasting and the sensors correcting during the scan, is the obvious next candidate. It is not built or tested.
