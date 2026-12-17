# TEAM ONE — When Heat Bends the Image: a Digital Twin of Thermal Drift in AFM

**MIC Hackathon 3 — Challenge 2.10** (digital twin of thermal drift in AFM). Team: Anders Källberg, Eduard
Duta-Costache, John Tember.

Read our 2-page scientific report in [`docs/Thermal_Drift_Twin_Report.pdf`](docs/Thermal_Drift_Twin_Report.pdf),
watch the 2-minute video [`reports/video/drift_video.mp4`](reports/video/drift_video.mp4), explore
the walkthrough in [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb), and inspect our final predictions (fresh test) in
[`reports/submissions/blind_test_predictions.csv`](reports/submissions/blind_test_predictions.csv).

## Summary

Heating an AFM stage makes the microscope's parts expand at different speeds, so the sample creeps under the tip by
hundreds of nanometres. An image takes minutes to record, line by line, so this **drift** bends it. Our small model
turns a heating plan into drift. It is fitted from ordinary scans, with no extra sensors. Its forecast plans the
heating, steers the tip, or repairs the image. With no real data available, we tested it on simulated microscopes it
had never seen. Within one 4-minute scan it missed a median of **2.6 nm in height and 0.55 nm sideways**, about **100
times better** than assuming the drift keeps its recent speed (353 and 58 nm).

## 1. The problem: why heating bends the image

![The AFM scans line by line; when heat moves the surface during the scan, the image bends](reports/video/scan.gif)

An AFM scans one line per second, so a 256-line image takes over four minutes. If the sample moves meanwhile, each
line lands at a different place (above: the blue frame is the scanned area). Steady sideways movement shears the
image, changing movement bends it, and vertical movement adds a slope.

Heating the stage causes this movement. Stage, sample, holder, scanner, tip mount and frame expand at different
speeds, so the sample keeps moving after the stage has reached its temperature. The challenge asks for a **digital
twin**: a model that turns a heating plan into temperatures, four holder thermometer readings, x, y, z drift, and the
recorded image.

## 2. The model: six parts that store and pass on heat

![Heat spreads through six parts; each part's warming moves the sample](reports/video/model.gif)

The twin has six parts that store heat, joined by nine heat paths to each other or to the room. A controller heats
the stage along the plan; cooling is passive. A part that warms by $\Delta T_i$ pushes the sample by $\mathbf{c}_i$
per kelvin, in x, y and z. The drift is the sum of the pushes:

```math
\mathbf{d}(t) = \sum_{i=1}^{6} \mathbf{c}_i \, \Delta T_i(t)
```

Slow parts such as the frame keep warming after the stage stops, so the drift continues during the hold (shaded band
in the clip: heater on). The twin also predicts the four thermometer readings.

Assumed: each part's heat capacity, the thermometer response, the controller, and a cantilever bending of 5 nm per
kelvin of tip-mount warming (reported, not used). **Fitted per microscope: 27 numbers**, the 9 heat paths and the 18
pushes (six parts × x, y, z).

## 3. Calibration: fitting the model from ordinary scans

![Strips of the heated scans matched to the reference image give the drift](reports/video/fit_from_images.gif)

1. Take one image while everything is cold and still: the **reference**.
2. Heat the stage once (40 K at 4 K/min, 30 min hold, cooling) and keep scanning: 25 images.
3. Slide each strip of 16 lines over the reference until it lines up (above). The slide is the drift at that moment.
   Each line gets its own small height offset, as real AFM lines do.
4. Adjust the 27 numbers until the model's drift matches, each kept near its handbook value.

No thermometers are needed. **Three ways to fit the same twin:** (1) from scans, as above, our default; (2) from the four
holder thermometers plus one tracked spot, instead of scans; (3) from scans and thermometers at once
(`calibrate(..., use_sensors=True)`). The thermometers inform the heat paths; the pushes always need a measured
movement (scans or spot). Scans alone fit best (section 5 and 7).

## 4. The test: predicting drift on microscopes it has never seen

There is **no real data**, so a **hidden simulator** plays the microscope. It has secret values, and two in three are
built differently from our model (heat spreading gradually through each part, or eight parts joined at random with
slow creep). It moves a real AFM image of copper particles, and we record noisy simulated scans. For each of 60
hidden microscopes we:

1. make its calibration scans;
2. fit the twin to them (section 3);
3. ask the twin for the drift under a new, random heating plan, and lock that prediction with a checksum;
4. only then compare it with the hidden microscope's true drift.

We compare drift, not parameters: most hidden microscopes have no matching parameters. The **score** is the drift a
method gets wrong during one 256 s scan, with $e$ the predicted minus the true drift, over scans started every minute
(likewise sideways):

```math
s_z = \sqrt{\frac{1}{N}\sum_{k=1}^{N} \left(e_z(t_k+\tau) - e_z(t_k)\right)^2}, \qquad \tau = 256\ \mathrm{s}
```

We ran a **fresh** test and a **harder** one, whose microscopes differ more from our textbook values, creep, wobble at
random, feel a swinging room temperature and give noisier images.

## 5. Results

![New heating on a hidden microscope: the twin predicts first, then the truth is shown](reports/video/blind_test.gif)

The clip: one hidden microscope's new heating plan (left), the twin's forecast (drawn first) and the true drift (drawn
on top). All 60 microscopes, nm wrong in one scan (median; 95 % interval for ours):

| | Method | Fresh, height | Fresh, sideways | Harder, height | Harder, sideways |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline | No correction | 422 | 67 | 426 | 77 |
| Baseline | Simple guess: the drift keeps its speed of the last 2 min | 353 | 58 | 287 | 72 |
| Baseline | Live thermometers: drift predicted from the 4 thermometer readings during the scan | 19 | 3.7 | 22 | 6.4 |
| Baseline | No heat physics: a smooth response to the heating plan, fitted to the same image drift | 90 | 13 | 114 | 23 |
| Ours, other data | Our twin, fitted to the 4 thermometers + one tracked spot (instead of images) | 15 | 3.8 | 20 | 6.7 |
| **Ours** | **Our twin, fitted to images** | **2.6** (2.0–3.7) | **0.55** (0.43–0.78) | **7.4** (5.1–8.3) | **2.5** (2.3–2.9) |

"Live thermometers" is a regression from the four holder thermometers to the drift, fitted on the calibration run.
It needs the thermometer readings while the scan runs, so it can correct but never forecast before a run.
"No heat physics" replaces the six parts and heat paths by a generic curve fit: the drift is a weighted sum of the
heating plan smoothed over eight time scales (20 s to 2 h), with the weights fitted to the same image drift as our
twin. It shows what the heat model adds.

- **Better than the simple guess on all 60 microscopes** of the fresh test (the dots below: colour left of grey).
- **The physics does the work:** without heat physics, the same image data gives 90 nm wrong.
- **Where it failed, and the fix:** on the harder tests 4 to 7 of 60 forecasts failed (over 50 nm sideways). The strip
  matching took the scan lines' height offsets for movement and lost track. One offset per line fixed it. The two tests
  in the table ran before this fix (code version `2ab5837`, recorded in each `lock.txt`). With the fixed code, a new
  fresh test gave 2.0 nm in height and 0.60 nm sideways (1 of 60 failed, at 53 nm; seed 20261226), and a new harder
  test 6.4 and 2.4 nm with 0 of 60 failed (seed 20261227).

![Each dot is one hidden microscope: grey is the simple guess, colour is the twin](reports/video/score.gif)

One dot per microscope of the fresh test, log scale, one row per kind: grey is the simple guess, colour the twin. The
gap of two orders of magnitude is the summary's "100 times".

Every test, with both scores and intervals: [`reports/exam_summary.md`](reports/exam_summary.md); per microscope:
[`reports/submissions/blind_test_scores.csv`](reports/submissions/blind_test_scores.csv).

## 6. Three ways to use the forecast: before, during and after the scan

Before a run starts, the fitted twin forecasts its drift second by second from the heating plan. That forecast has
three uses:

| When | Use | What it does |
| --- | --- | --- |
| **Before** the run | **A. Plan the heating** | try heating plans on the twin and pick one that keeps the drift small during the scans you care about |
| **During** the scan | **B. Steer the tip** | move the tip by the forecast drift as it scans, so it stays over the spot it should image |
| **After** the scan | **C. Repair the image** | move each pixel of a finished image back to where the tip really was |

**A. Plan the heating.**

![Heating fast, heating slowly, and heating fast then holding](reports/video/heating_plans.gif)

One scan after three ways to heat by 40 K, as predicted. Fast, scan at once: the sample rises 840 nm during the scan,
so the image is a ramp. Ten times slower: 268 nm. Fast, then wait 41 min: 19 nm, particles visible. Without
correction, waiting is what helps.

**B. Steer the tip** and **C. Repair the image.**

![Steer, undo, merge](reports/video/corrections.gif)

Left, **steering**: the image comes out straight. Middle, **repair**: a slanted patch on a larger canvas (grey: never
measured). Right, a variant of repair: two scans with lines along x and y merged into one. **With steering or repair,
there is no need to wait:** heating fast and scanning at once leaves 23 nm in height and 3.1 nm sideways, instead of
864 and 60 nm.

## 7. Two options we also tested

- **Thermometers as well as images** (`calibrate(..., use_sensors=True)`): slightly worse (height 2.1 → 3.5 nm fresh,
  6.9 → 9.6 nm harder; seeds 20261222/23), as each 10 s thermometer reading counts while the image drift counts once per minute.
- **Flexible twin** (`calibrate(..., flexible=True)`): a hidden body on each heat path (own heat capacity and extra
  resistance) and weak hidden paths between unlinked parts, all pulled towards no effect. Slightly better on 40 of 60
  microscopes sideways (fresh 0.53 → 0.44 nm, harder 2.75 → 2.5 nm;
  seeds 20261224/25).

## 8. What the challenge asks, and where it is

| The challenge asks for | Where |
| --- | --- |
| A runnable twin: heating programme in, x, y, z tip–sample drift out | `DriftTwin` in [`src/thermal_drift_twin/twin.py`](src/thermal_drift_twin/twin.py); the notebook |
| Thermal states, four holder thermometers and x, y, z drift through heating, hold and cooling | [`reports/1_thermal_response.png`](reports/1_thermal_response.png) |
| Reference and distorted height maps side by side | [`reports/2_scans.png`](reports/2_scans.png) (lateral shift), [`reports/3_height_profile.png`](reports/3_height_profile.png) (apparent height) |
| A heating programme not used to fit the parameters | the held-out programme (55 K, 10 K/min, 15 min hold) in [`reports/1_thermal_response.png`](reports/1_thermal_response.png): twin error 0.3, 0.5 and 3.2 nm rms in x, y, z; and a new random programme for each microscope of every blind test (below) |
| How heating rate and hold change the drift and the image | section 6 above ([`reports/9_heating_plans.png`](reports/9_heating_plans.png), [`reports/4_waiting_time.png`](reports/4_waiting_time.png)) |
| How the output changes when important parameters change | each parameter +25 % ([`reports/6_sensitivity.png`](reports/6_sensitivity.png)): the stage–holder link moves z most (139 nm rms) |
| A repeated heating–cooling cycle | the first cycle differs from the next (the frame is still warm) and the twin follows it, within 4.7 nm rms in z ([`reports/5_repeated_cycles.png`](reports/5_repeated_cycles.png)) |
| Which components and effects are modelled; sensor noise | six bodies, nine links, PI heater, linear expansion; Gaussian noise, lag and rounding on the thermometers, 0.2 nm noise on the image ([`docs/METHOD.md`](docs/METHOD.md)) |
| Which parameters are assumed or calibrated | section 2 above |
| A cantilever observable, if modelled | section 2 above; plotted in [`reports/1_thermal_response.png`](reports/1_thermal_response.png) |
| Optional: hidden drift from limited observations, scan correction, sensor placement | sections 3 and 6 above; sensor placement only touched ([`docs/MODEL_CHECK.md`](docs/MODEL_CHECK.md)) |


## 9. Limits

Everything is simulated, and we wrote both the model and the test microscopes. Real microscopes add effects we did not
simulate, such as tip shape, feedback errors and piezo creep. The fitted numbers are not unique, so they do not show
how heat really flows; the forecast is what counts. The full method: [`docs/METHOD.md`](docs/METHOD.md).

## Fresh-clone installation

Works on macOS, Linux and Windows with [uv](https://docs.astral.sh/uv/), which installs Python 3.15 and the exact
package versions in `uv.lock`. The AFM image used as the surface is included ([`data/afm/`](data/afm/)); everything else is
simulated from fixed seeds, so nothing needs downloading.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh          # macOS and Linux; Windows: see the uv documentation
git clone https://github.com/TEAM-ONE-AI/afm-thermal-drift-twin.git
cd afm-thermal-drift-twin
uv sync --locked --all-groups
```

Use the twin from Python:

```python
from thermal_drift_twin.twin import Calibration, DriftTwin

twin = DriftTwin.textbook().calibrate(Calibration.load("calibration.npz"))  # fit to the drift seen in the images
twin.save("twin.json")  # every parameter, plain JSON
twin = DriftTwin.load("twin.json")
table = twin.predict((40, 4, 30, 4, 60))  # pandas, one row per 10 s: temperatures, sensors, x, y, z drift
# scans: one height image [line, pixel] or two (lines along x, then y); starts: their start times in s
fixed, drift, note = twin.correct(scans, starts, (55, 10, 15, 6, 60))  # a new programme
```

A heating programme is five numbers: rise (K), heating rate (K/min), hold (min), cooling rate (K/min) and rest (min
of logging after cooling). Command-line tools that take four numbers fix the rest at 60 min. File formats are at the
top of [`scripts/machine.py`](scripts/machine.py), which also fits (`fit calibration.npz twin.json`) and corrects
(`correct twin.json new.npz fixed.npz`) from the command line.

## End-to-end reproduction

Everything in one command (about 30 min):

```bash
uv run python -m scripts.pipeline            # every step below, in order; --quick for a 2-minute check
```

The steps, their order and which run are set in `[pipeline]` of [`config/config.toml`](config/config.toml); every run writes
`reports/pipeline_record.json`, written on your machine and not kept in the repository: version, git commit, machine, and checksums of inputs and outputs. Step by step:

1. Unit tests
   ```bash
   uv run pytest -q
   ```
2. Task figures: thermal response, scans, heating plans, repeated cycles (`reports/1_…` to `reports/10_…`)
   ```bash
   uv run python -m scripts.run
   ```
3. Pictures of the model and its parts, the rival-model check (48 model structures) and the drift speed
   ```bash
   uv run python -m scripts.explain_model
   uv run python -m scripts.explain_parts
   uv run python -m scripts.compare_models
   uv run python -m scripts.drift_speed
   ```
4. Fit from images on one microscope, save the twin, correct two new scans
   ```bash
   uv run python -m scripts.machine demo
   ```
5. Blind test: draw, answer and lock, mark (shown: the development seed; re-running a headline seed replaces its locked
   results. Other seeds: `--seed 7`; own plan: `--plan 45 8 20 5`), then the CSV files
   ```bash
   uv run python -m scripts.fair_test --seed 20261218
   uv run python -m scripts.submission
   ```
6. Report figures, and a check that every number in the README, report and video still follows from the results
   ```bash
   uv run python -m scripts.report_figures
   uv run python -m scripts.reproduce
   ```
7. Video (optional): speak the narration with the Kokoro-82M voice (Python 3.10–3.12 with `kokoro` and `soundfile`), render with [pixi](https://pixi.sh), then add the speech
   ```bash
   python scripts/video/voice.py speak af_heart 1.0
   pixi run --manifest-path scripts/video/pixi.toml video
   python scripts/video/voice.py mix scripts/video/.pixi/envs/default/bin/ffmpeg
   ```

From a fresh clone on macOS the blind test and [`reports/numbers.json`](reports/numbers.json) come out byte for byte the same for the methods that existed when they were run; adding a method to a test means running it again. The headline tests (seeds 20261220/21) were locked before the line-offset fix, so re-running them with the current code gives somewhat different numbers. The rival-model
study varies by up to 1.3 % between runs (parallel fits); no quoted number comes from it.

## Repository layout

```
docs/          Thermal_Drift_Twin_Report.pdf (2-page report) and .tex, figures/, brand/ (Team One logo and fonts),
               METHOD.md (full method), LAB_NOTES.md (chronological notes), MODEL_CHECK.md, challenge/ (the challenge text)
notebooks/     walkthrough.ipynb: the whole method, step by step
reports/       figures, numbers.json, run_record.json, fair_test/ (locked predictions, checksum, marks), video/,
               submissions/ (blind_test_predictions.csv: locked forecasts; blind_test_scores.csv: per microscope)
scripts/       pipeline, run, machine, fair_test, exam_summary, submission, report_figures, reproduce, compare_models,
               drift_speed, explain_model, explain_parts; video/ (Manim source and its pixi environment)
src/thermal_drift_twin/
               twin (DriftTwin), rivals (heat model and rivals), images (drift from images, corrections), scan,
               surface, thermal, instrument, figures, paths
tests/         pytest suite
config/        config.toml: every setting with its unit and origin, and the pipeline steps
data/          afm/: the AFM image used as the surface, and its credit
```

## Credits

Challenge: Denis Alikin, University of Aveiro ([`docs/challenge/`](docs/challenge/)). AFM image: Dr Anatoly, Wikimedia Commons,
CC BY 4.0 ([`data/afm/CREDIT.md`](data/afm/CREDIT.md)). Fonts: Geist and Newsreader, SIL Open Font License. Our code: MIT licence
([`LICENSE`](LICENSE)). Our code was written with the help of Claude.
