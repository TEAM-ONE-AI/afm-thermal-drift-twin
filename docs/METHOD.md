# Method

When an AFM stage is heated, the parts of the microscope warm and expand at different speeds, and the sample creeps
under the tip. Because an image is recorded line by line, this drift bends the image. We model how heat moves through
the microscope and how that moves the sample, fit the model from ordinary scans, and test it on simulated microscopes
it has never seen. This document follows the same order as the README and the report: **1** the problem, **2** the
model, **3** calibration from scans, **4** the test, **5** using the forecast, **6** limits.

## 1. The problem: how drift distorts an image

![The AFM scans line by line; when heat moves the surface during the scan, the image bends](../reports/video/scan.gif)

The tip scans the blue frame one line per second, bottom to top. When heat makes the surface slide during the scan,
each line is recorded at a different place and the image bends.


![Steady drift shears the image, changing drift bends it, z drift adds a slope](../reports/video/distortions.gif)

Each pixel is the surface height where the tip really was when that pixel was recorded, plus 0.2 nm noise. Steady
sideways drift shears the image, changing drift bends it, and z drift adds a slope.

## 2. The model: six parts that store and pass on heat

![Heat spreads through six parts; each part's warming moves the sample](../reports/video/model.gif)

![The network: six bodies that store heat (boxes, J/K, and the drift each causes per kelvin), nine links that conduct it (lines, W/K), the heater as input and the room as the sink](../reports/0_model_network.png)

The network with its textbook starting values: each box is a body with its heat capacity and the drift it causes per
kelvin of warming in x, y and z; each line is a thermal link with its conductance in W/K. The heater feeds the stage;
stage, holder and frame lose heat to the room. The fit changes the nine link values and the 18 drift values; the
geometry behind the signs is in [`reports/14_parts.png`](../reports/14_parts.png).

Each of six parts (stage, sample, holder, scanner, tip mount, frame) is one body with a heat capacity, joined to the
others and the room by nine thermal links. A proportional-integral controller heats the stage along the programme;
cooling is passive. Part $i$ moves the sample by a fixed vector $\mathbf{c}_i$ per kelvin of its warming
$\Delta T_i$:

```math
\mathbf{d}(t) = \sum_{i=1}^{6} \mathbf{c}_i \, \Delta T_i(t), \qquad c_{i,a} = \alpha_i L_{i,a},
```

with expansion coefficient $\alpha_i$ and effective length $L_{i,a}$ along axis $a$ (textbook values in
[`config/config.toml`](../config/config.toml)). The slow parts keep warming after the stage stops, so the drift goes on during the hold (the
shaded band is the time the heater is on). Four thermometers on the holder each read a mix of parts, with 8 s lag,
0.05 K noise and 0.01 K steps. The twin predicts what they should read, so on a real microscope measured readings
can be fitted against (section 3, "With thermometers"). Noise enters only the
simulated measurements: Gaussian noise and rounding on the thermometers, and 0.2 nm Gaussian noise on every image
pixel; `DriftTwin.predict` returns the noise-free twin.

**Cantilever.** The twin also returns a cantilever observable: a bending of 5 nm per kelvin of tip-mount warming (an
assumed value). It is returned by `predict` and plotted in [`reports/1_thermal_response.png`](../reports/1_thermal_response.png), but it is not used in any
fit and not added to the image.

**Assumed and fitted.** Assumed: the heat capacities, the sensor mixture and lag, the controller gains and the
cantilever coefficient. Fitted from images: the nine links and the 18 drift coefficients $c_{i,a}$, each held near its
textbook value. How the output changes when a parameter changes by 25 % is in [`reports/6_sensitivity.png`](../reports/6_sensitivity.png).

## 3. Calibration: fitting the model from ordinary scans

![Strips of the heated scans matched to the reference image give the drift](../reports/video/fit_from_images.gif)

Take one reference image while everything is cold and still, then heat (40 K at 4 K/min, 30 min hold, cooling) and
keep scanning: 25 scans. Each strip of 16 lines is aligned to the reference by Gauss–Newton least squares. The fit
finds the x, y position and speed of the drift at the middle of the strip, and one height offset per scan line; their
mean and trend give the z drift. Separate line offsets matter: real AFM lines sit slightly higher or lower than their
neighbours, and without them the matching can lose lock. The 9 links and 18 coefficients $c_{i,a}$ are then fitted to
this drift, each held near its textbook value. No thermometers, markers or extra hardware are needed.

**With thermometers.** If the holder thermometers were logged during calibration, the links can also be fitted to
them (`calibrate(calibration, use_sensors=True)` or `scripts.machine fit --sensors`). Predicted and measured readings
are compared in the same least-squares fit as the image drift (0.05 K noise plus 0.5 K model error). Thermometers see
temperature, not movement, so the 18 drift coefficients still come from the images. On two extra tests this was
slightly worse (z 3.5 against 2.1 nm, seed 20261222; 9.6 against 6.9 nm harder, seed 20261223), because each 10 s
reading counts while the image drift counts once per minute.

**Flexible twin.** Real microscopes differ from the textbook layout: a pad, a screw or a gap may sit between two
parts, and heat also leaks by convection and radiation. `DriftTwin.calibrate(calibration, flexible=True)` (or
`scripts.machine fit --flexible`) adds:

- on each of the nine heat paths a **hidden body** in series, with its own heat capacity $c_j$ and an extra resistance
  $r_j$ (in units of the path's own resistance): the path a–b becomes a–h–b with conductances $g_j$ and $g_j / r_j$;
- between each of the 12 pairs of parts (or part and room) that have no path, a **weak hidden path** with conductance
  $w_k$.

By default they have no effect ($c_j \approx 0$, $r_j \approx 0$, $w_k = 0$). The 30 extras are fitted with the nine
paths, each pulled towards no effect by a Gaussian penalty (widths 5 J/K, 0.5 and 0.005 W/K, `[calibration.flexible]`
in [`config/config.toml`](../config/config.toml)). Hidden bodies cause no drift. With zero extras the flexible twin
equals the plain one (unit test). On two extra tests it was better on 40 of 60 microscopes sideways and 32 to 35 in z.
The extras only add capacity and resistance, so they cannot model a microscope that conducts better than the textbook.

## 4. The test: predicting drift on microscopes it has never seen

**In short.** There is no real data, so for each test microscope we (1) simulate calibration images with a hidden
microscope whose parameters, and often structure, the twin does not know; (2) fit the twin to these distorted images;
(3) forecast a new, random heating plan and lock the forecast; (4) simulate the hidden microscope's true drift under
that plan and compare. We compare drift, not parameters: most hidden microscopes have no matching parameters, and
different parameter sets give the same drift ([`MODEL_CHECK.md`](MODEL_CHECK.md)). The surface is a real AFM image
(`data/afm/`).


**The microscopes.** Each test draws 60 simulated microscopes in three kinds of 20: *like our model* (the same six parts plus a clamp and a heat loss that grows with temperature, other values), *heat spreads gradually* (each part a rod of eight slices) and *wired at random* (eight parts, random
links, and creep, a slow mechanical relaxation the twin does not model). Each gets a heating programme drawn at
random: rise 20–60 K, heating 2–20 K/min, hold 5–60 min, cooling 3–10 K/min. All three kinds start from the same
textbook values as the twin's priors, and share its controller and sensor model.

**The harder test** (`--hard`) makes the microscopes less like the twin's assumptions: every heat capacity, link and
drift per kelvin gets its own factor (on average ×1.4, ×0.7 and ×1.25, each spread by a factor of about 1.6), the
controller gains and the thermometer lag differ per microscope, and every microscope has creep, a random walk
(0.03 nm/√s sideways, 0.02 nm/√s in z, which no model can forecast) and a slow swing of the room temperature that moves
the sample by tens of nm. Its images are worse: 1.5 nm noise instead of 0.2, a random height offset of 1 nm per line,
and a reference that drifts slowly while it is recorded.

**The tests.** Each test is one seed, run once. Seed **20261220** (standard) and **20261221** (harder) are the results
quoted first. Seeds 20261222 and 20261223 add the twin fitted to thermometers too; 20261224 and 20261225 add the
flexible twin; 20261226 and 20261227 use the fixed strip matching (one height offset per scan line). Seed
**20261218** is the development test: it was first run once, then re-run after a fix, so it is no longer blind.

**How a test runs.** Three separate programs: `set` writes only what a user could measure, `answer` fits the twin and
saves its predictions with a SHA-256 checksum, the code commit, the settings checksum and the mode, and `mark` checks
the checksum and scores ([`scripts/fair_test.py`](../scripts/fair_test.py)). `set` already simulates the new run, so "locked" means locked before
the comparison with the truth. We wrote the simulator and chose the seeds, so this guards against tuning to the answers,
not against a simulator that favours our model.

**Two scores.** With $\mathbf{e}(t)$ the predicted minus the true drift and $\tau = 256$ s, over the $N$ scans started
every minute of the new run, the **drift missed in one scan** is

```math
s_z = \sqrt{\tfrac{1}{N}\textstyle\sum_k \left(e_z(t_k+\tau) - e_z(t_k)\right)^2}, \qquad
s_{xy} = \sqrt{\tfrac{1}{N}\textstyle\sum_k \left(\Delta e_{x,k}^2 + \Delta e_{y,k}^2\right)},
```

and the **bend** is what is left of $\mathbf{e}$ inside each scan after removing its best straight line in time,

```math
b_z = \sqrt{\tfrac{1}{N}\textstyle\sum_k \overline{\left(e_z(t) - \beta_{0,k} - \beta_{1,k}\, t\right)^2}}
\quad (t_k \le t \le t_k + \tau),
```

and $b_{xy}$ likewise. A straight line in time is a steady drift: in z a plane, which levelling removes anyway;
sideways a uniform shear or stretch. The bend is what distorts the image after those standard corrections
(`levelled_error` in [`scripts/compare_models.py`](../scripts/compare_models.py)). Medians come with a 95 % bootstrap interval over the 60 microscopes
([`scripts/exam_summary.py`](../scripts/exam_summary.py), [`reports/exam_summary.md`](../reports/exam_summary.md)).

**Baselines and variants.** The first three are baselines (not ours); the last is our twin fitted to other data.
- **Constant speed** keeps the drift speed of the two minutes before the scan, taken from the noise-free true drift,
  which favours it. A constant speed is a straight line, so its bend equals that of no correction.
- **Live thermometers** regress the drift on the four thermometer readings, fitted on the calibration run and fed the
  new run's readings; they are needed during the scan, so this cannot forecast.
- **No physics, fitted to images**: the heating programme passed through eight first-order lags (time constants from
  20 s to 2 h) and summed with weights from ridge regression (strength chosen by leave-one-out), fitted to the same
  image drift as our twin. It shows what the heat model adds.
- **Our twin, fitted to the 4 thermometers + one tracked spot** (not a baseline): the same twin fitted to the thermometers and one surface feature tracked every
  minute with 1–2 nm noise, instead of the image drift.

## 5. Using the forecast: correct and plan

The fitted twin is run on the heating programme of a later run, before that run starts. The forecast is used in
three ways.

**Forecast the drift.**

![New heating on a hidden microscope: the twin predicts first, then the truth is shown](../reports/video/blind_test.gif)

Left, a new heating programme; right, the z drift the twin forecasts (blue, drawn first) and the true drift of the
hidden microscope (drawn on top afterwards). The two curves lie on each other.

**Correct the images.**

![Steer, undo, merge](../reports/video/corrections.gif)

- **Steer** (left): during the scan, the tip is moved by the forecast drift, so it stays over the spot it should
  image. The image comes out undistorted.
- **Undo** (middle): after the scan, each pixel is moved back to where the tip really was. The image becomes a slanted
  patch on a larger canvas; grey is area that was never measured.
- **Merge** (right): two scans of the same area, one with lines along x and one along y, are distorted in different
  ways. They are aligned to each other, starting from the forecast $\hat{\mathbf{d}}(t)$ plus a small correction
  that is a cubic polynomial in time,

```math
\mathbf{d}(t) = \hat{\mathbf{d}}(t) + \sum_{n=0}^{3} \mathbf{a}_n t^n ,
```

  and merged into one image. The merge is kept only if the two scans then agree within 0.5 nm; otherwise the forecast
  alone is used.

**Plan the heating.**

![Heating fast, heating slowly, and heating fast then holding](../reports/video/heating_plans.gif)

**The question.** You want the sample 40 °C warmer and then one good image. How should you heat? The twin answers
before anyone touches the microscope. Three options, all for the same 40 °C rise:

1. **Fast:** heat at 20 °C per minute and start scanning as soon as 40 °C is reached.
2. **Slow:** heat at 2 °C per minute and start scanning as soon as 40 °C is reached.
3. **Fast, then wait:** heat at 20 °C per minute, then wait 41 minutes before scanning.

**What the pictures show:** the image each option would give, as the twin predicts it. Fast: the sample rises 840 nm
during the 4-minute scan, so the image is a bright-to-dark ramp and the particles are hidden. Slow: 268 nm, about a
third as much, still a strong ramp. Fast, then wait: 19 nm, and the particles are clear. 41 minutes is how long the
twin says to wait until the sideways drift is below one pixel per scan. **Lesson:** waiting after heating helps much
more than heating slowly, if you do not correct.

**With the twin's correction you do not have to wait.** The same three plans on one stand-in microscope, with the
forecast steering the tip during the scan:

| Plan | z drift in the scan, uncorrected | z left after correction | Sideways, uncorrected → corrected |
| --- | ---: | ---: | ---: |
| Fast, scan at once | 864 nm | 23 nm | 60 → 3.1 nm |
| Slow, scan at once | 271 nm | 2.2 nm | 49 → 0.21 nm |
| Fast, wait 41 min | 16 nm | 3.5 nm | 7.5 → 0.42 nm |

Heating fast and scanning at once with the correction is about as good as waiting 41 minutes without it, and better
sideways; heating slowly with the correction is almost perfect. (These numbers are the true drift of the stand-in
microscope against the twin fitted to its images; the 840, 268 and 19 nm above are the twin's own prediction.)

## 6. Limits

- Simulated images; in the standard tests they are clean and one kind of microscope in three is built like the twin,
  so those are a best case. The harder test is closer to a real instrument but still simulated; it has no tip
  convolution, feedback error or piezo hysteresis.
- The twin knows the controller gains and assumes the heat capacities; in the standard tests the microscopes share them.
- The surface must not change with temperature, and the reference image must be taken in equilibrium.
- Within one scan, z drift is mostly a tilt that plane levelling already removes; sideways drift cannot be levelled
  away, so the sideways score matters more.
- Different link values fit the drift about equally well, so the fitted values do not show how heat really flows
  ([`MODEL_CHECK.md`](MODEL_CHECK.md)).
- Not done: a real instrument, error bars on the forecast, updating the forecast during a scan.
