# Lab notes: thermal drift twin for AFM

> **Chronological notes.** These notes include the earlier version of the method, in which the twin was fitted to the
> four thermometers and one tracked surface feature. Where they differ, [`METHOD.md`](METHOD.md) (the method and the
> blind tests) and the 2-page report are the current description, and `reports/exam_summary.md` holds the
> current numbers. Numbers below are as of the time of writing.


Challenge 2.10, Machine Learning for Microscopy Hackathon 3. Everything below is simulation; no real microscope was measured.

## Question

When an AFM stage is heated, held and cooled, how far does the sample move relative to the tip, and what does that do to one image? Can a small model, fitted to one heating programme, predict the drift in another?

## Method

(Diagram: `reports/0_model.png`.)

**Heat flow.** The microscope is six bodies that store heat (stage, sample, holder, scanner, tip mount, frame), joined by links that conduct it. A controller heats the stage to the programme. Cooling is passive, so the stage cannot follow the last part of a cooling ramp.

**Drift.** Each body moves the sample relative to the tip by a fixed number of nanometres per kelvin in x, y and z: expansion coefficient times effective length. Drawing and table: `reports/14_parts.png`; values: `config/config.toml`, `[twin.expansion]`.

- **Height (z)** follows from the geometry. Stage, sample, holder and scanner sit below the surface, so warming lifts the sample towards the tip and the image reads too high (+). The tip mount hangs from the frame and grows down, which also closes the gap (+). The frame carries the tip, so a warm frame lifts it away and the image reads too low (−).
- **Sideways (x, y)** is zero for a part that is perfectly centred under the tip. Otherwise the part pushes away from the point where it is held, in a direction that depends on the machine. The values in the twin are example offsets of 0 to 3 mm. The fit may change the size and the sign of every value.
- Thermal expansion of the sample's own surface features is left out: about 1.4 nm across a 2 µm image for a 40 K rise, if the sample expands like steel or copper.

**Sensors.** Four thermometers sit on the sample holder, from its top next to the stage to its base next to the scanner. Each feels a mixture of nearby bodies, with an 8 s lag, 0.05 K noise and 0.01 K rounding. The tip mount has no thermometer. As an extra observable, the twin returns the bending of the cantilever, 5 nm per kelvin of tip-mount warming (an assumed value); it is not used in any fit.

**Image.** Each pixel has its own time. The tip records the point of the surface that has drifted under it at that moment, plus the height drift. The surface is a real AFM image of copper nanoparticles, turned back from colour into height with its own colour bar and read between pixels by linear interpolation (`src/thermal_drift_twin/surface.py`). There is no tip convolution, feedback error or piezo creep, and the cantilever bending is not added to the image.

**Held-out test.** There is no real instrument here, so a stand-in was built that differs from the twin on purpose: a seventh body, an extra heat loss that grows with temperature, and link, storage and expansion values scattered at random. The twin saw only the stand-in's sensor readings and one tracked surface feature during the *setup* programme (40 K, 4 K/min, 30 min hold). It then predicted the *held-out* programme (55 K, 10 K/min, 15 min hold).

**Assumed:** heat capacities, sensor mixture, controller, and the textbook starting values. **Fitted:** nine heat links and 18 drift coefficients, each held near its textbook value.

## Results

**Which twin made which result.** Results 1 to 7 below were written with an earlier way of fitting: the twin fitted to the four thermometers and one tracked surface feature, on one stand-in microscope. Their numbers are kept as written. The task figures `reports/1_…` to `reports/10_…` now use the twin fitted to images (`scripts/run.py`); their current numbers are in `reports/numbers.json` and README section 8. The blind tests (*Is the test fair?*), the README, the 2-page report and the video use the twin fitted to images. The parameter sweep is `reports/6_sensitivity.png`.

1. **The fitted twin predicts the held-out drift to about 1 %.** The rms error was 3.4, 0.9 and 22 nm in x, y and z, against peak drifts of 638, 61 and 5,238 nm. With textbook values it was 42, 38 and 293 nm. Over ten random stand-ins the median error was 0.5, 1.3 and 0.4 % of the peak, and the worst 1.4, 2.8 and 0.6 %. These ten stand-ins resemble the twin. On stand-ins built differently the error is several times larger; see *Is this the right model?*

2. **A steady stage temperature does not mean a steady image.** Ten minutes into the held-out hold, one 256 s scan still drifted 47 nm sideways (6 pixels) and 177 nm in height, about three times the height of the tallest features of the surface.

3. **Waiting matters more than heating slowly.** For a 40 K rise, sideways drift falls below one pixel per scan after 30 min of hold at 2 K/min and 38 min at 20 K/min. The slow ramp itself takes 18 min longer, so it costs time overall. Figure `reports/9_heating_plans.png` shows the images: scanning at once, heating at 2 instead of 20 K/min cuts the height drift in one scan from 887 to 273 nm but leaves about 50 nm sideways. Holding for 38 min leaves 13 nm in height and 8 nm sideways.

4. **Longer holds do not reduce the jump when cooling starts.** A scan started at that moment drifts 901 nm in height after a 5 min hold and 1,122 nm after 120 min.

5. **The first cycle differs from the next ones, and the twin reproduces that.** On the stand-in instrument, cycle 2 departs from cycle 1 by up to 22 nm sideways and 60 nm in height, because the frame is still warm; cycle 3 matches cycle 2 closely. The fitted twin shows the same direction and time course (24 and 73 nm), and over each cycle its rms error against the instrument is 2.3 to 2.7 nm in x, 0.5 nm in y and 13 to 16 nm in z (`reports/5_repeated_cycles.png`).

6. **Steering the scan with the prediction fixes sideways drift, but height only partly.**

| Scan started | x error, uncorrected | x error, constant velocity | x error, twin | z error, uncorrected | z error, constant velocity | z error, twin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| During heating | 162 | 85 | 5.8 | 1,721 | 1,094 | 46 |
| Start of hold | 56 | 124 | 2.7 | 533 | 1,373 | 30 |
| End of hold | 28 | 7.8 | 0.5 | 108 | 34 | 10 |
| During cooling | 81 | 33 | 2.4 | 1,006 | 475 | 32 |

Values are rms over the scan, in nm. "Constant velocity" assumes the sample keeps moving as it did in the two minutes before the scan, with a noise-free history.

7. **An image that is already taken can be repaired.** A pixel aimed at x really touched the surface at x minus the drift. Putting every pixel back gives a slanted patch on a larger canvas (`reports/10_repaired_images.png`). After levelling, the error in the image falls from 10.6 to 0.7 nm for the scan during heating, the same as with steering. The repair cannot fill in what was never measured: 93 to 98 % of the wanted area was covered in the four scans. Steering covers it all, but must be done during the scan.

## Where it fails

- **Height.** An error of 1 % of several micrometres is 10 to 46 nm, up to three quarters of the height of the hills. Line levelling is still needed, and it distorts the background around tall features (figure 2).
- **The tip mount is guessed wrong.** The twin fitted to images predicts that it warms by about 5 K at the held-out peak; in the stand-in it warms by 13 K (`numbers.json`; with the earlier sensor fit the twin said 23 K). No holder sensor sees it, and the drift coefficients absorb the mistake. The drift prediction is usable, but the individual temperatures and coefficients are not measurements. A thermometer on the tip mount is the first thing to add.
- **The parameters are invented.** They are plausible sizes and materials, not a specific instrument. The waiting times above belong to this virtual microscope only.
- **The test is easier than reality.** The stand-in shares the twin's basic idea that drift is proportional to temperature. Creep, stick-slip, draughts and feedback errors are not modelled.

## Fitting one microscope from images

Results 1 to 7 above use the first version of the fit: four sensors give the heat links, one tracked spot gives the nm/K values. Images do better (`scripts/machine.py`, `reports/13_machine_from_images.png`):

1. Scan the sample once in thermal equilibrium, over a larger area. This reference has no drift.
2. Run a heating programme and keep scanning. Every strip of 16 lines is matched to the reference, which gives x, y and z drift at that moment. On practice microscopes this was right to about 0.1 to 0.3 nm (rms).
3. Fit the heat links and the nm/K values to that drift. The sensors are not used in this fit: giving them weight made it worse on practice microscopes, probably because the twin's picture of what each sensor feels is too simple.
4. For every later image, the heating programme alone gives the forecast that corrects it.

**Two scan directions.** Two scans of the same area, with lines along x and along y, must show the same surface. A smooth correction to the forecast is found that makes them agree, and both are merged into one image. This follows the idea of orthogonal scans in Ophus et al. 2016 and Degenhardt et al. 2022, with the forecast as the start. The result is used only if the images then differ by less than 0.5 nm. The correction is a cubic curve in time. Degenhardt et al. use up to seventh order; on 30 practice microscopes (seed 8) seventh order gave a usable match on 26 instead of 23 and a smaller height error (0.01 instead of 0.08 nm), with the same sideways error. The exam was run with the cubic curve, so that is what the tools use.

## Drift speed

(`scripts/drift_speed.py`, `reports/12_drift_speed.png`.) Constant speed along the scan lines shears the image, across them it stretches or squeezes it, and in height it tilts it. Changing speed bends it. Two minutes into a ramp the sideways speed is proportional to the heating rate: 12, 30, 60 and 120 nm/min at 2, 5, 10 and 20 K/min. At the end of the ramp it is not, because slow parts have caught up, and in the hold drift continues at zero heating rate. Bending is strongest in scans that cross the start or the end of the hold.

## Is the test fair?

We wrote both the twin and the microscopes it is tested on, so the test is set up as a blind exam (`scripts/fair_test.py`):

- **Random, not picked.** A random number draws 60 hidden microscopes and a heating plan for each: 20 to 60 K rise, 2 to 20 K/min, 5 to 60 min hold.
- **No peeking.** Three separate programs set the questions, answer them and mark them. The answering program sees only what a user could measure.
- **Locked.** Predictions are saved with a checksum before they are compared with the true drift. The marking stops if they were changed.
- **Run once, then re-run.** Settings were chosen on practice seeds. Seed 20261218 was first run once; a later review changed how the image drift is weighted, and we re-ran it, so it is no longer a blind result. Seeds 20261220 (same test) and 20261221 (harder microscopes) were each run once, after the last change to the method at the time; a later fix (one height offset per scan line) was tested on seeds 20261226/27 (`METHOD.md`). Two earlier exams tested the sensor-fitted twin only: medians of 10, 7 and 38 nm (seed 20261216, with one sensor partly on the stage) and 12, 9 and 51 nm (seed 20261217).
- **Repeatable.** `--seed` and `--plan` let anyone draw other microscopes or choose the heating plan.

Height error in one 256 s scan, nm, median of 20 microscopes:

| Hidden microscope | No correction | Constant speed | Live sensors | Twin, fitted to sensors | Twin, fitted to images | Worst case, images |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Like the twin: same parts plus one | 483 | 373 | 20 | 9 | **1.4** | 5 |
| Gradual heat: each part has a hot and a cold end | 446 | 265 | 12 | 9 | **1.8** | 4 |
| Wired differently: eight parts joined at random, slow creep | 439 | 359 | 16 | 47 | **5.3** | 113 |

Fitted to images, the twin beat constant speed on all 60 microscopes, live sensors on 55 and the sensor-fitted twin on 57. Live sensors cannot predict ahead.

For a pair of scans, the median height error over all 60 was 1.0 nm with the forecast alone and 0.2 nm with two directions. The sideways error did not improve (0.2 and 0.4 nm). Without the forecast, the two images could be matched on only 16 of 60 microscopes, with it on 49.

**What this cannot show.** We still wrote the simulated microscopes and chose the ranges. The images have little noise and no feedback errors, the surface does not change with temperature, and the reference is perfect apart from noise. Real images will give larger errors.

## Related work

Lumped heat models of this kind are established: resistance-capacitance networks fitted to building temperatures (Bacher and Madsen 2011), and grey-box and transfer-function models that correct thermal errors of machine tools (Gebhardt et al. 2014, Mareš et al. 2020). For images, drift has been measured with reference scans (Salmons et al. 2010, Kizu et al. 2020) and from two scan directions (Ophus et al. 2016, Degenhardt et al. 2022). This work combines the two: a heat model calibrated from images, whose forecast then corrects later images. One advice of Bacher and Madsen, to vary the heating during calibration, was tested on 30 practice microscopes. It improved the typical error on two of three kinds but made the worst cases worse on two, so the single cycle was kept. References are listed at the end.

Steering a scan with a forecast has a close precedent: Mosse et al. (2026, arXiv:2604.20558) extrapolate the drift of past electron microscope frames and shift the pixels of the next one. Our forecast comes from the heating programme instead, so it needs no frames just before the scan. Adding a correction in their spirit, the forecast error of the last frame, was tried on 60 practice microscopes (seed 8). It made the median height error in one scan worse on all three kinds (1.4 to 2.4, 1.0 to 1.8 and 5.3 to 8.4 nm) and the worst case too (42 to 71 nm), so it is not used. Extrapolating the drift of past frames without any heat model, as they do, was also tried on the 60 exam microscopes after the exam. With 256 s frames it was no better than assuming constant speed: median height errors of 370 nm for a line through the last frame and 512 nm for a quadratic curve, against 329 nm for constant speed over the last two minutes. Their frames are faster, which suits extrapolation better. A physics model with a Gaussian process for the remaining error (Cross et al. 2024) would add error bars; that is not built.

## Is this the right model?

It is adequate, but it is neither unique nor the best. Full test: `MODEL_CHECK.md`.

- This model check (`scripts/compare_models.py`, `MODEL_CHECK.md`) is older than the image fit: every model in it is fitted to the sensors and one tracked spot. Its height error in one scan, on unseen programmes, was 9 nm for stand-ins like the twin (423 nm uncorrected) and 43 nm for stand-ins built differently (521 nm uncorrected); constant speed gave 342 and 420 nm. The final method, fitted to images, is scored in the blind exam (seed 20261218): median height error 1.4, 1.8 and 5.3 nm for the three kinds (sensor fit on the same microscopes: 9.5, 8.8 and 47 nm). The ranking of the model structures below was not repeated with the image fit.
- Several randomly wired six-body diagrams predict as well as ours, so the diagram is not evidence of how heat really flows.
- What matters is the path from stage to holder to scanner, passive cooling, and fitting the nm/K values.
- On stand-ins built differently, a plain regression on live sensor readings had less than half of the twin's error. It needs the sensors during the scan and cannot plan ahead.

## One change made after seeing a result

The first fit trusted the sensors to 0.05 K and drove the tip mount to 53 K. We then allowed 0.5 K of model error. The held-out drift error hardly changed (x 4.1 to 4.5 nm, z 27 to 20 nm), but the held-out result was already known at that point.

## Checks

Twelve automated tests compare the code with known answers: no heating gives no drift, one body follows the textbook exponential, heat is conserved, a four times finer time step agrees within 1 %, a drifting dot appears where it should to within 1 nm, a perfect prediction restores the surface, both by steering and by repair, and the faster simulator used for the model check gives the same drift as the twin. Two more check that strips of an image give the right drift, and that two scan directions repair a wrong forecast, and one that the nm/K values equal expansion times length.

## Image credit

Surface in the video and in the blind exam: AFM image by Dr Anatoly, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Atomic_force_microphotography_of_copper_nanoparticles.jpg), CC BY 4.0, adapted.

## References

Papers this work builds on or compares with. All but the preprint link of Mosse et al. come from the challenge's PDF.

- Bacher and Madsen 2011, *Identifying suitable models for the heat dynamics of buildings*, https://doi.org/10.1016/j.enbuild.2011.02.005
- Cross et al. 2024, *A spectrum of physics-informed Gaussian processes for regression in engineering*, https://doi.org/10.1017/dce.2024.2
- Degenhardt et al. 2022, *Correction method for 3D non-linear drift distortions in atomic force microscopy raster measurements*, https://doi.org/10.1088/1361-6501/ac9992
- Gebhardt et al. 2014, *High precision grey-box model for compensation of thermal errors on five-axis machines*, https://doi.org/10.1016/j.cirp.2014.03.029
- Kizu et al. 2020, *A reference-scan-based method for correcting the nonlinear drift of atomic force microscopy at sub-nanometer precision*, https://doi.org/10.1088/1361-6501/ab6b50
- Mareš et al. 2020, *Thermal error compensation of a 5-axis machine tool using indigenous temperature sensors and CNC integrated Python code validated with a machined test piece*, https://doi.org/10.1016/j.precisioneng.2020.06.010
- Mosse et al. 2026, *Predictive drift compensation of multi-frame STEM via live scan modification*, https://doi.org/10.1016/j.ultramic.2026.114416, preprint https://arxiv.org/abs/2604.20558
- Ophus et al. 2016, *Correcting nonlinear drift distortion of scanning probe and scanning transmission electron microscopies from image pairs with orthogonal scan directions*, https://doi.org/10.1016/j.ultramic.2015.12.002
- Salmons et al. 2010, *Correction of distortion due to thermal drift in scanning probe microscopy*, https://doi.org/10.1016/j.ultramic.2010.01.006
