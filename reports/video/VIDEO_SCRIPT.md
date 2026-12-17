# Video script

302 spoken words, 1:53 at a calm pace.
Written by `scripts/video/explainer.py`; change the text there.

## 0:00 Problem

Heat warps the images an atomic force microscope takes. It builds an image line by line, so if nothing moves, the image is true. But as it warms, parts expand, the surface slides, and the image warps.

Graphic: `reports/video/scene_01.png`

## 0:13 Distortion

Steady drift shears the image. Drift that changes bends it. z drift adds a slope. Usually all three happen at once.

Graphic: `reports/video/scene_02.png`

## 0:21 Challenge

The challenge is a digital twin that turns heating into drift, sensor readings and the warped image.

Graphic: `reports/video/scene_03.png`

## 0:28 Data

With no real heating data, we simulated microscopes scanning a real AFM surface. One builds the model, and sixty hidden ones test it.

Graphic: `reports/video/scene_04.png`

## 0:38 Model

Our twin splits the microscope into six parts that pass heat on, watched by four thermometers. The stage settles in minutes, but slow parts keep warming, so the drift goes on.

Graphic: `reports/video/scene_05.png`

## 0:49 Fit

To fit the model to a microscope, scan once while it is cold and still. Then heat, keep scanning, and match each strip to that first scan to see how far the surface moved. Logged holder thermometers can also be used in the fit.

Graphic: `reports/video/scene_06.png`

## 1:04 Correction

Knowing the drift, the twin can steer the tip during a scan, undo the warp in an image already taken, or merge scans along x and y into one clean image.

Graphic: `reports/video/scene_07.png`

## 1:14 Test

To test it, we fit the twin to a hidden microscope and give it new heating. It predicts first, then we reveal the truth. The curves overlap.

Graphic: `reports/video/scene_08.png`

## 1:23 Plans

You can also plan the heating on the twin before touching the microscope. Heating slowly helps, but heating fast and then waiting removes nearly all the warp.

Graphic: `reports/video/scene_09.png`

## 1:33 Score

Our twin beats assuming constant drift on all sixty, typically by about a hundred times. These are simulations, so real microscopes will be harder.

Graphic: `reports/video/scene_10.png`

## 1:43 Checklist

That covers the whole task, plus three ways to fix the image. All code is open and reproducible. Thank you.

Graphic: `reports/video/scene_11.png`
