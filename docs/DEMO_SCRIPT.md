# 6-minute live demo script

**Before you start (5 min ahead)**
1. Start the API and web app: `python tasks.py dev` (or two terminals: `python tasks.py api` and `python tasks.py web`). Open <http://localhost:3000>.
2. Check the top bar: no red SMOKE banner means real Kaggle artifacts are installed (`python tasks.py demo path\to\artifacts.zip`).
3. Set the browser to full screen (F11) and the mode switch to **Clinician**.
4. Optional: put the Arena URL `http://<your-ip>:3000/arena` on a slide so classmates can vote.

| Time | Action (exact clicks) | What to say |
|---|---|---|
| 0:00 | **Case Library** is open. Point at the filter chips and badges. | "MorphSal Studio is a pathology copilot. Every slide here comes from the external CRC-VAL-HE-7K cohort, which the model never saw in training. We include honest failures: a missed tumor, a deferred case, an out-of-distribution case." |
| 0:30 | Click **True positives**, then **bin 1**, then open the first card. | "This slide has a tiny amount of tumor, a needle in a haystack." |
| 0:45 | In the viewer, the **MorphSal** map is selected. Scroll-zoom into the hot region; press **b** to toggle boundaries. | "The saliency follows the tumor's own boundary. It doesn't leak into surrounding stroma. Cyan lines are the ground-truth tissue regions." |
| 1:15 | Press **c** (compare). Drag the divider across the tumor. The left side shows **GradCAM**. | "Left is GradCAM-style attribution, right is MorphSal. GradCAM bleeds across tissue boundaries; we measure that as Boundary Leakage Rate." |
| 1:45 | Press **c** again. Point at the **Diagnosis** card: probability, ensemble ±, conformal set, OOD check. | "The probability is temperature-calibrated. The conformal set guarantees 90% coverage, and if the model can't commit it says *defer to pathologist*." |
| 2:10 | **Counterfactual** card → click **Show set**. | "Remove just these patches and the model calls the slide benign. The decision rests on a small set of regions we can identify." |
| 2:30 | **Tissue-concept evidence** waterfall. | "The explanation is in the pathologist's own language: tumor-epithelium evidence pushes towards cancer, normal mucosa pushes against it." |
| 2:50 | Click a hot cell → **Patch inspector**: switch GradCAM / EigenCAM / rollout, scroll to the **prototypes**. | "Inside the patch, pixel-level saliency. *This looks like that*: the nearest training patches, all tumor." |
| 3:20 | Inspector: click **Missed tumor** on a cell. Then **Narrative report** → **PDF**. | "Pathologists can correct the model; that feeds an active-learning queue. One click exports a report with the disclaimer." |
| 3:45 | Switch the mode to **Teaching** and hover over cells. | "Teaching mode explains each tissue type and what a pathologist looks for." |
| 4:05 | Back to the Library → **Deferred** case, then the **OOD** case. | "Here the model honestly says it doesn't know. Here it flags pen-mark / stain-shift artefacts as out-of-distribution." |
| 4:35 | **Benchmarks** → Detection, Explanations, Witness rate tabs. | "Every number is read from the run's results files. Mention the headline numbers from RESULTS_FOR_REPORT.md." |
| 5:20 | **Arena** → vote once with **a**/**b**. Show the leaderboard. | "A blind mini user study: you can vote right now; the leaderboard updates live with Bradley–Terry scores." |
| 5:45 | Point at the footer disclaimer. | "Research use only – not for clinical diagnosis. Thank you!" |

**Keyboard cheat-sheet (viewer):** `1–8` method · `c` compare · `b` boundaries · `t` tissue overlay · `x` counterfactual · `o` heatmap on/off · `h` reset view · `←/→` previous/next case · `?` shortcuts.

**If something fails:** the app runs fully offline in DEMO_MODE. If the web app is down, open `results/RESULTS_FOR_REPORT.md` and `results/figures/*.png` directly.
