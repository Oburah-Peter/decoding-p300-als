# Decoding P300 Brain Responses in People with ALS

### Toward Accessible Autonomous Vehicle Interfaces

**Peter Oburah** · December 2026 · Python, EEG signal processing, machine learning

Autonomous vehicles could give people with severe paralysis more independence, but only if they have a way to tell the vehicle what they want. Touchscreens need hand movement and voice control needs clear speech, and some people with amyotrophic lateral sclerosis (ALS) lose both. This project asks whether a brain signal could offer another way to choose.

Using public brain recordings from eight people with ALS, I tested how reliably a computer can detect a signal called the P300, and how much this varies from person to person.

| Question | Answer |
|---|---|
| Can the P300 be detected in people with ALS? | Yes, in all 8 people. The average AUC was **0.86**, where 0.50 is guessing |
| How accurate are the final choices? | **95%** of characters were correct after 10 rounds of flashes, where 2.8% is guessing |
| How much do people differ? | Reaching 80% accuracy took from **6 to 24 seconds** of flashing |
| Does the system need personal training? | It helps. The average AUC fell from 0.86 to **0.79** without it |

The main conclusion is that an interface like this would need to adapt to each person rather than use one fixed setting.

> **Scope:** this is an analysis of existing recordings from a spelling task. It does not test a vehicle or control anything in real time.

![AUC for each person](results/fig18_auc_by_person.png)

## Contents

[Background](#background) · [Data](#data) · [Method](#method) · [Results](#results) · [What this means for vehicles](#what-this-means-for-vehicles) · [Limitations](#limitations) · [Run it yourself](#run-it-yourself) · [Repository](#repository) · [Credits](#credits)

## Background

The P300 is a small, positive change in the brain's electrical activity. It typically appears about 300 milliseconds or more after a person notices something they were watching for, and it can be recorded from the scalp with electroencephalography (EEG).

A P300 speller turns this into a way of communicating. The person looks at a 6 by 6 grid of 36 characters while its rows and columns flash one at a time. When the row or column holding their chosen character flashes, their brain tends to produce a P300. By finding the row and the column with the strongest response, a computer can work out the character without the person moving or speaking.

The same principle could, in theory, let a rider choose between options such as "go home" or "call a helper."

## Data

The recordings come from the public BNCI 2014-008 dataset. Each person spelled seven words of five characters.

| Property | Value |
|---|---|
| Participants | 8 people with ALS |
| EEG sensors | 8 (Fz, Cz, Pz, Oz, P3, P4, PO7, PO8) |
| Sampling rate | 256 samples per second |
| One round | 12 flashes (6 rows and 6 columns), about 3 seconds |
| One character | 10 rounds |
| Flashes per person | 4,200 (700 target, 3,500 non-target) |
| Flashes in total | 33,600 |

Only one flash in six is a target, meaning that it contained the character the person wanted. A program that always answers "not a target" would therefore be right 83% of the time while detecting nothing, so plain accuracy is not used as the main measure.

The data are not stored in this repository. The notebook downloads them from public sources and checks each file against its published checksum.

## Method

The analysis turns each flash into a set of numbers, then trains a classifier to tell target flashes from the rest.

| Step | What I did | Why |
|---|---|---|
| 1. Filter | Kept activity between 0.5 and 20 Hz | Removes slow drift and fast noise |
| 2. Cut | Took the EEG from 100 ms before to 800 ms after each flash | Captures the full response |
| 3. Baseline | Subtracted the average level just before the flash | Puts every piece on the same starting level |
| 4. Features | Averaged the signal in 50 ms steps, giving 128 numbers per flash | Keeps the shape while reducing noise |
| 5. Classify | Trained linear discriminant analysis (LDA) with shrinkage | A standard, stable choice for P300 data |
| 6. Compare | Added logistic regression and a no-skill baseline | Shows whether the model choice matters |

The classifier is always scored on words it has not seen. It trains on six words, is tested on the seventh, and repeats this until every word has been tested. Whole words stay together because neighboring pieces of EEG overlap in time, and splitting them at random would leak information from the test into the training.

| Evaluation | What it tells us |
|---|---|
| AUC (main measure) | How often a random target scores higher than a random non-target |
| Precision, recall, F1, balanced accuracy | What kinds of mistakes are made |
| Character accuracy | Whether the system picks the right option in the end |
| Information transfer rate | Speed and accuracy combined |
| Bootstrap 95% interval | How certain each score is |
| Permutation test | Whether a score could be luck |
| Leave-one-person-out test | Whether the classifier works on someone new |

## Results

### The signal was detected in everyone

All eight people scored well above chance (permutation test, p = 0.001 each, the smallest value the test can give).

| Person | AUC | 95% interval | Correct after 10 rounds | Rounds to reach 80% | Flashing time |
|:---:|:---:|:---:|:---:|:---:|:---:|
| A01 | 0.825 | 0.801 to 0.846 | 91% | 8 | 24 s |
| A02 | 0.820 | 0.800 to 0.840 | 91% | 6 | 18 s |
| A03 | 0.891 | 0.874 to 0.905 | 97% | 4 | 12 s |
| A04 | 0.805 | 0.747 to 0.854 | 83% | 8 | 24 s |
| A05 | 0.862 | 0.844 to 0.879 | 100% | 4 | 12 s |
| A06 | 0.890 | 0.871 to 0.908 | 97% | 3 | 9 s |
| A07 | 0.878 | 0.859 to 0.895 | 100% | 3 | 9 s |
| A08 | 0.949 | 0.941 to 0.956 | 100% | 2 | 6 s |

*Flashing time counts 3 seconds per round and leaves out pauses between characters, so real use would be slower.*

### Every brain responded differently

At the Cz sensor, on the top of the head, two people had a large, clear peak at around 400 to 450 milliseconds, while another peaked closer to 650 milliseconds. One person showed no obvious P300 at that sensor but still had an AUC of 0.825, probably because the classifier used information from other sensors.

![Average brain response for each person](results/fig17_erp_everyone.png)

### More flashes gave better choices

A single flash is rarely enough for a reliable choice, but combining several rounds helps a great deal. The average rose from below 40% after one round to 95% after ten, and all eight people reached 80% along the way.

![Character accuracy by number of rounds](results/fig21_accuracy_by_rounds.png)

### The person mattered more than the model

| Comparison | Result | Reading |
|---|---|---|
| LDA or logistic regression | Average AUC 0.86 or 0.84 | A small difference |
| Best person or lowest person | AUC 0.95 or 0.81 | A much larger difference |
| Trained on this person or on other people | Average AUC 0.86 or 0.79 | Personal training helps |
| 36 characters or 6 simulated commands | 95% or 96% correct after 10 rounds | Nearly the same at 10 rounds |

The six commands are a thought experiment: I relabeled one group of six flashes as ride commands. Nobody saw these commands, so the result is only a rough guide.

## What this means for vehicles

One fixed setting would not suit everyone. Two rounds were enough for one person to pass 80%, while two others needed eight. The results also show why safety needs more than a good average, because a 96% success rate still means that about 1 choice in 25 is wrong.

| Finding | Design suggestion |
|---|---|
| People need very different amounts of flashing | Keep flashing until the system is confident enough, then stop |
| Some errors remain even after 10 rounds | Ask for confirmation before important commands |
| Accuracy drops without personal training | Include a short setup session for each new user |
| Mistakes can never be ruled out | Never make EEG the only way to stop the vehicle or get help |

These results do not explain why people differ. The study that produced the data offers one lead: among these participants, the ability to filter information over time, measured with a separate attention task, predicted how accurately they could use the speller.

## Limitations

| Limitation | Why it matters |
|---|---|
| Only eight people | They cannot represent everyone with ALS |
| One task in a controlled setting | Says nothing about other days, or a moving vehicle with noise and distractions |
| Analyzed after recording | The filter uses data from before and after each moment, which a live system cannot do |
| Some training on later words | A live system could only learn from earlier ones. Figure 23 in the notebook checks this |
| Relies on vision and attention | Watching a flashing screen is not possible or comfortable for everyone |

A natural next step is a system that decides for itself when it has seen enough flashes, and asks for more certainty when a mistake would be costly. After that, the idea would need testing with a real six-option screen, in realistic conditions, and with people with disabilities involved in the design from the start.

## Run it yourself

The easiest way is Google Colab, which needs no installation.

1. Download `P300_ALS_Accessible_AV_Project.ipynb` from this repository.
2. In [Google Colab](https://colab.research.google.com), choose **File > Upload notebook** and select it.
3. Choose **Runtime > Run all**, and allow access to Google Drive when asked.

The notebook gets the data by itself (about 173 MB), and saves the figures and tables in a Drive folder called `P300_Project/results`. The whole run takes a few minutes.

To run it on your own computer, you need Python 3.10 or later:

```bash
pip install -r requirements.txt
jupyter notebook P300_ALS_Accessible_AV_Project.ipynb
```

## Repository

| File | Contents |
|---|---|
| `P300_ALS_Accessible_AV_Project.ipynb` | The full analysis, explained step by step, with 25 figures |
| `results/` | All figures, plus the results tables as CSV files |
| `requirements.txt` | The Python libraries needed |
| `README.md` | This page |

## Credits

| | |
|---|---|
| **Dataset** | *P300 speller with ALS patients* (BNCI 2014-008), from [BNCI Horizon 2020](https://bnci-horizon-2020.eu/database/data-sets) |
| **Data license** | [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/): give credit, non-commercial use only, and do not share modified copies |
| **Tools** | NumPy, SciPy, pandas, Matplotlib and scikit-learn |
| **AI assistance** | The code and documentation were developed with help from Claude (Anthropic) |

Please cite the original study if you use the data:

> Riccio, A., Simione, L., Schettini, F., Pizzimenti, A., Inghilleri, M., Olivetti Belardinelli, M., Mattia, D., & Cincotti, F. (2013). Attention and P300-based BCI performance in people with amyotrophic lateral sclerosis. *Frontiers in Human Neuroscience, 7*, 732. https://doi.org/10.3389/fnhum.2013.00732

I am grateful to the participants who made this research possible.
