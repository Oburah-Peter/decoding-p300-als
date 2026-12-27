# Decoding P300 Brain Responses in People with ALS

### A Brain-Computer Interface Study Comparing Machine Learning Models

**Peter Oburah** · December 2026 · Python, EEG signal processing, machine learning, brain-computer interfaces

Imagine you are waiting at an airport baggage belt. Suitcases roll past, and you barely notice them: not mine, not mine, not mine. Then your own bag appears, and something in your brain says *there it is*. About a third of a second after you see it, your brain produces a small electrical response called the **P300**. You do not have to move, speak or press anything for it to happen.

A brain-computer interface (BCI) can put that moment to work. Replace the suitcases with flashing letters, and the "that's mine" response reveals which letter a person wants. For people with amyotrophic lateral sclerosis (ALS) who can no longer type or speak clearly, this offers a way to communicate using brain activity alone.

This project works on the part that makes such a system possible: teaching a computer to recognize the P300. I trained and compared classifiers on recordings from eight people with ALS, then looked at what the results would mean for someone trying to spell a word.

| Question | Answer |
|---|---|
| Can the P300 be detected in people with ALS? | Yes, in all 8 people |
| Which model worked best? | Linear discriminant analysis (LDA), with an average AUC of **0.86**, ahead of logistic regression with **0.84** |
| How accurate are the final choices? | **95%** of characters were correct after 10 rounds of flashes, where guessing gives 2.8% |
| How much do people differ? | AUC ranged from **0.81 to 0.95**, a larger gap than the one between the models |

**Models compared**

| Model | Average AUC | Lowest to highest person | Rank |
|---|:---:|:---:|:---:|
| LDA with shrinkage | **0.865** | 0.805 to 0.949 | 1st |
| Logistic regression | 0.843 | 0.791 to 0.940 | 2nd |
| Baseline (always answers "non-target") | 0.500 | 0.500 for everyone | No skill |

*AUC shows how well a model separates target from non-target flashes: 0.50 is guessing and 1.00 is perfect. See [Models](#models) for how each one works and [Results](#results) for every person's scores.*

![AUC for each person](results/fig18_auc_by_person.png)

## Contents

[How it works](#how-it-works) · [Data](#data) · [Method](#method) · [Models](#models) · [Results](#results) · [What this means in practice](#what-this-means-in-practice) · [Discussion](#discussion) · [Limitations](#limitations) · [Run it yourself](#run-it-yourself) · [Repository](#repository) · [Credits](#credits)

## How it works

### From the baggage belt to the screen

The recordings come from a P300 speller. The person looks at a 6 by 6 grid of 36 characters while its rows and columns flash one at a time, and silently watches for the character they want. It works much like waiting for a suitcase.

| At the airport | In the P300 speller | What the brain does |
|---|---|---|
| Bags roll past one after another | Rows and columns flash one after another | Follows along |
| Someone else's bag goes by | A row without your letter flashes (a **non-target**) | Little or no P300 |
| Your bag appears | The row with your letter flashes (a **target**) | Produces a P300 |
| You check the tag to be sure | The same row flashes again in later rounds | Responds again, adding evidence |
| You pick up your bag | The computer selects your letter | - |

The comparison also explains why the task is hard. Your bag stands out to *you*, but a P300 is tiny, and it is buried in all the other activity in the brain. Someone reading the EEG would struggle to spot a single one by eye. That is the classifier's job.

### The steps of a BCI

```mermaid
flowchart LR
    A[Watch for a letter] --> B[Record the EEG]
    B --> C[Clean the signal]
    C --> D[Extract features]
    D --> E[Classify: target or not?]
    E --> F[Combine several rounds]
    F --> G[Choose the letter]
```

This project covers the steps from cleaning the signal to choosing the letter, using recordings that were already made. In a live system, the chosen letter would then appear on the screen, and the person would move on to the next one.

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

The two classes are unbalanced, because only one flash in six is a target. A program that always answers "non-target" would be right 83% of the time while detecting nothing, so plain accuracy is not used as the main measure.

The data are not stored in this repository. The notebook downloads them from public sources and checks each file against its published checksum.

## Method

Each flash is turned into a set of numbers, called features, which the models then learn from.

| Step | What I did | Why |
|---|---|---|
| 1. Filter | Kept activity between 0.5 and 20 Hz | Removes slow drift and fast noise |
| 2. Cut | Took the EEG from 100 ms before to 800 ms after each flash | Captures the full response |
| 3. Baseline | Subtracted the average level just before the flash | Puts every piece on the same starting level |
| 4. Features | Averaged the signal in 50 ms steps | Gives 128 features per flash (8 sensors × 16 time steps) |
| 5. Scale | Standardized each feature, using training data only | Keeps the test fair |
| 6. Classify | Trained and compared the models below | Separates target from non-target flashes |

All models are tested on words they have not seen. They train on six words, are tested on the seventh, and repeat this until every word has been tested (7-fold cross-validation). Whole words stay together because neighboring pieces of EEG overlap in time, and splitting them at random would leak information from the test into the training.

## Models

| Model | How it works | Settings | Why I used it |
|---|---|---|---|
| **Baseline** | Ignores the EEG and always answers "non-target" | None | Shows what no skill looks like |
| **LDA with shrinkage** (main) | Finds the weighted sum of the features that best separates the two classes. Shrinkage keeps it stable when data are limited | Automatic shrinkage, equal class priors | A standard, fast choice for P300 data |
| **Logistic regression** | Learns a weighted sum that estimates how likely a flash is to be a target | L2 regularization with C = 0.01, balanced class weights | A common alternative with different assumptions |

LDA was chosen as the main model before looking at the results, so it was not picked simply because it scored highest.

The models are compared with several measures, because each one shows something different.

| Measure | What it tells us | No skill |
|---|---|:---:|
| **AUC** (main) | How often a random target scores higher than a random non-target | 0.50 |
| Average precision | How well targets are ranked, given that they are rare | 0.17 |
| Balanced accuracy | The average hit rate across the two classes | 0.50 |
| Recall | How many of the real targets were found | - |
| Precision | How often a "target" answer was right | 0.17 |
| F1 | Precision and recall combined | - |

## Results

### Model comparison

LDA performed best on average, and scored slightly higher than logistic regression for every person. Both were far above the baseline.

| Person | Baseline | Logistic regression | LDA | LDA 95% interval |
|:---:|:---:|:---:|:---:|:---:|
| A01 | 0.500 | 0.793 | **0.825** | 0.801 to 0.846 |
| A02 | 0.500 | 0.810 | **0.820** | 0.800 to 0.840 |
| A03 | 0.500 | 0.871 | **0.891** | 0.874 to 0.905 |
| A04 | 0.500 | 0.791 | **0.805** | 0.747 to 0.854 |
| A05 | 0.500 | 0.822 | **0.862** | 0.844 to 0.879 |
| A06 | 0.500 | 0.865 | **0.890** | 0.871 to 0.908 |
| A07 | 0.500 | 0.850 | **0.878** | 0.859 to 0.895 |
| A08 | 0.500 | 0.940 | **0.949** | 0.941 to 0.956 |
| **Average** | **0.500** | **0.843** | **0.865** | |

*AUC on unseen words. For LDA, a permutation test gave p = 0.001 for every person, the smallest value the test can give.*

![The two models compared](results/fig20_models.png)

The other measures tell the same story. These are the averages over all eight people:

| Model | AUC | Average precision | Balanced accuracy | Recall | Precision | F1 | Plain accuracy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Baseline | 0.500 | 0.167 | 0.500 | 0.000 | 0.000 | 0.000 | **0.833** |
| Logistic regression | 0.843 | 0.590 | 0.770 | 0.749 | 0.424 | 0.540 | 0.784 |
| LDA | **0.865** | **0.624** | **0.789** | **0.768** | **0.454** | **0.570** | 0.804 |

The baseline has the highest plain accuracy even though it never finds a single target, which is why that measure is misleading here.

![ROC and precision-recall curves for A01](results/fig12_roc_pr.png)

The advantage carried over to choosing whole characters, and was largest when there were few flashes to work with:

| Model | 3 rounds | 5 rounds | 10 rounds |
|---|:---:|:---:|:---:|
| Logistic regression | 66% | 78% | 92% |
| LDA | **73%** | **82%** | **95%** |

*Correct characters, averaged over all eight people. Guessing gives 2.8%.*

### LDA in detail

Averaged over all eight people, LDA found 77% of the target flashes. When it answered "target," it was right 45% of the time, compared with 17% for guessing.

| | AUC | Average precision | Balanced accuracy | Recall | Precision | F1 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Average | 0.86 | 0.62 | 0.79 | 0.77 | 0.45 | 0.57 |
| Lowest person | 0.81 | 0.49 | 0.75 | 0.72 | 0.38 | 0.50 |
| Highest person | 0.95 | 0.84 | 0.88 | 0.87 | 0.61 | 0.72 |

### From single flashes to characters

A precision of 45% may sound low, but it describes single flashes. The speller adds up the scores from several rounds before choosing, which makes a large difference.

| Rounds of flashes | Flashing time | Correct characters (average) | Range |
|:---:|:---:|:---:|:---:|
| 1 | 3 s | 37% | 20% to 49% |
| 3 | 9 s | 73% | 49% to 100% |
| 5 | 15 s | 82% | 60% to 100% |
| 10 | 30 s | 95% | 83% to 100% |

*LDA. Guessing gives 2.8%. Times leave out the pauses between characters.*

![Character accuracy by number of rounds](results/fig21_accuracy_by_rounds.png)

### Differences between people

The shape and timing of the response varied. At the Cz sensor, on the top of the head, two people had a large, clear peak at around 400 to 450 milliseconds, while another peaked closer to 650 milliseconds. One person showed no obvious P300 at that sensor but still had an AUC of 0.83, probably because the classifier used information from other sensors.

![Average brain response for each person](results/fig17_erp_everyone.png)

What this means for using a speller is covered [below](#what-this-means-in-practice).

### Training data

| Training | Average AUC (LDA) |
|---|:---:|
| Other people's data only | 0.79 |
| The person's own data | 0.86 |

A classifier trained only on other people still works, but personal training clearly helps. In a separate test that trained only on earlier words, the average AUC rose from about 0.79 with one training word to about 0.87 with four.

## What this means in practice

### Spelling a five-letter word

Suppose someone wants to ask for **WATER**. The table shows how long the flashing would take if the system used the fewest rounds at which that person first got at least 90% of characters right.

| Person | Rounds per letter | Letters correct | Flashing time for WATER |
|:---:|:---:|:---:|:---:|
| A08 | 3 | 100% | 45 seconds |
| A07 | 4 | 94% | 1 minute |
| A06 | 5 | 91% | 1 minute 15 seconds |
| A05 | 6 | 97% | 1 minute 30 seconds |
| A03 | 7 | 97% | 1 minute 45 seconds |
| A02 | 9 | 94% | 2 minutes 15 seconds |
| A01 | 10 | 91% | 2 minutes 30 seconds |
| A04 | 10 | 83% (did not reach 90%) | 2 minutes 30 seconds |

*These are estimates from recorded data. They leave out the pauses between letters, so real spelling would be slower. The number of rounds was picked using the same data, which makes the figures slightly optimistic.*

The same word takes one person 45 seconds and another two and a half minutes. A single fixed speed would either frustrate the fastest user or fail the slowest, so a practical BCI should adjust to each person.

### Why 95% is not quite enough

Getting 95% of letters right sounds excellent, but errors add up. If each letter has a 95% chance of being correct, a five-letter word comes out perfect only about 77% of the time (0.95 to the power of 5). A usable speller therefore also needs a delete option, word prediction, or a way to confirm a choice.

### Where a P300 BCI can help

The same "that's mine" response can be used to choose anything that can be shown as a set of flashing options.

| Situation | What would flash | What matters most |
|---|---|---|
| Writing a message | Letters and numbers | Accuracy, with word prediction to save time |
| Answering a question | Yes, no, not sure | Speed |
| Asking a caregiver for something | Water, pain, turn me, bathroom | Few options and very few mistakes |
| Controlling a room | Light, TV, fan, call bell | An easy way to undo a wrong choice |

These are examples of how the approach could be used. This project tested only the letter grid.

## Discussion

The P300 can be detected reliably in people with ALS using a simple, fast classifier. The choice between LDA and logistic regression changed the average AUC by only about 0.02, while the gap between the best and lowest person was 0.14. This suggests that adapting to each person, for example by adjusting the number of rounds, may matter more than switching between similar models. More complex models were not tested, so this does not show that LDA is the best possible choice.

The results do not explain why people differ. The study that produced the data offers one lead: among these participants, the ability to filter information over time, measured with a separate attention task, predicted how accurately they could use the speller.

## Limitations

| Limitation | Why it matters |
|---|---|
| Only eight people | They cannot represent everyone with ALS |
| One task in a controlled setting | Says nothing about other days or everyday use |
| Analyzed after recording | The filter uses data from before and after each moment, which a live system cannot do |
| Some training on later words | A live system could only learn from earlier ones. Figure 23 in the notebook checks this |
| Two similar models | Both draw a straight-line boundary between the classes, so other types could behave differently |
| Relies on vision and attention | Watching a flashing screen is not possible or comfortable for everyone |

Natural next steps are to test a different kind of classifier, and to let the system stop flashing as soon as it is confident enough, just as you stop checking tags once you are sure the bag is yours.

## Run it yourself

The easiest way is Google Colab, which needs no installation.

1. Download `P300_ALS_Classification.ipynb` from this repository.
2. In [Google Colab](https://colab.research.google.com), choose **File > Upload notebook** and select it.
3. Choose **Runtime > Run all**, and allow access to Google Drive when asked.

The notebook gets the data by itself (about 173 MB), and saves the figures and tables in a Drive folder called `P300_Classification/results`. The whole run takes a few minutes.

To run it on your own computer, you need Python 3.10 or later:

```bash
pip install -r requirements.txt
jupyter notebook P300_ALS_Classification.ipynb
```

## Repository

| File | Contents |
|---|---|
| `P300_ALS_Classification.ipynb` | The full analysis, explained step by step |
| `results/` | Figures, plus the results tables as CSV files |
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
