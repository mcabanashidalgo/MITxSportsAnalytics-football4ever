# Football 4Ever: what happens in the next 40 seconds?

Our final project for MIT Sports Analytics, by Slav Stefanov, Santosh Singh and Marc Cabañas.

We stop a match at a given moment and, using only what has happened up to then, forecast who will have the ball, how much of the pitch each team will control, and whether there will be a shot or a foul. We worked with tracking and event data from six DFL matches, 2022/23.

![Pitch control in one frame of Köln v Bayern](figures/readme/pitch_control.png)

*Figure 1 · **Pitch control is the share of the pitch each team can reach first.** One frame from the first half of Köln v Bayern. Blue areas are closer to the team on the ball, orange to the other team.*

## What we found

![Pitch control error by seconds ahead](figures/readme/control_error.png)

*Figure 2 · **Over the first 10 seconds our error is 24% lower than assuming nothing changes.** Each of the six matches was predicted by a model that had not seen it (1,839 windows).*

![Error in each match](figures/readme/control_by_match.png)

*Figure 3 · **The gain is not down to one good match.** Same test, match by match.*

![Possession accuracy by seconds ahead](figures/readme/possession_accuracy.png)

*Figure 4 · **Possession is much harder.** We stay close to the simple rule "the team on the ball keeps it". Overall macro F1 is 0.698 against 0.685.*

Shots and fouls are harder still. The points rule rewards saying "no" almost every time, so we only call a shot when its estimated chance reaches 0.30. We never call a foul on our data.

The six matches are a small sample, and five of them are Düsseldorf home games, so read these numbers with that in mind.

## Run it

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt
python demo.py --plot
```

**The match data is not in this repository.** Download `public_data.zip` from the course's Codabench competition and unzip it here as `public_data/`. The demo then runs the three models on the public match. Its scores are optimistic, because the final models were trained on that match too.

If you prefer a notebook, use `Football4Ever_demo.ipynb`. [START_HERE.md](START_HERE.md) explains both options step by step.

To rebuild everything from the raw DFL files (about 35 to 50 minutes on two cores):

```bash
./run_all.sh RAW_XML_DIR WORK_DIR STARTING_KIT_DIR PUBLIC_DATA_DIR
```

| Argument | What goes there |
|---|---|
| `RAW_XML_DIR` | The match information, events and positions XML files for each match |
| `WORK_DIR` | Empty folder for intermediate files (about 4 GB) |
| `STARTING_KIT_DIR` | The course's `starting_kit_v2` |
| `PUBLIC_DATA_DIR` | The unzipped `public_data.zip` |

## Use it on new matches

1. Put the three DFL files of each new match in one folder.
2. Build the data:
   ```bash
   python pipeline/build_dataset.py --raw-xml-dir NEW_XML --parsed-dir WORK/parsed --out WORK/data
   ```
3. Extract the features, once per match:
   ```bash
   python pipeline/extract_features.py WORK/data MATCH WORK/features/MATCH.npz
   ```
4. Retrain:
   ```bash
   python pipeline/train.py --features WORK/features --submission submission
   ```
   Or score the current models on the new matches with the course kit.

## What is in each folder

| Folder or file | Contents |
|---|---|
| `submission/` | The three models we upload to Codabench, with their weights. Only needs NumPy |
| `submission.zip` | The same, ready to upload |
| `pipeline/` | From raw XML to trained models, validation and analysis |
| `tools/` | Checks before uploading, and forecasts for any moment of a match |
| `tests/` | Automated tests |
| `results/` | Validation scores and predictions |
| `figures/` | Charts. The ones on this page are in `figures/readme/` |
| `media/` | Scripts behind the video, slides and summary |
| `docs/DETAILS.md` | Full method, every result and the choices we made |

## Data we created

We did not label anything by hand. We did build data in the Codabench format (tracking, events, windows and targets) for all six matches, including the five released only as raw XML. `pipeline/build_dataset.py` regenerates it, and we checked it against the official public match.
