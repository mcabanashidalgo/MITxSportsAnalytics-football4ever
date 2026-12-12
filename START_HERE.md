# Start here: open and run the Football 4Ever code (5 minutes)

> **Data not included.** The match data (`public_data/`) is not redistributed here. Download `public_data.zip` from the course's Codabench competition and unzip it into this folder as `public_data/` before running `demo.py` or the notebook, or pass `--data PATH_TO/public_data` to `demo.py`.

You need Python 3.9 or newer. Check by typing `python --version` (Windows: `py --version`) in a terminal.

## Option A: Google Colab (nothing to install)

1. Go to https://colab.research.google.com and choose **File → Upload notebook**, then pick `Football4Ever_demo.ipynb` from this folder.
2. Press **Runtime → Run all**.
3. When the first cell asks, upload `Football4Ever_Code.zip`.

The notebook draws the forecast for one moment and prints the eight leaderboard scores.

## Option B: your own computer

1. **Extract the zip first.** Right-click → *Extract All* (Windows) or double-click (Mac). Don't run files from inside the zip.
2. **Open a terminal in the extracted folder** (the one containing `demo.py`):
   - **Windows:** open the folder in File Explorer, click the address bar, type `cmd` and press Enter.
   - **Mac:** right-click the folder → *New Terminal at Folder*.
3. **Install the two libraries once:**

       python -m pip install numpy matplotlib

   On Windows use `py -m pip install numpy matplotlib` if `python` is not found.
4. **Run the demo:**

       python demo.py --plot

   It runs the three models on the public match (about 15 seconds), prints the eight leaderboard scores and saves `forecast_example.png`.

To open the notebook instead: `python -m pip install notebook`, then `python -m notebook Football4Ever_demo.ipynb`.

Double-clicking a `.py` file does not work: a window opens and closes immediately. Always run the files from a terminal, as above.

## Expected output of `python demo.py`

    macro_f1              0.703
    switch_count_mae      0.735
    control_mae_0_10      2.718
    ...
    shot_points             123
    foul_points             147

These are in-sample numbers: the final models were trained on this match. The held-out results are in README.md, section 4.

## The files that go to Codabench

`submission.zip`. Upload it as it is. Its contents are in the `submission/` folder.

## Common problems

| Message | Fix |
|---|---|
| `python is not recognized` (Windows) | Use `py` instead of `python`, or reinstall Python with "Add to PATH" ticked |
| `No module named numpy` | Run `python -m pip install numpy matplotlib` |
| `Could not find .../manifest.json` | Run the command from inside the extracted folder, or pass `--data PATH_TO/public_data` |
| `run_all.sh` does nothing on Windows | It is the full rebuild from raw XML (bash, about 35 min). For checking the models you only need `demo.py` |
