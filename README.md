# Linguoscope

Reads American Sign Language letters from a webcam, builds them into text and speaks the text aloud. A university project.

![Linguoscope recognising "Thank You"](demo/out.png)

## What it recognises

30 signs: the letters A to Z except J and Q, plus "Hi", "Thank You", "I Love You", "This", "Machine" and "Food".

It looks at one still frame at a time, so signs that depend on movement, such as J, are out of reach.

## How it works

1. MediaPipe (through cvzone) finds the hands in the camera picture.
2. The hand area is cropped and centred on a white 300 × 300 square, so distance from the camera matters less.
3. An image classifier picks one of the 30 signs. I trained it on my own pictures with Google's Teachable Machine.
4. A sign counts only after it has been held for a second, which filters out flickering guesses.
5. The text is spoken with pyttsx3, which works offline.

## Three modes

| Mode | What it does |
|---|---|
| Practice | Shows the sign it sees |
| Prediction | Builds text from the signs you hold |
| Prediction with Reading | The same, and speaks the text when you press `R` |

Keys: `Space` adds a space, `C` clears the text, `Q` quits.

## Run it

Needs Python 3.11 and a webcam. Python 3.12 and newer cannot install the TensorFlow version the model needs.

```bash
git clone https://github.com/affan-jamal/_Linguoscope_-Sign-language-interpreter-.git
cd _Linguoscope_-Sign-language-interpreter-
python -m venv venv
venv\Scripts\activate          # on Mac or Linux: source venv/bin/activate
pip install -r requirements.txt
python src/mainGUi.py
```

Run it from the main folder, because it looks for `Model/` there. The first start downloads a small hand-tracking file.

## Record your own signs

`src/data_collection.py` saves the cropped hand pictures used for training. Set `folder` at the top of the file to an existing folder, run it, and press `S` for each picture.

```bash
python src/data_collection.py
```

## Files

```
Model/                   the trained classifier and its labels
src/mainGUi.py           the app
src/data_collection.py   records training pictures
demo/                    screenshots
```

## Author

Affan Jamal, Yenepoya Institute of Technology · [LinkedIn](https://linkedin.com/in/affan-jamal) · [GitHub](https://github.com/affan-jamal)
