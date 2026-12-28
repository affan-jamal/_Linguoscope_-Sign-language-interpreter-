# Linguoscope

**Make a letter with your hand. The computer sees it, writes it down and says it out loud.**

[![CI](https://github.com/affan-jamal/linguoscope/actions/workflows/ci.yml/badge.svg)](https://github.com/affan-jamal/linguoscope/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/Python-3.13-1d1708)
![Runs with Docker](https://img.shields.io/badge/runs%20with-Docker-1d1708)

![A plaster hand copies the signs H, E, L, L, O from the camera while the letters are cut into a sunlit wall](docs/demo.webp)

**For developers:** FastAPI and MediaPipe find 21 joints in each hand, and four small networks on ONNX Runtime vote on the letter. On other people's hands it is right 77 to 81% of the time, and it stays silent when it is less than 60% sure. Tested in CI, runs in Docker. [How it works](#how-it-works) · [How accurate it is](#how-accurate-it-is)

[Start](#start-in-4-steps) · [Play](#now-play) · [Help](#help-it-does-not-work) · [For grown-ups](#for-grown-ups)

## Start in 4 steps

You need a computer with a camera.

### 1. Get Docker

Docker is the box that Linguoscope lives in. **Ask a grown-up to help with this step.**

👉 **[Download Docker Desktop](https://www.docker.com/products/docker-desktop/)**, install it and open it.

### 2. Get Linguoscope

👉 **[Download Linguoscope](https://github.com/affan-jamal/linguoscope/archive/refs/heads/main.zip)**

It comes in a zipped folder. On Windows, right-click it and choose **Extract All**. On a Mac, double-click it.

### 3. Double-click the start file

Open the new folder and double-click:

| Your computer | Double-click this |
|---|---|
| Windows | **`start.bat`** |
| Mac | **`start.command`** |

A window with writing opens. The first time, it works for a few minutes. Go and get a drink. 🥤

<details>
<summary>The computer asks if this file is safe</summary>

<br>

It asks that about every file from the internet.

- **Windows:** click **More info**, then **Run anyway**.
- **Mac:** open **System Settings**, then **Privacy & Security**, scroll down and click **Open Anyway**.

</details>

### 4. Say yes to the camera

Linguoscope opens by itself. Click **Turn on camera**. When the browser asks, click **Allow**.

That's it. Now you can play!

## Now play

### Make an L

<img src="app/static/signs/L.webp" width="200" align="right" alt="A hand with the thumb out and the pointing finger up">

1. Stick out your thumb.
2. Point one finger up.
3. Hold still like a statue.

The big white hand copies you. The sun shines on the letter. Then it jumps down and it is yours!

<br clear="right">

### Write HELLO

| H | E | L | L | O |
|:---:|:---:|:---:|:---:|:---:|
| <img src="app/static/signs/H.webp" width="120" alt="Hand sign H"> | <img src="app/static/signs/E.webp" width="120" alt="Hand sign E"> | <img src="app/static/signs/L.webp" width="120" alt="Hand sign L"> | <img src="app/static/signs/L.webp" width="120" alt="Hand sign L"> | <img src="app/static/signs/O.webp" width="120" alt="Hand sign O"> |

**A trick for the two Ls:** put your hand down after the first L, then lift it again.

Now click **Read aloud**. The computer says your word!

### Make up a secret sign

1. Click **Teach a sign**.
2. Type a word, like your name.
3. Click **Record** and hold up your hand any way you like. It counts 3, 2, 1.
4. Click **Close** and make your sign again.

The computer remembers it!

### Guess the letter

Look at the hand. Say your guess. Then click to see if you are right.

| <img src="app/static/signs/V.webp" width="150" alt="Two fingers up and apart"> | <img src="app/static/signs/Y.webp" width="150" alt="Thumb and little finger out"> | <img src="app/static/signs/C.webp" width="150" alt="A curved hand"> | <img src="app/static/signs/I-Love-You.webp" width="150" alt="Thumb, pointing finger and little finger out"> |
|:---:|:---:|:---:|:---:|
| <details><summary>Show me</summary><b>V</b><br>Two fingers, like bunny ears</details> | <details><summary>Show me</summary><b>Y</b><br>Thumb and little finger</details> | <details><summary>Show me</summary><b>C</b><br>The hand looks like a C</details> | <details><summary>Show me</summary><b>I Love You</b><br>One sign, three words</details> |

<details>
<summary><b>Show me all the hands</b></summary>

<br>

![Plaster hands showing the letters A to Y without J, and the signs Hi and I Love You](docs/signs.webp)

J and Z are missing. You draw those two in the air, and Linguoscope only reads hands that hold still.

</details>

### Stop playing

Go back to the window with the writing and press any key. (On a Mac, press Enter.)

## Help! It does not work

| What happens | What to do |
|---|---|
| The window says Docker is waking up and nothing happens | Open Docker Desktop yourself and wait until it says that it is running. |
| No page opens | Type `localhost:8000` at the top of your browser. |
| No camera picture | Click the little camera or lock next to the address, choose **Allow**, and load the page again. |
| "Another app is using the camera" | Close other video apps, such as Zoom or Teams. |
| It does not see my hand | Turn on a light. Hold your hand in front of you, with your palm to the camera. |
| It writes the wrong letter | Look at the big white hand. If it looks different from your hand, turn your hand a little. |

---

## For grown-ups

Linguoscope reads the American Sign Language alphabet, about ten pictures a second. It runs on your own computer, and no picture is ever saved.

**With a terminal instead of the start file:**

```bash
git clone https://github.com/affan-jamal/linguoscope.git
cd linguoscope
docker compose up --build        # then open http://localhost:8000
```

<details>
<summary>Without Docker</summary>

You need [uv](https://docs.astral.sh/uv/), which also installs the right Python.

```bash
uv sync
uv run uvicorn app.main:app --port 8000
```

On Linux, MediaPipe also needs `libegl1 libgl1 libgles2`.

</details>

| Key | What it does |
|---|---|
| `R` | Reads the text aloud, or stops |
| `Space` | Adds a space |
| `Backspace` | Removes the last sign |
| `C` | Clears the text |

### How it works

```mermaid
flowchart LR
    A[Camera<br>in the browser] -->|one small picture<br>at a time| B[MediaPipe<br>finds 21 joints]
    B --> C[Neural network<br>names the sign]
    C --> D[Browser waits for<br>0.8 s of the same sign]
    D --> E[Text and speech]
    B -.->|joints| F[3D hand<br>copies yours]
```

- **The reader looks only at joints**, never at skin, background or light. It is four small networks that vote (1 MB together) and runs on ONNX Runtime. Below 60% certainty it stays silent instead of guessing.
- **The 3D hand** is drawn by shaders from the same 21 joints. There is no 3D library and no build step. Without WebGL, the page shows still pictures.
- **Taught signs** are compared with your hand in the browser. Only joint positions are stored.

### How accurate it is

Measured on single pictures of hands the reader never saw in training.

| Whose hands | Right | Wrong | Silent |
|---|---|---|---|
| Mine, 19 letters | 97.5% | 0.1% | 2.4% |
| Other people, [ASLNow!](https://huggingface.co/datasets/sid220/asl-now-fingerspelling) | 79.8% | 8.7% | 11.5% |
| Other people, [asl_letters](https://huggingface.co/datasets/EitanG98/asl_letters) | 77.4% | 7.9% | 14.7% |
| Strangers' selfies, HaGRID, 7 letters and an open palm | 81% | 3% | 16% |

The first three rows come from versions trained without those hands, using one or two of the four networks. The last row is the version in this repository. T, N and P are the hardest letters. "I Love You" has not been measured on real photos.

It is a reading aid for fingerspelling, not a translator. American Sign Language has its own grammar, movement and facial expression, and this app reads none of those.

### Put it online

Browsers open the camera only on HTTPS pages, so the production setup adds [Caddy](https://caddyserver.com), which gets a certificate by itself. Point a domain at your server, then:

```bash
cp .env.example .env      # set SITE_DOMAIN
docker compose -f docker-compose.yml -f docker-compose.prod.yml up --build -d
```

One process reads about 30 pictures a second and uses about 400 MB of memory, enough for three people signing at once. Set `WEB_CONCURRENCY` for more.

**Security:** the container runs without root, with a read-only file system and no extra rights. Uploads are limited to JPEG, 1 MB and 1280 pixels, and files built to keep the processor busy are refused. The page loads nothing from other sites. CI checks the dependencies and the image for known holes. There is no login and no limit per visitor, so put a rate limit in front of it before you share it widely.

### API

`POST /api/v1/recognise` takes one JPEG as the request body.

```bash
curl --data-binary @tests/letter_l.jpg http://localhost:8000/api/v1/recognise
```

```json
{ "sign": "L", "confidence": 0.971, "hands": [[[0.447, 0.7923, -0.0], "..."]] }
```

`hands` holds the 21 joints of each hand: x and y as fractions of the picture, and z as depth. `sign` is `null` when it is not sure. `GET /healthz` answers once the models are loaded, and the local setup has interactive documentation at `/docs`.

### Develop

```bash
uv sync
uv run pre-commit install
uv run uvicorn app.main:app --reload

uv run pytest
node --test tests/*.test.mjs      # Node 22 or newer
```

To train the reader on your own pictures, sort them into one folder per person and letter (`pictures/Ana/A/1.jpg`):

```bash
uv run scripts/train.py pictures --test Ana   # train without Ana, score on Ana
uv run scripts/train.py pictures              # write models/signs.onnx
```

```
start.bat, start.command   start everything with a double-click
app/main.py                the API, its limits and the web server
app/recognition.py         finds the hands and names the sign
app/static/                the web page: scene.js draws the hall, app.js runs it
models/                    MediaPipe's hand finder, the sign reader and its labels
scripts/train.py           makes the sign reader
tests/                     Python and browser tests
deploy/Caddyfile           HTTPS for production
```

### Credits

- Code: [MIT licence](LICENSE). The models, pictures and typeface below keep their own licences.
- Hand tracking: [MediaPipe](https://ai.google.dev/edge/mediapipe) (Apache 2.0)
- Training pictures: [ASLNow!](https://huggingface.co/datasets/sid220/asl-now-fingerspelling) (MIT), [asl_letters](https://huggingface.co/datasets/EitanG98/asl_letters) (Unlicense) and my own
- Test pictures only: [HaGRID](https://github.com/hukenovs/hagrid) (CC BY-SA 4.0)
- Typeface: [Commissioner](https://github.com/kosbarts/Commissioner) (SIL Open Font License)

Made by Affan Jamal · [LinkedIn](https://linkedin.com/in/affan-jamal) · [GitHub](https://github.com/affan-jamal)
