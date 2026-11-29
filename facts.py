"""
facts.py

A "random facts" video pipeline: fetch a raw fact, polish it with Groq 
into a punchy short-form script, generate a matching background image 
via Hugging Face's FLUX, synthesize narration via edge-tts (free, no 
API key), and burn in captions via ffmpeg's drawtext filter.

Requires: pip install edge-tts requests huggingface_hub pillow
ffmpeg must be available on PATH (already true on ubuntu-latest runners).
"""

import asyncio
import json
import os
import random
import re
import subprocess
import textwrap
import requests
import glob

FACTS_API_URL = "https://uselessfacts.jsph.pl/api/v2/facts/random?language=en"
OPENTDB_URL = "https://opentdb.com/api.php?amount=1"
LOGFARE_URL = "https://logfare.ai/v1/images/generations"
LOGFARE_MODEL = "flux-1-schnell"

# Persisted across runs (and committed to the repo, since GitHub Actions
# runners are ephemeral) so facts already used never get pulled again,
# even before Groq ranks the batch.
USED_FACTS_FILENAME = "data/used_facts.json"
MAX_USED_FACTS_HISTORY = 100  # trim oldest entries beyond this to keep the file small

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
HF_TOKEN = os.environ.get("HF_TOKEN", "")
LOGFARE_API_KEY = os.environ.get("LOGFARE_API_KEY", "")
PEXELS_API_KEY = os.environ.get("PEXELS_API_KEY", "")

YT_CLIENT_ID = os.environ["YT_CLIENT_ID"]
YT_CLIENT_SECRET = os.environ["YT_CLIENT_SECRET"]
YT_REFRESH_TOKEN = os.environ["YT_REFRESH_TOKEN"]
YT_PRIVACY_STATUS = os.environ.get("YT_PRIVACY_STATUS", "unlisted")

IMAGE_FILENAME = "assets/generated_image.png"
AUDIO_FILENAME = "assets/generated_audio.mp3"
CAP_VIDEO_FILENAME = "assets/captioned_video.mp4"
VIDEO_FILENAME = "assets/generated_video.mp4"

YT_TITLE_MAX_LEN = 100  # YouTube's hard limit on video titles
SHORTS_TAG = " #Shorts"

FALLBACK_FACTS = [
    "Honey never spoils. Archaeologists have found 3,000-year-old honey in Egyptian tombs that's still edible.",
    "Octopuses have three hearts, and two of them stop beating when they swim.",
    "Bananas are berries, but strawberries aren't.",
    "A day on Venus is longer than a year on Venus.",
    "Wombat poop is cube-shaped.",
    "The Eiffel Tower can grow taller in summer due to thermal expansion of the iron.",
    "A group of flamingos is called a 'flamboyance'.",
    "Sharks existed before trees.",
    "The shortest war in history lasted 38 minutes.",
    "A single cloud can weigh more than a million pounds.",
    "Humans share about 60% of their DNA with bananas.",
    "The inventor of the Pringles can is buried in one.",
    "It's illegal to own just one guinea pig in Switzerland.",
    "The Great Emu War of 1932 was won by the emus.",
    "There are more possible chess games than atoms in the observable universe.",
    "Cows have best friends and get stressed when separated.",
    "A bolt of lightning is hotter than the surface of the sun.",
    "The unicorn is Scotland's national animal.",
    "Some turtles can breathe through their butts.",
    "Napoleon was once attacked by a horde of rabbits."
]

# IMAGE_STYLE_MODIFIERS = [
#     "warm cinematic photography style",
#     "soft editorial illustration style",
#     "clean minimalist digital art style",
#     "vintage textbook illustration style",
#     "moody atmospheric photography",
#     "bright flat-design vector illustration",
# ]

IMAGE_STYLE_MODIFIERS = [
    "hyper-realistic photography, 8k, sharp focus, natural lighting",
    "cinematic realistic photography, shallow depth of field, dramatic lighting",
    "photorealistic macro photography, extreme detail, professional lighting",
    "realistic documentary-style photography, natural color grading",
    "hyper-detailed realistic photo, studio lighting, high dynamic range",
    "moody atmospheric realistic photography, volumetric light",
]


EFFECTS_WEIGHTED = [
    ("zoompan_in", 31.25),
    ("zoompan_out", 25),
    ("pan_horizontal", 25),
    ("color_drift", 18.75),
]

CAPTION_COLOR_PALETTES = [
    {"fontcolor": "0xFFEE00", "bordercolor": "0x000000@0.9"},   # bright yellow / black
    {"fontcolor": "0x00F0FF", "bordercolor": "0x001A2E@0.9"},   # electric cyan / deep navy
    {"fontcolor": "0xFF2E63", "bordercolor": "0x1A0010@0.9"},   # hot pink / near-black
    {"fontcolor": "0x39FF14", "bordercolor": "0x0A1A00@0.9"},   # neon green / dark
    {"fontcolor": "0xFFFFFF", "bordercolor": "0xFF6B00@0.9"},   # white text / bold orange border
    {"fontcolor": "0xFF9F1C", "bordercolor": "0x1A0F00@0.9"},   # vivid orange / near-black
    {"fontcolor": "0xB026FF", "bordercolor": "0x0F001A@0.9"},   # electric purple / near-black
    {"fontcolor": "0x00FFC2", "bordercolor": "0x001A15@0.9"},   # aqua/teal / dark teal
    {"fontcolor": "0xFF3131", "bordercolor": "0x1A0000@0.9"},   # bold red / near-black
    {"fontcolor": "0xFFFFFF", "bordercolor": "0x2E1A47@0.9"},   # white text / deep violet border
    {"fontcolor": "0xFDF200", "bordercolor": "0xFF00A0@0.9"},   # lemon yellow / hot magenta border
    {"fontcolor": "0x7CFC00", "bordercolor": "0x0A1A00@0.9"},   # lawn green / dark
]

FACT_SOURCE_INFO = {
    "uselessfacts": {
        "label": "uselessfacts.jsph.pl",
        "url": "uselessfacts.jsph.pl/",
    },
    "opentdb": {
        "label": "Open Trivia Database (OpenTDB)",
        "url": "opentdb.com/",
    },
    "fallback": {
        "label": "internal curated fact list",
        "url": None,
    },
}

def weighted_choice(pairs):
    items, weights = zip(*pairs)
    return random.choices(items, weights=weights, k=1)[0]

# ---------------------------------------------------------------------------
# Used-fact history (persisted to disk + committed to repo)
# ---------------------------------------------------------------------------

def normalize_fact(text: str) -> str:
    """
    Normalizes a fact for dedup comparison: lowercase, punctuation
    stripped, whitespace collapsed. This catches near-identical facts
    that differ only in trailing punctuation/casing/whitespace, which
    a plain string-equality check would treat as distinct.
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_used_facts() -> list[str]:
    """
    Loads the history of previously-used facts (already normalized) as
    an ordered list (oldest first). Returns an empty list if the file
    doesn't exist yet or can't be parsed.
    """
    if not os.path.exists(USED_FACTS_FILENAME):
        return []
    try:
        with open(USED_FACTS_FILENAME, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [str(x) for x in data]
        print(f"Unexpected format in {USED_FACTS_FILENAME}; ignoring existing history.")
        return []
    except Exception as e:
        print(f"Failed to load {USED_FACTS_FILENAME} ({e}); starting with empty history.")
        return []


def save_used_facts(used_facts: list[str]) -> None:
    """
    Saves the used-fact history, trimming to the most recent
    MAX_USED_FACTS_HISTORY entries so the file doesn't grow unbounded.
    """
    trimmed = used_facts[-MAX_USED_FACTS_HISTORY:]
    os.makedirs(os.path.dirname(USED_FACTS_FILENAME), exist_ok=True)
    with open(USED_FACTS_FILENAME, "w", encoding="utf-8") as f:
        json.dump(trimmed, f, indent=2)


def commit_used_facts():
    """
    Commits and pushes the used-facts history file, same pattern as
    commit_video(). Done as soon as a fact is chosen (before the rest
    of the pipeline runs) so that even if a later step fails, the fact
    is still marked used and won't be repeated tomorrow.
    """
    print("Committing used-facts history to repo...")
    subprocess.run(["git", "config", "user.name", "facts-bot"])
    subprocess.run(["git", "config", "user.email", "facts-bot@users.noreply.github.com"])
    subprocess.run(["git", "add", USED_FACTS_FILENAME])
    commit_result = subprocess.run(["git", "commit", "-m", "Update used-facts history"], capture_output=True, text=True)
    if commit_result.returncode != 0:
        print(f"Nothing to commit or commit failed:\n{commit_result.stderr}")
        return
    push_result = subprocess.run(["git", "push"], capture_output=True, text=True)
    if push_result.returncode != 0:
        print(f"Used-facts history push failed:\n{push_result.stderr}")
    else:
        print("Used-facts history committed and pushed successfully.")


# ---------------------------------------------------------------------------
# 1. Fetch a raw fact from the free uselessfacts API
# ---------------------------------------------------------------------------

def fetch_from_opentdb() -> str | None:
    """
    Secondary fact source: Open Trivia DB. Returns a question+answer
    merged into a single statement-like string, or None if it fails --
    caller decides how to fall back further.
    """
    import html
    try:
        res = requests.get(OPENTDB_URL, timeout=15)
        res.raise_for_status()
        data = res.json()
        if data.get("response_code") != 0:
            raise ValueError(f"OpenTDB response_code={data.get('response_code')}")
        result = data["results"][0]
        question = html.unescape(result["question"])
        answer = html.unescape(result["correct_answer"])
        combined = f"{question} The answer is: {answer}."
        print(f"Fetched from OpenTDB: {combined}")
        return combined
    except Exception as e:
        print(f"fetch_from_opentdb failed ({e})")
        return None

def fetch_random_fact() -> str:
    last_err = None
    for attempt in range(3):
        try:
            res = requests.get(FACTS_API_URL, timeout=15)
            res.raise_for_status()
            data = res.json()
            fact = data.get("text", "").strip()
            if not fact:
                raise ValueError("Empty fact text in response")
            print(f"Fetched fact: {fact}")
            return fact
        except Exception as e:
            last_err = e
            print(f"fetch_random_fact attempt {attempt + 1} failed ({e}); retrying...")

    print(f"uselessfacts API failed after retries ({last_err}); using fallback fact.")
    return random.choice(FALLBACK_FACTS)


def fetch_random_facts(n: int = 5, excluded: set[str] | None = None) -> list[dict]:
    """
    Returns a list of {"text": ..., "source": "uselessfacts" | "opentdb" | "fallback"}
    dicts instead of bare strings, so the caller can credit whichever API
    the eventually-chosen fact actually came from.
    """
    if excluded is None:
        excluded = set()

    facts = []
    seen = set()

    for i in range(n):
        last_err = None
        got_one = False
        for attempt in range(5):
            try:
                res = requests.get(FACTS_API_URL, timeout=15)
                res.raise_for_status()
                data = res.json()
                fact = data.get("text", "").strip()
                if not fact:
                    raise ValueError("Empty fact text in response")
                norm = normalize_fact(fact)
                if norm in seen:
                    raise ValueError("Duplicate fact within this batch, retrying for a fresh one")
                if norm in excluded:
                    raise ValueError("Fact already used in a previous video, retrying for a fresh one")
                seen.add(norm)
                facts.append({"text": fact, "source": "uselessfacts"})
                print(f"Fetched candidate {i + 1}/{n}: {fact}")
                got_one = True
                break
            except Exception as e:
                last_err = e
                print(f"fetch_random_facts candidate {i + 1} attempt {attempt + 1} failed ({e}); retrying...")

        if not got_one:
            print(f"uselessfacts exhausted for candidate {i + 1}; trying OpenTDB instead.")
            fallback = fetch_from_opentdb()
            if fallback:
                norm = normalize_fact(fallback)
                if norm not in seen and norm not in excluded:
                    seen.add(norm)
                    facts.append({"text": fallback, "source": "opentdb"})
                    print(f"Fetched candidate {i + 1}/{n} from OpenTDB: {fallback}")
                    continue
            print(f"Failed to fetch candidate {i + 1}/{n} from any source ({last_err}); skipping.")

    if len(facts) < 2:
        print("Too few candidates fetched; topping up with fallback facts.")
        for f in FALLBACK_FACTS:
            norm = normalize_fact(f)
            if norm in excluded:
                continue
            if norm not in seen:
                facts.append({"text": f, "source": "fallback"})
                seen.add(norm)
            if len(facts) >= max(n, 2):
                break

    return facts


def pick_best_fact_with_groq(facts: list[dict]) -> dict:
    if len(facts) <= 1:
        return facts[0] if facts else {"text": random.choice(FALLBACK_FACTS), "source": "fallback"}

    if not GROQ_API_KEY:
        print("No GROQ_API_KEY set; picking a random candidate instead of ranking.")
        return random.choice(facts)

    numbered = "\n".join(f"{i + 1}. {f['text']}" for i, f in enumerate(facts))

    system_instruction = (
        "You are choosing which trivia fact to turn into a short-form video "
        "for a global audience. The channel's best-performing videos are about "
        "SIMPLE, EVERYDAY things that anyone on Earth can relate to: the human "
        "body, sleep, food and drink, pets and common animals, household "
        "objects, weather, the senses, common habits, money habits, phones, "
        "and universal human behavior. "
        "REJECT any fact that is specific to a country, nationality, region, "
        "city, government, law, historical event, or culture, and any fact "
        "about obscure places, people, or technical jargon the average viewer "
        "has no connection to. "
        "Among the remaining facts, pick the ONE that is most surprising or "
        "counterintuitive about something the viewer personally does, owns, "
        "eats, or experiences -- the one that makes them think 'wait, really? "
        "I do that every day.' "
        "If every candidate is weak, still pick the most relatable one. "
        "Return ONLY the number of your chosen fact, nothing else."
    )

    last_err = None
    for attempt in range(3):
        try:
            res = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "openai/gpt-oss-20b",
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": numbered},
                    ],
                    "max_tokens": 300,
                    "temperature": 0.7,
                    "reasoning_effort": "low",
                },
                timeout=30,
            )
            res.raise_for_status()
            choice = res.json()["choices"][0]
            raw = choice["message"]["content"].strip()
            if choice.get("finish_reason") == "length":
                print(f"Warning: fact-selection hit the token limit (finish_reason=length): {raw!r}")

            digits = "".join(ch for ch in raw if ch.isdigit())
            if not digits:
                raise ValueError(f"No number found in Groq response: {raw!r}")
            choice_idx = int(digits) - 1
            if not (0 <= choice_idx < len(facts)):
                raise ValueError(f"Groq picked an out-of-range index: {raw!r}")

            chosen = facts[choice_idx]
            print(f"Groq picked candidate #{choice_idx + 1}: {chosen['text']}")
            return chosen
        except Exception as e:
            last_err = e
            print(f"pick_best_fact_with_groq attempt {attempt + 1} failed ({e}); retrying...")

    print(f"Groq fact selection failed after retries ({last_err}); picking a random candidate instead.")
    return random.choice(facts)


# ---------------------------------------------------------------------------
# 2. Polish the raw fact into a punchy short-form script via Groq
# ---------------------------------------------------------------------------

def polish_fact_with_groq(raw_fact: str) -> str:
    if not GROQ_API_KEY:
        print("No GROQ_API_KEY set; using raw fact unmodified.")
        return raw_fact

    system_instruction = (
        "You rewrite trivia facts into short-form video narration scripts "
        "for a channel built on surprising, disbelief-inducing facts -- not "
        "dry trivia. Reframe the fact to emphasize what's counterintuitive, "
        "shocking, or contrary to common assumption, rather than stating it "
        "neutrally. Make it feel personal and relatable: address the viewer directly "
        "('your', 'you') and tie the fact to an everyday object, habit, or "
        "experience. Never mention specific countries or nationalities. "
        "Open the script with a hook that creates genuine doubt or surprise "
        "('You'd never guess...', 'Most people have no idea...', 'This "
        "sounds made up, but...') rather than a plain statement of the fact. "
        "Aim for 30 to 40 words, two to three sentences, spoken-language "
        "tone, no hashtags, no emojis, no quotation marks. "
        "Do not use any emojis or emoticons. "
        "Return ONLY the rewritten script, nothing else."
    )

    last_err = None
    for attempt in range(3):
        try:
            res = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "openai/gpt-oss-20b",
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": raw_fact},
                    ],
                    "max_tokens": 300,
                    "temperature": 0.9,
                    "reasoning_effort": "low",
                },
                timeout=30,
            )
            res.raise_for_status()
            polished = res.json()["choices"][0]["message"]["content"].strip().strip('"')
            if not polished:
                raise ValueError("Groq returned an empty script")
            print(f"Polished fact: {polished}")
            return polished
        except Exception as e:
            last_err = e
            print(f"polish_fact_with_groq attempt {attempt + 1} failed ({e}); retrying...")

    print(f"Groq polishing failed after retries ({last_err}); using raw fact unmodified.")
    return raw_fact


# def get_fact_script() -> str:
#     """Convenience wrapper: fetch a raw fact, then polish it."""
#     raw_fact = fetch_random_fact()
#     return polish_fact_with_groq(raw_fact)

def get_fact_script(n_candidates: int = 5) -> tuple[str, str]:
    """
    Returns (polished_script, fact_source_key), where fact_source_key is
    one of "uselessfacts" / "opentdb" / "fallback" -- look it up in
    FACT_SOURCE_INFO to get the display label + link for crediting.
    """
    used_facts = load_used_facts()
    excluded = set(used_facts)

    candidates = fetch_random_facts(n_candidates, excluded=excluded)
    best = pick_best_fact_with_groq(candidates)
    best_fact, fact_source_key = best["text"], best["source"]

    used_facts.append(normalize_fact(best_fact))
    save_used_facts(used_facts)
    commit_used_facts()

    return polish_fact_with_groq(best_fact), fact_source_key
    

# ---------------------------------------------------------------------------
# 3. Generate a background image matching the fact via Groq + FLUX
# ---------------------------------------------------------------------------

def build_image_prompt_with_groq(fact_text: str) -> str:
    """
    Turns the fact into a short visual scene description suitable for an
    image generator -- the raw fact text itself is usually not a usable
    image prompt (too abstract, too sentence-shaped), so this asks Groq
    to imagine a single concrete visual that represents the fact.
    Falls back to a generic prompt built from the fact text if Groq fails.
    """
    style = random.choice(IMAGE_STYLE_MODIFIERS)

    if not GROQ_API_KEY:
        print("No GROQ_API_KEY set; using a basic fallback image prompt.")
        return f"A simple illustration representing: {fact_text}. {style}."

    system_instruction = (
        "You turn trivia facts into short, concrete prompts for an AI image "
        "generator. Describe a single clear, photorealistic scene that represents "
        "the fact -- as if shot by a professional photographer, not illustrated "
        "or stylized. No text, no words, no diagrams, just a real scene or object "
        "with realistic lighting, texture, and detail. "
        f"Render it in this style: {style}. "
        "Compose the scene vertically, with the subject centered and filling "
        "the frame. The final image must be a full-bleed photo with no borders, "
        "frames, white margins, or visible photo-paper edges. "
        "Under 25 words total. Return ONLY the prompt text, nothing else."
    )

    last_err = None
    for attempt in range(3):
        try:
            res = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "openai/gpt-oss-20b",
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": fact_text},
                    ],
                    "max_tokens": 150,
                    "temperature": 1.0,
                    "reasoning_effort": "low",
                },
                timeout=30,
            )
            res.raise_for_status()
            image_prompt = res.json()["choices"][0]["message"]["content"].strip().strip('"')
            if not image_prompt:
                raise ValueError("Groq returned an empty image prompt")
            print(f"Image prompt: {image_prompt}")
            return image_prompt
        except Exception as e:
            last_err = e
            print(f"build_image_prompt_with_groq attempt {attempt + 1} failed ({e}); retrying...")

    print(f"Groq image-prompt generation failed after retries ({last_err}); using fallback prompt.")
    return f"A simple illustration representing: {fact_text}. {style}."


def build_pexels_query_with_groq(fact_text: str) -> str:
    """
    Turns the fact into a short, concrete search query suitable for a
    stock photo search (Pexels) -- different from build_image_prompt_with_groq,
    since a search query needs to match real photographed subjects/scenes
    that actually exist in a stock library, not an imagined AI scene.
    Falls back to a naive keyword extraction if Groq is unavailable.
    """
    if not GROQ_API_KEY:
        # crude fallback: just use the first few words as a search term
        words = fact_text.split()[:4]
        return " ".join(words)

    system_instruction = (
        "Turn this trivia fact into a short stock-photo search query (2-4 "
        "words) describing a concrete, photographable subject or scene "
        "that a real stock photo library would likely have -- e.g. "
        "'octopus underwater', 'stack of coins', 'x-ray hand'. "
        "No abstract concepts, no text-in-image ideas. "
        "Return ONLY the search query, nothing else."
    )

    try:
        res = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "openai/gpt-oss-20b",
                "messages": [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": fact_text},
                ],
                "max_tokens": 100,
                "temperature": 0.7,
                "reasoning_effort": "low",
            },
            timeout=30,
        )
        res.raise_for_status()
        query = res.json()["choices"][0]["message"]["content"].strip().strip('"')
        if query:
            print(f"Pexels search query: {query}")
            return query
    except Exception as e:
        print(f"build_pexels_query_with_groq failed ({e}); using naive fallback query.")

    words = fact_text.split()[:4]
    return " ".join(words)


def fetch_pexels_image(fact_text: str, out_path: str) -> tuple[str, dict]:
    if not PEXELS_API_KEY:
        raise RuntimeError("No PEXELS_API_KEY set; cannot use Pexels fallback.")

    query = build_pexels_query_with_groq(fact_text)

    res = requests.get(
        "https://api.pexels.com/v1/search",
        headers={"Authorization": PEXELS_API_KEY},
        params={"query": query, "per_page": 5, "orientation": "portrait"},
        timeout=15,
    )
    res.raise_for_status()
    data = res.json()

    photos = data.get("photos", [])
    if not photos:
        raise RuntimeError(f"No Pexels results for query: {query!r}")

    photo = random.choice(photos)
    image_url = photo["src"]["portrait"]

    img_res = requests.get(image_url, timeout=30)
    img_res.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(img_res.content)

    photographer = photo.get("photographer", "a Pexels contributor")
    photo_page_url = photo.get("url", "https://www.pexels.com/")

    print(f"Pexels fallback image saved to {out_path} (query: {query!r}, photographer: {photographer})")
    source_info = {
        "backend_label": "Pexels",
        "label": f"photo by {photographer}",
        "url": photo_page_url,
    }
    return out_path, source_info
    


def generate_caption_with_groq(fact_text: str) -> tuple[str, str]:
    """
    Generates a short two-part on-screen caption from the fact: a hook line
    (phrased as a direct, provocative question rather than a generic
    "Did You Know?!") and a punchy answer line. Used only for the
    burned-in caption -- narration still uses the full polished
    fact_text from get_fact_script().
    """
    fallback_hook = random.choice([
        "Wait, WHAT?!",
        "You've Been Wrong",
        "Nobody Knows This",
        "This Sounds Fake",
    ])
    fallback_answer = textwrap.shorten(fact_text.split(".")[0], width=60, placeholder="...")

    if not GROQ_API_KEY:
        print("No GROQ_API_KEY set; using fallback caption.")
        return fallback_hook, fallback_answer

    system_instruction = (
        "You write short on-screen captions for a viral trivia Shorts video. "
        "Given a fact script, return TWO lines separated by '|||':\n"
        "The first is a short, provocative HOOK (4-7 words) that creates "
        "genuine disbelief or curiosity -- phrase it as a direct question "
        "the viewer needs answered, or a bold claim that sounds almost "
        "unbelievable. Avoid generic openers like 'Did You Know' -- instead "
        "use patterns like 'Which everyday thing actually...', 'You've been "
        "wrong about...', 'This is banned in...', 'Nobody tells you this "
        "about...'. Make it specific to THIS fact, not generic.\n"
        "The second is the punchiest single detail from the fact, rewritten "
        "as a short, catchy phrase (under 8 words, no full sentence needed) "
        "that delivers the payoff.\n"
        "No hashtags, no emojis, no quotation marks. "
        "Return ONLY 'hook|||answer', nothing else."
    )

    last_err = None
    for attempt in range(3):
        try:
            res = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "openai/gpt-oss-20b",
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": fact_text},
                    ],
                    "max_tokens": 150,
                    "temperature": 1.0,
                    "reasoning_effort": "low",
                },
                timeout=30,
            )
            res.raise_for_status()
            raw = res.json()["choices"][0]["message"]["content"].strip().strip('"')
            if "|||" not in raw:
                raise ValueError(f"Missing '|||' separator in caption response: {raw!r}")
            hook, answer = raw.split("|||", 1)
            hook, answer = hook.strip(), answer.strip()
            if not hook or not answer:
                raise ValueError("Groq returned an empty hook or answer")
            print(f"Caption -> hook: {hook!r} | answer: {answer!r}")
            return hook, answer
        except Exception as e:
            last_err = e
            print(f"generate_caption_with_groq attempt {attempt + 1} failed ({e}); retrying...")

    print(f"Groq caption generation failed after retries ({last_err}); using fallback caption.")
    return fallback_hook, fallback_answer


def generate_logfare(prompt, model, token, width, height, output):
    """
    Generates an image via the Logfare API and saves it to `output`.
    Raises on any failure (bad response shape, decode error, network
    error) so the caller can fall through to the next image source.
    """
    import base64
    import sys

    payload = {
        "model": model,
        "prompt": prompt,
        "size": f"{width}x{height}",
    }
    response = requests.post(
        LOGFARE_URL,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        json=payload,
        timeout=300,
    )
    response.raise_for_status()
    data = response.json()
    try:
        image_b64 = data["data"][0]["b64_json"]
    except (KeyError, IndexError, TypeError):
        print("Unexpected Logfare response:", data, file=sys.stderr)
        raise RuntimeError("Logfare did not return base64 image data.")
    try:
        image_bytes = base64.b64decode(image_b64)
    except Exception as e:
        raise RuntimeError(f"Failed to decode Logfare image: {e}")
    with open(output, "wb") as f:
        f.write(image_bytes)


def fetch_logfare_image(fact_text: str, out_path: str, width: int = 1152, height: int = 1440) -> tuple[str, dict]:
    if not LOGFARE_URL or not LOGFARE_API_KEY or not LOGFARE_MODEL:
        raise RuntimeError("Logfare not configured (missing LOGFARE_URL/LOGFARE_API_KEY/LOGFARE_MODEL).")

    image_prompt = build_image_prompt_with_groq(fact_text)

    last_err = None
    for attempt in range(2):
        try:
            generate_logfare(image_prompt, LOGFARE_MODEL, LOGFARE_API_KEY, width, height, out_path)
            print(f"Logfare fallback image saved to {out_path}")
            return out_path, {
                "backend_label": "Logfare",
                "label": LOGFARE_MODEL,
                "url": "logfare.ai/",
            }
        except Exception as e:
            last_err = e
            print(f"fetch_logfare_image attempt {attempt + 1} failed ({e}); retrying...")

    raise RuntimeError(f"Logfare failed after retries: {last_err}")


def generate_background_image(
    fact_text: str,
    out_path: str,
    width: int = 1152,
    height: int = 1440,
) -> tuple[str, dict]:
    from huggingface_hub import InferenceClient

    image_prompt = build_image_prompt_with_groq(fact_text)

    client = InferenceClient(token=HF_TOKEN)
    client.headers["x-use-cache"] = "0"
    model_id = "black-forest-labs/FLUX.1-schnell"

    last_err = None
    for attempt in range(3):
        try:
            image = client.text_to_image(
                prompt=image_prompt,
                model=model_id,
                width=width,
                height=height,
            )
            image.save(out_path)
            print(f"Background image saved to {out_path}")
            return out_path, {
                "backend_label": "Hugging Face Inference",
                "label": "FLUX.1 [schnell]",
                "url": "huggingface.co/black-forest-labs/FLUX.1-schnell",
            }
        except Exception as e:
            last_err = e
            print(f"generate_background_image attempt {attempt + 1} failed ({e}); retrying...")

    print(f"FLUX generation failed after retries ({last_err}); trying Logfare.")
    try:
        return fetch_logfare_image(fact_text, out_path, width=width, height=height)
    except Exception as logfare_err:
        print(f"Logfare fallback also failed ({logfare_err}); trying Pexels.")
        try:
            return fetch_pexels_image(fact_text, out_path)
        except Exception as pexels_err:
            raise RuntimeError(
                f"All image sources failed. FLUX: {last_err}. "
                f"Logfare: {logfare_err}. Pexels: {pexels_err}."
            )
            

# ---------------------------------------------------------------------------
# 4. Text-to-speech narration via edge-tts
# ---------------------------------------------------------------------------

TTS_VOICES = [
    "en-US-GuyNeural",
    "en-GB-RyanNeural",
]

PIPER_MODEL = os.environ.get("PIPER_MODEL", "models/en_US-lessac-medium.onnx")


async def _generate_tts_async(text: str, voice: str, out_path: str) -> None:
    import edge_tts
    communicate = edge_tts.Communicate(text, voice, rate="-10%")
    await communicate.save(out_path)


def _tts_gtts(text: str, out_path: str) -> None:
    from gtts import gTTS
    gTTS(text=text, lang="en", tld="co.uk").save(out_path)


def _tts_piper(text: str, out_path: str) -> None:
    import shutil
    import tempfile
    if not os.path.exists(PIPER_MODEL):
        raise RuntimeError(f"Piper model not found at {PIPER_MODEL}")
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "piper.wav")
        subprocess.run(
            ["python", "-m", "piper", "--model", PIPER_MODEL,
             "--length_scale", "1.1",  # slightly slower, like edge's -10%
             "--output_file", wav],
            input=text.encode("utf-8"),
            check=True, capture_output=True, timeout=120,
        )
        if not os.path.exists(wav) or os.path.getsize(wav) == 0:
            raise RuntimeError("piper produced an empty file")
        if out_path.lower().endswith(".mp3"):
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", wav,
                 "-codec:a", "libmp3lame", "-q:a", "4", out_path],
                check=True, timeout=120,
            )
        else:
            shutil.copy(wav, out_path)


def generate_narration(text: str, out_path: str, voice: str = None) -> str:
    voice = voice or random.choice(TTS_VOICES)

    providers = [
        ("edge-tts", lambda: asyncio.run(_generate_tts_async(text, voice, out_path)), 2),
        ("gTTS", lambda: _tts_gtts(text, out_path), 2),
        ("piper", lambda: _tts_piper(text, out_path), 1),
    ]

    errors = []
    for name, fn, attempts in providers:
        print(f"Generating narration with {name}"
              + (f" (voice: {voice})" if name == "edge-tts" else ""))
        for attempt in range(attempts):
            try:
                if os.path.exists(out_path):
                    os.remove(out_path)  # never accept a stale/partial file
                fn()
                if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                    print(f"Narration saved to {out_path} via {name}")
                    return out_path
                raise RuntimeError(f"{name} produced an empty file")
            except Exception as e:
                errors.append(f"{name}#{attempt + 1}: {e}")
                print(f"{name} attempt {attempt + 1} failed ({e})")

    raise RuntimeError("All TTS providers failed: " + " | ".join(errors))


def get_audio_duration(audio_path: str) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            audio_path,
        ],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


# ---------------------------------------------------------------------------
# 5. Burned-in captions via ffmpeg drawtext -- centered, large, short-form
# ---------------------------------------------------------------------------

def _escape_drawtext(text: str) -> str:
    """
    Escapes characters that break ffmpeg's drawtext filter syntax.
    Applied BEFORE line-wrapping's \\n markers are inserted, so the
    backslash-doubling step here never touches the newline escapes.
    """
    text = text.replace("\\", "\\\\")
    text = text.replace(":", "\\:")
    text = text.replace("'", "\u2019")
    text = text.replace(",", "\\,")
    text = text.replace("%", "\\%")
    return text


# def _wrap_text(text: str, width_chars: int = 18) -> str:
#     wrapped = textwrap.fill(text, width=width_chars)
#     return wrapped  # keep literal \n newlines here -- don't convert yet


# def build_caption_filter(
#     text: str,
#     caption_file_path: str,
#     font_path: str = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
#     out_w: int = 1080,
# ) -> str:
#     escaped = _escape_drawtext(text)

#     word_count = len(text.split())
#     if word_count <= 15:
#         font_size = 88
#     elif word_count <= 30:
#         font_size = 68
#     elif word_count <= 50:
#         font_size = 54
#     else:
#         font_size = 44

#     avg_char_width_px = font_size * 0.58
#     usable_width_px = out_w - 80
#     wrap_width_chars = max(int(usable_width_px / avg_char_width_px), 8)

#     wrapped = textwrap.fill(escaped, width=wrap_width_chars)
#     num_lines = wrapped.count("\n") + 1

#     with open(caption_file_path, "w", encoding="utf-8") as f:
#         f.write(wrapped)

#     line_spacing = 16
#     bottom_padding = 60

#     palette = random.choice(CAPTION_COLOR_PALETTES)

#     return (
#         f"drawtext=fontfile={font_path}:textfile={caption_file_path}:"
#         f"fontsize={font_size}:fontcolor={palette['fontcolor']}:"
#         f"borderw=3:bordercolor={palette['bordercolor']}:"
#         f"shadowcolor=black@0.9:shadowx=3:shadowy=3:"
#         f"x=(w-text_w)/2:y=h-text_h-{bottom_padding}:line_spacing={line_spacing}"
#     )

def _build_single_caption_filter(
    text: str,
    caption_file_path: str,
    font_path: str = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    out_w: int = 1080,
    enable_expr: str = None,
    position: str = "bottom",
    top_padding: int = 100,
    bottom_padding: int = 60,
    palette: dict = None,
) -> str:
    escaped = _escape_drawtext(text)

    word_count = len(text.split())
    if word_count <= 5:
        font_size = 100
    elif word_count <= 10:
        font_size = 80
    else:
        font_size = 64

    avg_char_width_px = font_size * 0.58
    usable_width_px = out_w - 80
    wrap_width_chars = max(int(usable_width_px / avg_char_width_px), 8)

    wrapped = textwrap.fill(escaped, width=wrap_width_chars)
    with open(caption_file_path, "w", encoding="utf-8") as f:
        f.write(wrapped)

    palette = palette or random.choice(CAPTION_COLOR_PALETTES)
    enable_part = f":enable='{enable_expr}'" if enable_expr else ""
    y_expr = f"{top_padding}" if position == "top" else f"h-text_h-{bottom_padding}"

    return (
        f"drawtext=fontfile={font_path}:textfile={caption_file_path}:"
        f"fontsize={font_size}:fontcolor={palette['fontcolor']}:"
        f"borderw=3:bordercolor={palette['bordercolor']}:"
        f"shadowcolor=black@0.9:shadowx=3:shadowy=3:"
        f"text_align=C:"
        f"x=(w-text_w)/2:y={y_expr}:line_spacing=16{enable_part}"
    )


def build_two_part_caption_filter(
    hook_text: str,
    answer_text: str,
    duration: float,
    out_w: int = 1080,
    answer_delay_fraction: float = 0.15,
    min_answer_delay: float = 1.5,
    max_answer_delay: float = 4.0,
) -> tuple[str, dict]:
    answer_delay = duration * answer_delay_fraction
    answer_delay = max(min_answer_delay, min(answer_delay, max_answer_delay))
    answer_delay = min(answer_delay, max(duration - 0.3, 0))

    palette = random.choice(CAPTION_COLOR_PALETTES)

    hook_filter = _build_single_caption_filter(
        hook_text, "assets/caption_hook.txt", out_w=out_w,
        enable_expr=None,
        position="top", top_padding=280,
        palette=palette,
    )
    answer_filter = _build_single_caption_filter(
        answer_text, "assets/caption_answer.txt", out_w=out_w,
        enable_expr=f"gte(t,{answer_delay})",
        position="bottom", bottom_padding=220,
        palette=palette,
    )
    return f"{hook_filter},{answer_filter}", palette
    

def build_motion_filter(effect_name: str, duration: float, fps: int = 30) -> str:
    total_frames = max(int(duration * fps), 1)
    baseline_frames = 5 * fps

    zoom_increment = 0.0007 * (baseline_frames / total_frames)
    pan_speed = 40  # px/sec
    breathing_cycle_frames = 10
    color_drift_increment = 0.0006 * (baseline_frames / total_frames)

    filters = {
        "zoompan_in": f"zoompan=z='min(zoom+{zoom_increment},1.3)':d={total_frames}:s=1080x1920:fps={fps}",
        "zoompan_out": f"zoompan=z='if(eq(on,1),1.3,max(1.001,zoom-{zoom_increment}))':d={total_frames}:s=1080x1920:fps={fps}",
        "pan_horizontal": f"crop=1080:1920:x='min(t*{pan_speed},iw-1080)':y=0",
        "breathing_zoom": f"zoompan=z='1.1+0.05*sin(on/{breathing_cycle_frames})':d={total_frames}:s=1080x1920:fps={fps}",
        "color_drift": f"eq=saturation=1.1,zoompan=z='min(zoom+{color_drift_increment},1.25)':d={total_frames}:s=1080x1920:fps={fps}",
    }
    return filters.get(effect_name, filters["zoompan_in"])


def render_caption_video(
    background_path: str,
    hook_text: str,
    answer_text: str,
    output_path: str,
    duration: float,
    fps: int = 30,
    out_w: int = 1080,
    out_h: int = 1920,
) -> tuple[str, dict]:
    caption_filter, palette = build_two_part_caption_filter(hook_text, answer_text, duration, out_w=out_w)

    effect = weighted_choice(EFFECTS_WEIGHTED)
    print(f"Selected motion effect: {effect}")
    motion_filter = build_motion_filter(effect, duration, fps)

    if effect == "pan_horizontal":
        scale_crop = f"scale=1600:1920:force_original_aspect_ratio=increase"
    else:
        scale_crop = f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase,crop={out_w}:{out_h}"

    vf = (
        f"{scale_crop},"
        f"{motion_filter},"
        f"boxblur=3:2,"
        f"{caption_filter},"
        f"fade=t=in:st=0:d=0.4,fade=t=out:st={max(duration - 0.4, 0)}:d=0.4"
    )

    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", background_path,
        "-vf", vf,
        "-t", str(duration),
        "-r", str(fps),
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffmpeg caption render failed:\n{result.stderr}")
        raise RuntimeError(f"ffmpeg exited with code {result.returncode}")

    print(f"Caption video rendered at {output_path} with effect '{effect}'")
    return output_path, palette


def build_outro_filter(
    text: str = "Subscribe for More",
    font_path: str = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    out_w: int = 1080,
    palette: dict = None,
) -> str:
    """
    Simple centered outro text filter -- large, bold, high-contrast,
    no fancy styling since it only needs to read clearly for ~1.5s.
    Uses the same color palette as the captions if provided, for
    visual consistency across the whole video.
    """
    palette = palette or random.choice(CAPTION_COLOR_PALETTES)
    escaped = _escape_drawtext(text)
    return (
        f"drawtext=fontfile={font_path}:text='{escaped}':"
        f"fontsize=76:fontcolor={palette['fontcolor']}:"
        f"borderw=4:bordercolor={palette['bordercolor']}:"
        f"text_align=C:"
        f"x=(w-text_w)/2:y=(h-text_h)/2"
    )


def render_outro_clip(
    background_path: str,
    output_path: str,
    duration: float = 1.5,
    fps: int = 30,
    out_w: int = 1080,
    out_h: int = 1920,
    palette: dict = None,
) -> str:
    outro_filter = build_outro_filter(out_w=out_w, palette=palette)

    vf = (
        f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
        f"crop={out_w}:{out_h},"
        f"boxblur=8:4,"
        f"{outro_filter},"
        f"fade=t=in:st=0:d=0.3"
    )

    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", background_path,
        "-vf", vf,
        "-t", str(duration),
        "-r", str(fps),
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffmpeg outro render failed:\n{result.stderr}")
        raise RuntimeError(f"ffmpeg exited with code {result.returncode}")

    print(f"Outro clip rendered at {output_path}")
    return output_path
    

def concat_video_with_outro(main_video_path: str, outro_path: str, output_path: str) -> str:
    """
    Concatenates the main captioned video with the outro clip using
    ffmpeg's concat demuxer. Both inputs must already share the same
    codec/resolution/fps, which they do here (both produced by the same
    libx264/1080x1920/30fps pipeline).
    """
    concat_list_path = "assets/concat_list.txt"
    with open(concat_list_path, "w") as f:
        f.write(f"file '{os.path.abspath(main_video_path)}'\n")
        f.write(f"file '{os.path.abspath(outro_path)}'\n")

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", concat_list_path,
        "-c", "copy",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffmpeg concat failed:\n{result.stderr}")
        raise RuntimeError(f"ffmpeg exited with code {result.returncode}")

    print(f"Video with outro created at {output_path}")
    return output_path


def mux_narration_with_video(
    video_path: str,
    narration_path: str,
    output_path: str,
    duration: float,
    music_volume: float = 0.15,
    narration_volume: float = 1.0,
):
    music_files = glob.glob("assets/music/*.mp3")
    print(f"Found {len(music_files)} music file(s) in assets/music/")
    random.shuffle(music_files)

    fade_start = max(duration - 1, 0)

    for music_path in music_files:
        print(f"Trying background music: {music_path}")
        filter_complex = (
            f"[1:a]apad,volume={narration_volume}[narr];"
            f"[2:a]atrim=0:{duration},afade=t=out:st={fade_start}:d=1,volume={music_volume}[music];"
            f"[narr][music]amix=inputs=2:duration=first:dropout_transition=1[aout]"
        )
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", narration_path,
            "-i", music_path,
            "-filter_complex", filter_complex,
            "-map", "0:v",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "128k",
            "-t", str(duration),
            output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"Final narrated video created at {output_path} with music: {music_path}")
            return output_path
        else:
            print(f"Track failed ({music_path}), trying next if available:\n{result.stderr[-500:]}")

    print("No usable music track found — muxing narration only, no music.")
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", narration_path,
        "-filter_complex", "[1:a]apad[aout]",
        "-map", "0:v",
        "-map", "[aout]",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "128k",
        "-t", str(duration),
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffmpeg narration-only mux failed:\n{result.stderr}")
        raise RuntimeError(f"ffmpeg exited with code {result.returncode}")

    print(f"Final narrated video created at {output_path} (no music)")
    return output_path
    

def yt_refresh_access_token() -> str:
    res = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "client_id": YT_CLIENT_ID,
            "client_secret": YT_CLIENT_SECRET,
            "refresh_token": YT_REFRESH_TOKEN,
            "grant_type": "refresh_token",
        },
        timeout=30,
    )
    if not res.ok:
        print(f"YouTube token refresh error body: {res.text}")
    res.raise_for_status()
    return res.json()["access_token"]
 
 
def publish_to_youtube(video_path: str, title: str, description: str, tags=None):
    try:
        access_token = yt_refresh_access_token()

        metadata = {
            "snippet": {
                "title": title[:100],
                "description": description,
                "tags": tags or ["facts", "shorts", "didyouknow"],
                "categoryId": "27",
            },
            "status": {
                "privacyStatus": YT_PRIVACY_STATUS,
                "selfDeclaredMadeForKids": False,
                "containsSyntheticMedia": True,
            },
        }

        init_res = requests.post(
            "https://www.googleapis.com/upload/youtube/v3/videos"
            "?uploadType=resumable&part=snippet,status",
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": "video/mp4",
            },
            json=metadata,
            timeout=30,
        )
        if not init_res.ok:
            print(f"YouTube init error body: {init_res.text}")  # <-- add this
        init_res.raise_for_status()
        upload_url = init_res.headers["Location"]

        with open(video_path, "rb") as f:
            video_bytes = f.read()

        upload_res = requests.put(
            upload_url,
            headers={"Content-Type": "video/mp4"},
            data=video_bytes,
            timeout=180,
        )
        if not upload_res.ok:
            print(f"YouTube upload error body: {upload_res.text}")  # <-- and this
        upload_res.raise_for_status()
        return upload_res
    except Exception as e:
        print(f"YouTube error: {e}")
        return None


# ---------------------------------------------------------------------------
# YouTube title & description generation via Groq
# ---------------------------------------------------------------------------

def generate_youtube_title(fact_text: str) -> str:
    """
    Generates a punchy, clickable YouTube title from the fact script,
    then appends ' #Shorts'. The Groq instruction reserves room for the
    tag up front so the combined result respects YouTube's 100-char
    title limit; a hard truncation afterward is a final safety net in
    case Groq ignores the length instruction.
    """
    reserved = len(SHORTS_TAG)
    max_title_len = YT_TITLE_MAX_LEN - reserved

    if not GROQ_API_KEY:
        print("No GROQ_API_KEY set; using a truncated fact as title.")
        base_title = fact_text[:max_title_len].rstrip()
        return base_title + SHORTS_TAG

    system_instruction = (
        "You write short, clickable YouTube titles for a trivia facts "
        "channel built on disbelief and surprise. Given a fact script, write "
        "ONE punchy title using patterns like 'You've Been Wrong About...', "
        "'Nobody Tells You This About...', 'The Reason [X] Will Shock You', "
        "or a direct provocative question. Avoid neutral, generic phrasing -- "
        "make the viewer need to know the answer. "
        f"HARD LIMIT: {max_title_len} characters, no exceptions. "
        "No hashtags, no emojis, no quotation marks. "
        "Return ONLY the title text, nothing else."
    )

    last_err = None
    for attempt in range(3):
        try:
            res = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "openai/gpt-oss-20b",
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": fact_text},
                    ],
                    "max_tokens": 400,   # was 150 -- still not enough margin over reasoning overhead
                    "temperature": 0.9,
                    "reasoning_effort": "low",
                },
                timeout=30,
            )
            res.raise_for_status()
            choice = res.json()["choices"][0]
            title = choice["message"]["content"].strip().strip('"')
            if choice.get("finish_reason") == "length":
                print(f"Warning: title generation hit the token limit (finish_reason=length): {title!r}")
            if not title:
                raise ValueError("Groq returned an empty title")

            # Hard safety net regardless of what Groq actually returned
            title = title[:max_title_len].rstrip()
            final_title = title + SHORTS_TAG
            print(f"Generated title: {final_title}")
            return final_title
        except Exception as e:
            last_err = e
            print(f"generate_youtube_title attempt {attempt + 1} failed ({e}); retrying...")

    print(f"Groq title generation failed after retries ({last_err}); using fallback title.")
    base_title = fact_text[:max_title_len].rstrip()
    return base_title + SHORTS_TAG


def build_credits_block(fact_source: dict, image_source: dict) -> str:
    """
    Builds a short, YouTube-friendly credits block naming the fact API
    and the image backend/model actually used for this video. Built in
    code rather than by Groq so the links are always exactly right.
    """
    lines = ["🔧 Made with:"]

    if fact_source.get("url"):
        lines.append(f"📚 Fact: {fact_source['label']} — {fact_source['url']}")
    else:
        lines.append(f"📚 Fact: {fact_source['label']}")

    if image_source.get("url"):
        lines.append(
            f"🎨 Image: {image_source['backend_label']} ({image_source['label']}) — {image_source['url']}"
        )
    else:
        lines.append(f"🎨 Image: {image_source['backend_label']} ({image_source['label']})")

    return "\n".join(lines)


def generate_youtube_description(fact_text: str, fact_source: dict, image_source: dict) -> str:
    credits = build_credits_block(fact_source, image_source)
    fallback_description = f"{fact_text}\n\n#facts #shorts #didyouknow\n\n{credits}"

    if not GROQ_API_KEY:
        print("No GROQ_API_KEY set; using fallback description.")
        return fallback_description

    system_instruction = (
        "You write YouTube Shorts descriptions for a trivia facts channel. "
        "Given a fact script, write a short, well-formatted description: "
        "one or two sentences expanding slightly on the fact, then a blank "
        "line, then 4-6 relevant hashtags on their own line. "
        "No emojis in the hashtags. Keep the whole thing under 400 characters. "
        "Return ONLY the description text, nothing else."
    )

    last_err = None
    for attempt in range(3):
        try:
            res = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "openai/gpt-oss-20b",
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": fact_text},
                    ],
                    "max_tokens": 500,
                    "temperature": 0.9,
                    "reasoning_effort": "low",
                },
                timeout=30,
            )
            res.raise_for_status()
            choice = res.json()["choices"][0]
            description = choice["message"]["content"].strip().strip('"')
            if choice.get("finish_reason") == "length":
                print(f"Warning: description generation hit the token limit (finish_reason=length): {description!r}")
            if not description or len(description) < 30:
                raise ValueError(f"Groq returned an empty or suspiciously short description: {description!r}")

            full_description = f"{description}\n\n{credits}"
            print(f"Generated description: {full_description}")
            return full_description
        except Exception as e:
            last_err = e
            print(f"generate_youtube_description attempt {attempt + 1} failed ({e}); retrying...")

    print(f"Groq description generation failed after retries ({last_err}); using fallback description.")
    return fallback_description
    

def commit_video():
    """
    Commits and pushes the final video to the repo, same pattern as
    coffee.py's commit_image(). GitHub Actions runners are ephemeral --
    without this, the generated file disappears the moment the job ends.
    Requires `permissions: contents: write` in the workflow YAML.
    """
    print("Committing video to repo...")
    subprocess.run(["git", "config", "user.name", "facts-bot"])
    subprocess.run(["git", "config", "user.email", "facts-bot@users.noreply.github.com"])
    subprocess.run(["git", "add", VIDEO_FILENAME])
    commit_result = subprocess.run(["git", "commit", "-m", "Daily fact video"], capture_output=True, text=True)
    if commit_result.returncode != 0:
        print(f"Nothing to commit or commit failed:\n{commit_result.stderr}")
        return
    push_result = subprocess.run(["git", "push"], capture_output=True, text=True)
    if push_result.returncode != 0:
        print(f"Video push failed:\n{push_result.stderr}")
    else:
        print("Video committed and pushed successfully.")


def main():
    fact, fact_source_key = get_fact_script()
    fact_source = FACT_SOURCE_INFO[fact_source_key]

    hook, answer = generate_caption_with_groq(fact)
    _, image_source = generate_background_image(fact, IMAGE_FILENAME)
    narration_path = generate_narration(fact, AUDIO_FILENAME)
    duration = get_audio_duration(narration_path)
    _, palette = render_caption_video(IMAGE_FILENAME, hook, answer, CAP_VIDEO_FILENAME, duration)

    outro_path = "assets/outro_clip.mp4"
    render_outro_clip(IMAGE_FILENAME, outro_path, palette=palette)

    combined_path = "assets/combined_with_outro.mp4"
    concat_video_with_outro(CAP_VIDEO_FILENAME, outro_path, combined_path)
    os.replace(combined_path, CAP_VIDEO_FILENAME)

    mux_narration_with_video(CAP_VIDEO_FILENAME, narration_path, VIDEO_FILENAME, duration + 1.5)

    commit_video()

    title = generate_youtube_title(fact)
    description = generate_youtube_description(fact, fact_source, image_source)

    res = publish_to_youtube(VIDEO_FILENAME, title, description, tags=["facts", "shorts", "didyouknow"])

    if res is not None and res.ok:
        print(f"Uploaded Short: {res.json().get('id')}")
    else:
        print("YouTube upload failed; see error above.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
