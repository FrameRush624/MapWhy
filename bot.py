import asyncio
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent
WORK = ROOT / "work"
STATE_FILE = ROOT / "state.json"
STRATEGY_FILE = ROOT / "content" / "channel_strategy.json"
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
# Try the economical Flash-Lite models first; fall back to stronger Flash models.
# 2.5 models are intentionally excluded because they reached retirement in 2026.
MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
]
GEMINI_TOTAL_SECONDS = 600
UPLOAD = os.environ.get("UPLOAD", "0").strip() == "1"
VOICE = os.environ.get("VOICE", "en-US-GuyNeural")
WIDTH, HEIGHT = 1080, 1920
GEOJSON_URL = "https://raw.githubusercontent.com/datasets/geo-countries/main/data/countries.geojson"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "MapWhy-Shorts/1.0 (educational geography channel)"})

CATEGORIES = [
    "unusual country shapes and borders",
    "enclaves, exclaves and strange boundaries",
    "remote and uninhabited places",
    "cities in deserts, mountains and extreme environments",
    "unusual roads, rivers, lakes and landforms",
    "disputed territories and place names",
    "geographic anomalies and isolated settlements",
    "why places are located where they are",
]


def load_state():
    if STATE_FILE.exists():
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("episode", 0)
            data.setdefault("history", [])
            data.setdefault("used_topics", [])
            return data
    return {"episode": 0, "history": [], "used_topics": []}


def save_state(state):
    state["history"] = state.get("history", [])[-300:]
    state["used_topics"] = state.get("used_topics", [])[-500:]
    temp = STATE_FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(STATE_FILE)


def parse_json(text):
    text = re.sub(r"^\s*```(?:json)?", "", text.strip(), flags=re.I)
    text = re.sub(r"```\s*$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Gemini response did not contain a JSON object")
    return json.loads(text[start:end + 1])


def research_story(state, episode):
    strategy = json.loads(STRATEGY_FILE.read_text(encoding="utf-8"))
    category_list = ", ".join(strategy.get("categories", CATEGORIES))
    recent = "\n".join(
        f"- {x.get('title','')} ({x.get('topic','')})"
        for x in state.get("history", [])[-30:]
    ) or "No previous episodes."
    prompt = f"""
You are the geography researcher and scriptwriter for MapWhy, an English YouTube Shorts channel.
Create ONE genuinely interesting, fact-based geography explainer. The video must answer a specific
question about why a real place, border, settlement, road, island, river, name or geographic feature
is the way it is.

Use Google Search grounding before answering. Prefer authoritative sources such as national mapping
agencies, government sources, UNESCO, Britannica, academic institutions, encyclopedias and reputable
news organisations. Do not invent causes, dates, dimensions, legal status or historical details.
If evidence is mixed or a border is disputed, explain the uncertainty accurately.
Avoid topics in this recent history:
{recent}

Choose a fresh topic from these categories: {category_list}. Vary region/category. This is episode {episode}.
The script must be 75-105 spoken English words, suitable for about 30-45 seconds.
Start with a sharp curiosity hook. Explain one central reason in clear everyday English.
Do not begin with "Did you know". No generic filler, no fabricated quotes, no fake statistics.
The title should be concise and curiosity-driven, ideally under 60 characters.
The visual plan must describe 5 map scenes for a vertical 9:16 video. It must include a real
latitude and longitude for the focal point and a sensible map zoom radius in degrees.
Coordinates must correspond to the actual place discussed.
Return only JSON with this schema:
{{
 "topic": "specific factual question",
 "category": "one category from the channel categories",
 "title": "short English title",
 "script": "75-105 word narration",
 "summary": "one sentence factual summary",
 "place_name": "specific focal place",
 "country_name": "country or region name",
 "latitude": 0.0,
 "longitude": 0.0,
 "zoom_degrees": 8.0,
 "map_label": "short label for map",
 "scenes": [
   {{"caption":"short phrase","zoom":1.0}},
   {{"caption":"short phrase","zoom":1.4}},
   {{"caption":"short phrase","zoom":2.0}},
   {{"caption":"short phrase","zoom":2.8}},
   {{"caption":"short phrase","zoom":1.8}}
 ],
 "tags": ["10-15 relevant English tags"]
}}
Use Google Search grounding to verify the central explanation. Never invent facts or citations; the program will attach the actual grounded source links.
"""
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"googleSearch": {}}],
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 4096
        }
    }

    # Try each model before waiting. A 429 on one model does not automatically
    # mean every other model in the same project has exhausted its own limit.
    started = time.time()
    last_error = None
    for round_no, pause in enumerate((0, 45, 90), start=1):
        if pause:
            if time.time() - started + pause >= GEMINI_TOTAL_SECONDS:
                break
            print(f"All fallback models limited; waiting {pause}s before round {round_no}.", flush=True)
            time.sleep(pause)

        for model in MODELS:
            if time.time() - started >= GEMINI_TOTAL_SECONDS:
                break
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            try:
                response = SESSION.post(
                    url,
                    headers={"x-goog-api-key": GEMINI_KEY},
                    json=payload,
                    timeout=180
                )
                if response.status_code == 404:
                    print(f"Model unavailable, skipping: {model}", flush=True)
                    last_error = RuntimeError(f"{model} returned 404")
                    continue
                if response.status_code in (408, 429, 500, 502, 503, 504):
                    print(f"Temporary Gemini error {response.status_code} on {model}; moving to fallback.", flush=True)
                    last_error = RuntimeError(f"{model} returned HTTP {response.status_code}: {response.text[:500]}")
                    continue

                response.raise_for_status()
                body = response.json()
                candidate = body.get("candidates", [{}])[0]
                parts = candidate.get("content", {}).get("parts", [])
                response_text = "".join(p.get("text", "") for p in parts if p.get("text"))
                data = parse_json(response_text)

                # Only accept source URLs actually returned by Google Search grounding.
                metadata = candidate.get("groundingMetadata", {})
                grounded = []
                for chunk in metadata.get("groundingChunks", []):
                    web = chunk.get("web", {})
                    uri = web.get("uri", "")
                    if uri.startswith("https://"):
                        grounded.append({
                            "title": web.get("title") or "Verified web source",
                            "url": uri,
                            "publisher": urlparse(uri).netloc,
                            "supports": "Returned by Google Search grounding for this episode."
                        })
                data["sources"] = grounded
                validate_story(data, state)
                print(f"Gemini succeeded with model: {model}", flush=True)
                return data
            except requests.exceptions.HTTPError as exc:
                last_error = exc
                print(f"Gemini HTTP error on {model}: {exc}", flush=True)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_error = exc
                print(f"Gemini network error on {model}: {type(exc).__name__}", flush=True)
            except Exception as exc:
                # A malformed/unverified story is not a quota failure; try another model.
                last_error = exc
                print(f"Gemini response rejected on {model}: {type(exc).__name__}: {exc}", flush=True)

    raise RuntimeError(f"No Gemini fallback model produced a verified story: {last_error}")



def research_story_fallback(state, episode):
    """Free, non-generative fallback: build a cautious script from Wikipedia's
    public API and the article's cited external references when Gemini is down."""
    used = {
        re.sub(r"[^a-z0-9 ]", "", str(x).lower()).strip()
        for x in state.get("used_topics", [])[-500:]
    }
    strategy = json.loads(STRATEGY_FILE.read_text(encoding="utf-8"))
    categories = strategy.get("categories", CATEGORIES)
    queries = [
        "geography " + categories[(episode + i) % len(categories)]
        for i in range(len(categories))
    ]
    headers = {"User-Agent": "MapWhy/1.0 (educational geography project)"}
    last_error = None
    for query in queries:
        try:
            search = SESSION.get(
                "https://en.wikipedia.org/w/api.php",
                params={"action":"query","list":"search","srsearch":query,
                        "format":"json","srlimit":8},
                headers=headers, timeout=30
            )
            search.raise_for_status()
            hits = search.json().get("query", {}).get("search", [])
            for hit in hits:
                title = hit.get("title", "").strip()
                key = re.sub(r"[^a-z0-9 ]", "", title.lower()).strip()
                if not title or key in used:
                    continue
                page = SESSION.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={"action":"query","prop":"extracts|info","exintro":1,
                            "explaintext":1,"inprop":"url","titles":title,"format":"json"},
                    headers=headers, timeout=30
                )
                page.raise_for_status()
                pages = page.json().get("query", {}).get("pages", {})
                article = next(iter(pages.values()), {})
                extract = re.sub(r"\\s+", " ", article.get("extract", "")).strip()
                sentences = re.split(r"(?<=[.!?])\\s+", extract)
                sentences = [x for x in sentences if len(x.split()) >= 6]
                if len(sentences) < 2:
                    continue
                # Only use facts explicitly present in the public article extract.
                factual = " ".join(sentences[:4])
                if len(factual.split()) < 35:
                    continue
                summary = factual[:900]
                script = (
                    f"Why is {title} so unusual? "
                    + " ".join(sentences[:4])
                    + " The details matter because geography is shaped by history, "
                    "landforms and human decisions. Follow the facts on the map, "
                    "and see how this place fits into the wider region."
                )
                words = script.split()
                if len(words) < 65:
                    script += " Its location makes more sense when you look beyond the map label and examine the surrounding region."
                script = " ".join(script.split()[:105])
                # Retrieve actual external links cited by the article.
                refs = SESSION.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={"action":"parse","page":title,"prop":"externallinks","format":"json"},
                    headers=headers, timeout=30
                )
                refs.raise_for_status()
                external = refs.json().get("parse", {}).get("externallinks", [])
                sources = [{
                    "title": title + " — Wikipedia article",
                    "url": article.get("fullurl") or "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                    "publisher": "Wikipedia",
                    "supports": "Fallback source; article extract used to construct this cautious script."
                }]
                for uri in external:
                    if uri.startswith("https://") and "wikipedia.org" not in uri and len(sources) < 5:
                        sources.append({
                            "title": "External reference cited by the article",
                            "url": uri,
                            "publisher": urlparse(uri).netloc,
                            "supports": "Listed in the article's external references; verify relevance before publication."
                        })
                if len(sources) < 2:
                    continue
                # Obtain approximate coordinates from Wikidata; if unavailable, skip rather than invent.
                coords = SESSION.get(
                    "https://www.wikidata.org/w/api.php",
                    params={"action":"wbsearchentities","search":title,"language":"en","format":"json","limit":1},
                    headers=headers, timeout=30
                )
                coords.raise_for_status()
                entities = coords.json().get("search", [])
                if not entities:
                    continue
                entity_id = entities[0]["id"]
                entity = SESSION.get(
                    f"https://www.wikidata.org/wiki/Special:EntityData/{entity_id}.json",
                    headers=headers, timeout=30
                )
                entity.raise_for_status()
                claims = entity.json().get("entities", {}).get(entity_id, {}).get("claims", {})
                coord_claim = claims.get("P625", [])
                if not coord_claim:
                    continue
                value = coord_claim[0]["mainsnak"]["datavalue"]["value"]
                lat, lon = float(value["latitude"]), float(value["longitude"])
                country = "the region"
                country_claim = claims.get("P17", [])
                if country_claim:
                    country_id = country_claim[0]["mainsnak"]["datavalue"]["value"]["id"]
                    country_data = SESSION.get(
                        f"https://www.wikidata.org/wiki/Special:EntityData/{country_id}.json",
                        headers=headers, timeout=30
                    ).json()
                    country = country_data.get("entities", {}).get(country_id, {}).get("labels", {}).get("en", {}).get("value", country)
                data = {
                    "topic": title,
                    "category": categories[episode % len(categories)],
                    "title": ("Why Is " + title + " So Unusual?")[:60],
                    "script": script,
                    "summary": summary,
                    "place_name": title,
                    "country_name": country,
                    "latitude": lat,
                    "longitude": lon,
                    "zoom_degrees": 8.0,
                    "map_label": title[:30],
                    "scenes": [
                        {"caption": "Find it on the map", "zoom": 1.0},
                        {"caption": "Look closer", "zoom": 1.4},
                        {"caption": "Geographic context", "zoom": 2.0},
                        {"caption": "The surrounding region", "zoom": 2.8},
                        {"caption": "The bigger picture", "zoom": 1.8}
                    ],
                    "tags": ["geography", "maps", "world geography", "MapWhy", "geography facts"],
                    "sources": sources,
                    "fallback_mode": "Wikipedia + Wikidata; no generative model used"
                }
                validate_story(data, state)
                print("Gemini unavailable: generated a cautious non-AI fallback from Wikipedia/Wikidata public data.", flush=True)
                return data
        except Exception as exc:
            last_error = exc
            print(f"Free research fallback skipped candidate: {type(exc).__name__}: {exc}", flush=True)
    raise RuntimeError(f"Gemini failed and no adequately sourced free fallback topic was found: {last_error}")

def validate_story(data, state):
    required = ["topic", "title", "script", "place_name", "country_name", "map_label", "sources", "scenes"]
    for key in required:
        if not data.get(key):
            raise ValueError(f"Missing required field: {key}")
    words = data["script"].split()
    if not 65 <= len(words) <= 125:
        raise ValueError(f"Script word count out of range: {len(words)}")
    lat, lon = float(data["latitude"]), float(data["longitude"])
    if not (-85 <= lat <= 85 and -180 <= lon <= 180):
        raise ValueError("Invalid map coordinates")
    zoom = float(data.get("zoom_degrees", 8))
    if not 0.5 <= zoom <= 60:
        raise ValueError("Invalid map zoom")
    sources = data["sources"]
    if len(sources) < 2:
        raise ValueError("At least two sources are required")
    valid_sources = []
    for source in sources:
        url = str(source.get("url", "")).strip()
        parsed = urlparse(url)
        if parsed.scheme == "https" and parsed.netloc and source.get("supports"):
            valid_sources.append(source)
    if len(valid_sources) < 2:
        raise ValueError("At least two usable HTTPS source links are required")
    data["sources"] = valid_sources[:5]
    if len(data["scenes"]) != 5:
        raise ValueError("Exactly five map scenes are required")
    topic_key = re.sub(r"[^a-z0-9 ]", "", data["topic"].lower()).strip()
    for old in state.get("used_topics", [])[-500:]:
        old_key = re.sub(r"[^a-z0-9 ]", "", old.lower()).strip()
        if topic_key == old_key or (len(topic_key) > 12 and topic_key in old_key):
            raise ValueError("Topic has already been used")
    data["latitude"], data["longitude"] = lat, lon
    data["zoom_degrees"] = zoom
    data["title"] = str(data["title"]).strip()[:95]
    data["description"] = build_description(data)
    data["tags"] = [str(t).strip()[:30] for t in data.get("tags", []) if str(t).strip()][:15]


def build_description(data):
    lines = [
        data.get("summary", ""),
        "",
        "Sources:",
    ]
    for source in data["sources"]:
        lines.append(f"- {source.get('title','Source')} ({source.get('publisher','')}) — {source['url']}")
    lines += ["", "Map boundary data: Natural Earth via datasets/geo-countries (public-domain geometry).", "https://github.com/datasets/geo-countries", "", "#MapWhy #Geography #Shorts"]
    return "\n".join(x for x in lines if x is not None)[:4900]


def ensure_world_data():
    path = WORK / "countries.geojson"
    if not path.exists() or path.stat().st_size < 100_000:
        r = SESSION.get(GEOJSON_URL, timeout=90)
        r.raise_for_status()
        path.write_bytes(r.content)
    world = gpd.read_file(path)
    if world.empty:
        raise RuntimeError("Country boundary dataset is empty")
    return world


def find_country(world, name):
    name_col = next((c for c in ["name", "ADMIN", "NAME", "name_en"] if c in world.columns), None)
    if not name_col:
        return None
    target = name.casefold()
    matches = world[world[name_col].astype(str).str.casefold() == target]
    if matches.empty:
        matches = world[world[name_col].astype(str).str.contains(re.escape(name), case=False, na=False)]
    return matches.iloc[0] if not matches.empty else None


def render_map_image(world, data, index, output):
    lat, lon = data["latitude"], data["longitude"]
    scene_zoom = float(data["scenes"][index].get("zoom", [0.75, 1.0, 1.4, 1.9, 1.25][index]))
    scene_zoom = max(0.5, min(5.0, scene_zoom))
    zoom = data["zoom_degrees"] / scene_zoom
    aspect = WIDTH / HEIGHT
    half_h = zoom
    half_w = half_h * aspect
    x0, x1 = lon - half_w, lon + half_w
    y0, y1 = lat - half_h, lat + half_h
    x0, x1 = max(-180, x0), min(180, x1)
    y0, y1 = max(-85, y0), min(85, y1)

    fig = plt.figure(figsize=(6, 10.6667), dpi=180, facecolor="#071421")
    ax = fig.add_axes([0.025, 0.12, 0.95, 0.76], facecolor="#0b2235")
    world.plot(ax=ax, color="#24445a", edgecolor="#7893a5", linewidth=0.32)
    country = find_country(world, data["country_name"])
    if country is not None:
        gpd.GeoSeries([country.geometry], crs=world.crs).plot(
            ax=ax, color="#e0a43b", edgecolor="#ffe2a2", linewidth=1.0, alpha=0.95
        )
    ax.scatter([lon], [lat], s=85, c="#ff5a4e", edgecolors="white", linewidths=1.2, zorder=8)
    ax.annotate(data["map_label"][:35], (lon, lat), xytext=(10, 14), textcoords="offset points",
                color="white", fontsize=8, weight="bold", arrowprops=dict(arrowstyle="->", color="#ffb84d", lw=1.8),
                bbox=dict(boxstyle="round,pad=0.35", fc="#102b40", ec="#ffb84d", alpha=0.95))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("auto")
    ax.axis("off")
    fig.text(0.07, 0.94, "MAPWHY", color="#f5b84b", fontsize=17, weight="bold")
    fig.text(0.07, 0.905, data["title"][:48], color="white", fontsize=13, weight="bold", wrap=True)
    fig.text(0.07, 0.105, str(data["scenes"][index].get("caption", ""))[:75],
             color="#f5b84b", fontsize=11, weight="bold")
    fig.text(0.07, 0.055, f"{data['place_name']}  •  {data['country_name']}",
             color="#c5d4df", fontsize=9)
    fig.savefig(output, facecolor=fig.get_facecolor(), dpi=180)
    plt.close(fig)


def render_map_scenes(data):
    world = ensure_world_data()
    frames = []
    for i, scene in enumerate(data["scenes"]):
        path = WORK / f"map_{i}.png"
        render_map_image(world, data, i, path)
        frames.append(path)
    return frames


async def make_voice(text, path):
    import edge_tts
    communicate = edge_tts.Communicate(text, VOICE, rate="+4%")
    await communicate.save(str(path))


def run(cmd):
    subprocess.run(cmd, check=True)


def probe_duration(path):
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ])
    return float(result.decode().strip())


def create_video(data, frames):
    audio = WORK / "voice.mp3"
    asyncio.run(make_voice(data["script"], audio))
    duration = probe_duration(audio)
    if not 20 <= duration <= 65:
        raise RuntimeError(f"Voice duration outside Short range: {duration:.1f}s")

    # Build five animated map shots, each with gentle zoom movement.
    segment = duration / len(frames)
    parts = []
    for i, frame in enumerate(frames):
        part = WORK / f"segment_{i}.mp4"
        frames_count = max(1, int(segment * 30))
        vf = (
            "scale=1200:2134:force_original_aspect_ratio=increase,"
            "crop=1200:2134,"
            f"zoompan=z='min(zoom+0.0006,1.06)':d={frames_count}:"
            "x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30,"
            "setsar=1"
        )
        run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-i", str(frame),
             "-t", f"{segment:.3f}", "-vf", vf, "-an", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", str(part)])
        parts.append(part)

    concat = WORK / "concat.txt"
    concat.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts), encoding="utf-8")
    music = WORK / "music.wav"
    total = duration + 0.5
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
         f"aevalsrc=0.018*sin(2*PI*110*t)+0.012*sin(2*PI*164.81*t):s=44100:d={total:.2f}",
         "-af", "afade=t=in:d=1,afade=t=out:st=" + f"{max(0,total-2):.2f}" + ":d=2",
         "-ar", "44100", "-ac", "2", str(music)])

    output = WORK / "final.mp4"
    # Burn readable English subtitles with FFmpeg's subtitle filter using generated SRT.
    words = data["script"].split()
    groups = [" ".join(words[i:i+5]) for i in range(0, len(words), 5)]
    srt = WORK / "subtitles.srt"
    lines = []
    for i, group in enumerate(groups):
        start = duration * i / len(groups)
        end = duration * (i + 1) / len(groups)
        def stamp(sec):
            ms = int(sec * 1000)
            h, ms = divmod(ms, 3600000)
            m, ms = divmod(ms, 60000)
            s, ms = divmod(ms, 1000)
            return f"{h:02}:{m:02}:{s:02},{ms:03}"
        lines += [str(i+1), f"{stamp(start)} --> {stamp(end)}", group, ""]
    srt.write_text("\n".join(lines), encoding="utf-8")

    # Add high-contrast captions and mix narration with a quiet original audio bed.
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
         "-i", str(audio), "-i", str(music), "-filter_complex",
         "[2:a]volume=0.22[m];[1:a][m]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5[a]",
         "-vf", f"subtitles={srt}:force_style='FontName=DejaVu Sans,FontSize=52,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=3,Shadow=1,Alignment=2,MarginV=250'",
         "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-t", f"{duration:.2f}",
         "-movflags", "+faststart", str(output)])
    if output.stat().st_size < 200_000:
        raise RuntimeError("Rendered video is unexpectedly small")
    return output


def youtube_client():
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    creds = Credentials(
        None,
        refresh_token=os.environ["YT_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_CLIENT_ID"],
        client_secret=os.environ["YT_CLIENT_SECRET"],
    )
    return build("youtube", "v3", credentials=creds)


def upload_video(path, data):
    from googleapiclient.http import MediaFileUpload
    youtube = youtube_client()
    body = {
        "snippet": {
            "title": data["title"],
            "description": data["description"],
            "tags": data.get("tags", []) + ["MapWhy", "Geography", "Shorts"],
            "categoryId": "27",
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en"
        },
        "status": {"privacyStatus": "public", "selfDeclaredMadeForKids": False}
    }
    req = youtube.videos().insert(
        part="snippet,status", body=body,
        media_body=MediaFileUpload(str(path), chunksize=-1, resumable=True, mimetype="video/mp4")
    )
    response = None
    while response is None:
        status, response = req.next_chunk(num_retries=5)
        if status:
            print(f"YouTube upload {int(status.progress()*100)}%", flush=True)
    video_id = response["id"]
    print(f"Published: https://youtube.com/shorts/{video_id}", flush=True)
    return video_id


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    state = load_state()
    episode = int(state.get("episode", 0)) + 1
    # Prefer Gemini research/writing; if unavailable or exhausted, continue with free public-data fallback.
    if GEMINI_KEY:
        try:
            data = research_story(state, episode)
        except Exception as exc:
            print(f"Gemini pipeline failed: {type(exc).__name__}: {exc}. Switching to free research fallback.", flush=True)
            data = research_story_fallback(state, episode)
    else:
        print("GEMINI_API_KEY missing; using free research fallback.", flush=True)
        data = research_story_fallback(state, episode)

    print(f"Episode {episode}: {data['title']}", flush=True)
    frames = render_map_scenes(data)
    output = create_video(data, frames)

    # Save script and research sources beside the render for inspection.
    (WORK / "episode.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    if UPLOAD:
        video_id = upload_video(output, data)
        state["episode"] = episode
        state.setdefault("history", []).append({
            "episode": episode, "video_id": video_id, "title": data["title"],
            "topic": data["topic"], "category": data.get("category"),
            "published_at": datetime.now(timezone.utc).isoformat()
        })
        state.setdefault("used_topics", []).append(data["topic"])
        save_state(state)
    else:
        print("UPLOAD=0: rendered only; no YouTube upload was attempted.", flush=True)


if __name__ == "__main__":
    main()
