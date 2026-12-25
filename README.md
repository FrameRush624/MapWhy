# MapWhy

**MapWhy explains the strange things you notice on maps.**

This repository powers an English-language YouTube Shorts channel. It creates and uploads **8 Shorts per day**. It does not create long-form videos.

## What it does

1. Generates one geography question and a short English script per scheduled run.
2. Uses Gemini with Google Search grounding to research the topic.
3. Rejects scripts without usable source URLs, a clear factual explanation, valid coordinates and a coherent map focus.
4. Downloads Natural Earth country boundaries and renders animated map scenes with a world-to-location zoom.
5. Creates English narration, timed subtitles and a subtle procedural audio bed.
6. Uploads one vertical Short to YouTube and saves its topic history to prevent repetition.

## GitHub Actions schedule

The workflow runs 8 times per day, approximately every 3 hours (UTC). Each run creates and uploads one Short. The workflow can also be started manually.

## Required GitHub Actions secrets

- `GEMINI_API_KEY` — Google AI Studio Gemini API key. The script uses Gemini Google Search grounding.
- `YT_CLIENT_ID` — Google OAuth client ID.
- `YT_CLIENT_SECRET` — Google OAuth client secret.
- `YT_REFRESH_TOKEN` — refresh token for the YouTube channel that should receive the Shorts.

Never commit API keys or OAuth tokens to this repository.

## First-run safety

The workflow defaults to `UPLOAD=0`. Run it manually once to generate and inspect a video artifact. After confirming the result, change the workflow's `UPLOAD` environment value to `1` to enable automatic publishing.

## Important YouTube quota note

The YouTube Data API commonly allocates 10,000 quota units per day by default, and a video upload can consume 1,600 units. Eight API uploads can therefore exceed the default daily quota. The channel's API project may need an approved quota increase or another upload arrangement before all 8 uploads can succeed every day.

## Local run

Install FFmpeg and Python dependencies, set the required environment variables, then run:

```bash
pip install -r requirements.txt
python bot.py
```

Set `UPLOAD=0` to render without uploading. A manual run creates one Short; the scheduled workflow invokes the script eight times daily.
