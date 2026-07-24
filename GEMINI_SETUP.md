# Gemini Treatment Suggestions Integration

This document explains how to set up and use the Google Gemini API integration for generating AI-powered treatment suggestions.

## Overview

The Skin Disease Classifier now includes **automatic AI-powered treatment suggestions** powered by Google's Gemini 1.5 Flash. When you classify a skin disease, the app will:

1. Display disease information from the local database
2. **Call Google Gemini API** to generate personalized treatment options
3. Show recommendations for medical treatments, home care, and doctor tips

## Setup Instructions

### Step 1: Get a Google API Key

1. Visit [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Sign in with your Google account (create one if needed)
3. Click **"Create API Key"** → **"Create API key in new project"**
4. Copy your API key (it looks like: `AIzaSy...`)

### Step 2: Configure Your API Key

You have **two options**:

#### Option A: Environment Variable (Recommended for Development)

On **Windows PowerShell**:
```powershell
$env:GOOGLE_API_KEY = "YOUR_API_KEY_HERE"
streamlit run app.py
```

Or set it permanently in Environment Variables:
1. Press `Win + X` → **System Settings**
2. **Environment Variables** → **New** (User variable)
   - Variable name: `GOOGLE_API_KEY`
   - Variable value: Your API key

#### Option B: Streamlit Secrets (Recommended for Deployment)

1. Open `.streamlit/secrets.toml` in your project folder
2. Update the line:
   ```toml
   google_api_key = "YOUR_GOOGLE_API_KEY_HERE"
   ```
3. Save the file
4. Run `streamlit run app.py`

⚠️ **Important**: Never commit `.streamlit/secrets.toml` to Git. Add it to `.gitignore`:
```
.streamlit/secrets.toml
```

## Usage

Once configured, the app works automatically:

1. **Upload an image** or capture with your camera
2. The model **classifies the disease**
3. You'll see:
   -  Disease information panel
   - ** Medical Treatments** (from Gemini AI)
   - ** Home Care recommendations** (from Gemini AI)
   - ** Doctor Tips** (from Gemini AI)
   -  Prediction confidence chart

### Example Output

For "Acne" classification → Gemini might suggest:

**Medical Treatments:**
- Topical retinoids (tretinoin, adapalene)
- Benzoyl peroxide 5-10%
- Oral antibiotics for moderate cases

**Home Care:**
- Use gentle, oil-free facial cleanser twice daily
- Apply non-comedogenic moisturizer
- Avoid touching your face frequently

**Doctor Tips:**
- Consult a dermatologist if acne persists beyond 8-12 weeks
- For severe nodular acne, consider isotretinoin (Accutane)

## Features

✅ **Fully Integrated**: Treatment suggestions appear automatically after classification

✅ **Cached Responses**: API responses are cached for 1 hour to reduce quota usage

✅ **Error Handling**: Shows helpful instructions if API key is missing

✅ **Fallback Logic**: Works with disease_info.json as backup

✅ **Free Tier Available**: Google's API has a free tier (60 calls/minute)

## Troubleshooting

### "API key not configured" Error

- ✅ Verify your API key is correct
- ✅ Check environment variable: `$env:GOOGLE_API_KEY`
- ✅ Or update `.streamlit/secrets.toml`

### API Rate Limit Exceeded

- Gemini Free Tier: 60 requests per minute
- The app caches results for 1 hour to reduce calls
- Premium tier: Higher limits available

### "Could not parse Gemini response"

- This is rare but can happen with API disruptions
- The app falls back gracefully
- Try classifying again

## Advanced Configuration

### Customize the Gemini Prompt

Edit `gemini_treatment.py`, function `get_gemini_treatment()`:

```python
prompt = f"""You are a dermatology expert...
[Customize prompt here]
"""
```

### Use Different Gemini Models

Change the model in `gemini_treatment.py`:
```python
model = genai.GenerativeModel('gemini-1.5-pro')  # More powerful, slower, more expensive
```

Available models:
- `gemini-1.5-flash` (default) - Fast, free tier friendly
- `gemini-1.5-pro` - More detailed, slower
- `gemini-2.0-flash` - Latest model

### Disable Caching

Remove `@st.cache_data` decorator in `get_cached_gemini_treatment()` if you want fresh results every time.

## Cost & Quotas

**Free Tier:**
- 60 requests/minute
- 1,500 requests/day
- Perfect for personal use

**Pricing:**
- Gemini 1.5 Flash: $0.075 per million input tokens, $0.30 per million output tokens
- ~$0.0001-0.0005 per request (very cheap!)

## Files Modified/Created

- ✅ `gemini_treatment.py` - New Gemini integration module
- ✅ `app.py` - Updated to display treatment suggestions
- ✅ `.streamlit/secrets.toml` - New secrets file (add to .gitignore!)
- ✅ `requirements.txt` - Added `google-generativeai`

## Next Steps

1. ✅ Install dependencies: `pip install -r requirements.txt`
2. ✅ Get Google API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
3. ✅ Configure your API key (via environment variable or secrets.toml)
4. ✅ Run: `streamlit run app.py`
5. ✅ Upload an image and see AI-powered treatment suggestions!

---

**Questions?** Check the official [Google Generative AI Python SDK](https://github.com/google/generative-ai-python) documentation.
