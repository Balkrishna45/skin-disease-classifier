# 🚀 Gemini Integration - Quick Start

Your Skin Disease Classifier is now connected to **Google Gemini AI** for smart treatment suggestions!

## ⚡ 3-Step Setup

### 1️⃣ Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2️⃣ Get a Free API Key
Visit: https://aistudio.google.com/app/apikey
- Click "Create API Key"
- Copy your key

### 3️⃣ Configure Your Key

**Option A - Environment Variable** (Easiest)
```powershell
$env:GOOGLE_API_KEY = "YOUR_KEY_HERE"
streamlit run app.py
```

**Option B - Secrets File**
Edit `.streamlit/secrets.toml`:
```toml
google_api_key = "YOUR_KEY_HERE"
```
Then run: `streamlit run app.py`

## ✨ What You Get

After uploading an image, you'll see:

```
📋 Disease Information (from database)
├─ 💊 Medical Treatments (AI-generated)
├─ 🏥 Home Care Tips (AI-generated)
└─ ⚠️ Doctor Tips (AI-generated)
```

### Example: Acne Detection

**AI-Powered Output:**
```
💊 Medical Treatments
1. Topical retinoids (tretinoin, adapalene)
2. Benzoyl peroxide 5-10%
3. Oral antibiotics for moderate-to-severe cases

🏥 Home Care
1. Wash face twice daily with gentle cleanser
2. Use oil-free, non-comedogenic moisturizer
3. Avoid squeezing or picking at acne

⚠️ Doctor Tips
- See a dermatologist if symptoms persist beyond 8-12 weeks
- Isotretinoin is effective for severe nodular acne
```

## 📊 Cost & Quotas

| Plan | Rate | Cost |
|------|------|------|
| **Free Tier** | 60 req/min | $0 |
| **Pro** | Higher | ~$0.0001-0.0005/request |

*Cost is negligible. Free tier is perfect for development!*

## 🔧 Configuration Files

- **`gemini_treatment.py`** - Core Gemini integration
- **`.streamlit/secrets.toml`** - Your API key (NEVER commit!)
- **`.gitignore`** - Protects secrets
- **`GEMINI_SETUP.md`** - Detailed setup guide

## 🆘 Troubleshooting

### Error: "API key not configured"
✅ Check environment variable or update `.streamlit/secrets.toml`

### Error: "Could not fetch Gemini suggestions"
✅ Verify API key is correct and has no extra spaces
✅ Check internet connection
✅ Wait a moment and try again

### Slow responses?
✅ Responses are cached for 1 hour
✅ First classification for a disease might be slower (API call)
✅ Same disease classification afterwards will be instant!

## 📚 Full Documentation

See `GEMINI_SETUP.md` for:
- Detailed setup instructions
- Advanced configuration
- Customizing AI responses
- Cost optimization tips

## ✅ Ready?

```powershell
streamlit run app.py
```

Upload a skin image and watch the AI magic! 🎉

---

**Need help?** 
- Google Gemini Docs: https://ai.google.dev
- Streamlit Secrets: https://docs.streamlit.io/develop/concepts/connections/secrets-management
