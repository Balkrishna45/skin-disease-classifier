"""
gemini_treatment.py - Gemini integration for treatment suggestions.
"""

import json
import os
import time
from typing import Optional

import streamlit as st

try:
    from google import genai
except ImportError:
    genai = None


# Keep the most reliable models that worked in our smoke test
MODEL_CANDIDATES = (
    "gemini-2.5-flash",
    "gemini-2.0-flash",
)


LOCAL_FALLBACK = {
    "treatments": [
        "Use only gentle, fragrance-free skin products and avoid harsh scrubbing.",
        "Keep the area clean and dry; avoid picking or squeezing lesions.",
        "Use broad-spectrum sunscreen daily to reduce irritation and post-inflammatory marks.",
    ],
    "home_remedies": [
        "Wash with lukewarm water and pat dry with a clean towel.",
        "Avoid sharing personal items such as towels, razors, or makeup.",
        "Track triggers such as sweat, stress, new products, or foods.",
    ],
    "doctor_tips": [
        "This is educational support, not a diagnosis.",
        "See a dermatologist if symptoms worsen, spread, or do not improve within 1-2 weeks.",
        "Seek urgent care for fever, severe pain, rapid swelling, or signs of infection.",
    ],
}


def get_api_key() -> Optional[str]:
    """Read the Gemini API key from Streamlit secrets or environment variables."""
    if hasattr(st, "secrets") and "google_api_key" in st.secrets:
        return st.secrets["google_api_key"]

    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


@st.cache_resource(show_spinner=False)
def _get_client():
    """Create and cache a Gemini client."""
    if genai is None:
        return None

    api_key = get_api_key()
    if not api_key:
        return None

    return genai.Client(api_key=api_key)


def _build_prompt(disease_name: str, confidence: float, disease_description: str) -> str:
    parts = [
        f"You are a dermatology assistant. The predicted condition is {disease_name}.",
        f"Prediction confidence: {confidence:.1%}.",
    ]
    if disease_description:
        parts.append(f"Local disease description: {disease_description}")

    parts.append(
        "Return ONLY valid JSON with keys treatments, home_remedies, and doctor_tips. "
        "Each value must be a list of 3-4 short strings. Keep advice general, safe, and concise. "
        "Always remind the user that this is not a diagnosis and they should see a dermatologist."
    )
    return "\n".join(parts)


def _parse_response_text(response_text: str) -> dict:
    json_start = response_text.find("{")
    json_end = response_text.rfind("}") + 1
    if json_start >= 0 and json_end > json_start:
        try:
            payload = json.loads(response_text[json_start:json_end])
            return {
                "treatments": payload.get("treatments", []),
                "home_remedies": payload.get("home_remedies", []),
                "doctor_tips": payload.get("doctor_tips", []),
            }
        except json.JSONDecodeError:
            pass

    return {
        "treatments": [response_text[:500]],
        "home_remedies": [],
        "doctor_tips": [],
    }


def _is_retryable_error(error_message: str) -> bool:
    retry_tokens = ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "timeout")
    lowered = error_message.lower()
    return any(token.lower() in lowered for token in retry_tokens)


def _friendly_error_message(errors: list[str]) -> str:
    joined = " | ".join(errors)
    lowered = joined.lower()
    if "429" in lowered or "resource_exhausted" in lowered or "quota" in lowered:
        return (
            "Gemini quota is temporarily exhausted. "
            "Showing local care guidance for now."
        )
    if "503" in lowered or "unavailable" in lowered:
        return (
            "Gemini service is temporarily unavailable. "
            "Showing local care guidance for now."
        )
    return "Gemini suggestions are temporarily unavailable. Showing local care guidance for now."


def _local_fallback_payload(reason: str, error_message: str) -> dict:
    return {
        **LOCAL_FALLBACK,
        "success": True,
        "source": "local_fallback",
        "warning": reason,
        "error": error_message,
    }


def get_gemini_treatment(
    disease_name: str,
    confidence: float,
    disease_description: str = "",
) -> dict:
    """Generate treatment suggestions using Gemini with retry logic."""
    if genai is None:
        return {
            "treatments": [],
            "home_remedies": [],
            "doctor_tips": [],
            "success": False,
            "source": "error",
            "error": "google-genai package not installed. Run: pip install google-genai",
        }

    api_key = get_api_key()
    if not api_key:
        return {
            "treatments": [],
            "home_remedies": [],
            "doctor_tips": [],
            "success": False,
            "source": "error",
            "error": "Google API key not configured",
        }

    client = _get_client()
    if client is None:
        return {
            "treatments": [],
            "home_remedies": [],
            "doctor_tips": [],
            "success": False,
            "source": "error",
            "error": "Failed to initialize Gemini client",
        }

    prompt = _build_prompt(disease_name, confidence, disease_description)
    errors: list[str] = []
    max_retries = 3

    for model_name in MODEL_CANDIDATES:
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                parsed = _parse_response_text(response.text or "")
                return {
                    **parsed,
                    "success": True,
                    "source": "gemini",
                    "model": model_name,
                }
            except Exception as api_error:
                error_str = str(api_error)
                if _is_retryable_error(error_str) and attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                errors.append(f"{model_name}: {error_str[:120]}")
                break

    reason = _friendly_error_message(errors)
    return _local_fallback_payload(reason=reason, error_message=" | ".join(errors)[:300])


@st.cache_data(ttl=3600)
def get_cached_gemini_treatment(
    disease_name: str,
    confidence_bucket: float,
    disease_description: str,
) -> dict:
    """Cache Gemini responses for one hour to reduce quota usage."""
    return get_gemini_treatment(disease_name, confidence_bucket, disease_description)


def display_gemini_treatment(disease_name: str, confidence: float, disease_description: str = ""):
    """Render Gemini treatment suggestions in Streamlit."""
    placeholder = st.empty()

    with placeholder.container():
        st.info("🤖 Loading AI-powered treatment suggestions...")

    rounded_confidence = round(confidence, 2)
    result = get_cached_gemini_treatment(
        disease_name,
        rounded_confidence,
        disease_description,
    )

    with placeholder.container():
        if result["success"]:
            if result.get("source") == "gemini":
                st.success("✅ Treatment suggestions (powered by Google Gemini)")
            else:
                st.info("💡 Using local fallback guidance (Gemini temporarily unavailable)")

            if result.get("warning"):
                st.caption(result["warning"])

            col1, col2, col3 = st.columns(3)

            with col1:
                st.subheader("Medical Treatments")
                for idx, treatment in enumerate(result["treatments"], 1):
                    st.write(f"{idx}. {treatment}")

            with col2:
                st.subheader(" Home Care")
                for idx, remedy in enumerate(result["home_remedies"], 1):
                    st.write(f"{idx}. {remedy}")

            with col3:
                st.subheader(" Doctor Tips")
                for tip in result["doctor_tips"]:
                    st.warning(f" {tip}")
        else:
            st.warning(f" Could not fetch Gemini suggestions: {result.get('error', 'Unknown error')}")
            st.info(
                "💡 **Setup Instructions**: Configure your Google API key:\n"
                "1. Get a free API key from [Google AI Studio](https://aistudio.google.com/app/apikey)\n"
                "2. Set `GOOGLE_API_KEY` environment variable, or\n"
                "3. Add to `.streamlit/secrets.toml`: `google_api_key = \"your-key-here\"`"
            )
