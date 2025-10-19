import os
import json
import requests
import httpx
import asyncio
from typing import Dict, Any
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type


# --- Replace the existing call_openai_chat with this implementation ---
@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(min=1, max=8),
    retry=retry_if_exception_type(Exception)
)
async def call_openai_chat(prompt: str, max_tokens: int = 400) -> str:
    """
    Call OpenAI Chat Completions via REST using httpx.
    Requires OPENAI_API_KEY env var to be set.
    Returns the assistant content (string).
    Retries on transient errors.
    """
    key = os.getenv("OPENAI_API_KEY", "your-openai-key")
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    if key == "your-openai-key" or not key:
        # offline fallback for local testing
        fallback = json.dumps({
            "verdict": "INSUFFICIENT",
            "confidence": 0.25,
            "rationale": "Offline mode: no OpenAI key provided. Set OPENAI_API_KEY to get real LLM responses.",
            "sources": []
        })
        return fallback

    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.post(url, headers=headers, json=payload)
        r.raise_for_status()
        data = r.json()
        if "choices" not in data or len(data["choices"]) == 0:
            raise Exception("OpenAI response missing choices")
        content = data["choices"][0]["message"]["content"]

        # Try parsing or extracting JSON safely
        content_str = content.strip()
        try:
            json.loads(content_str)
            return content_str
        except Exception:
            first = content_str.find("{")
            last = content_str.rfind("}")
            if first != -1 and last != -1 and last > first:
                candidate = content_str[first:last+1]
                try:
                    json.loads(candidate)
                    return candidate
                except Exception:
                    return content_str
            else:
                return content_str
# --- end replacement ---


class FactCheckAgent:
    """
    A fact-checking agent that verifies factual claims using either
    Google's Fact Check API or OpenAI fallback verification.
    """

    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("FACTCHECK_API_KEY")
        self.api_url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

    def verify_fact(self, claim: str) -> Dict[str, Any]:
        """
        Checks a claim for factual accuracy.
        """
        if not claim or not isinstance(claim, str):
            return {
                "claim": claim,
                "status": "error",
                "details": "Invalid or empty claim provided.",
            }

        if not self.api_key:
            return self._mock_fact_check(claim)

        try:
            params = {"query": claim, "key": self.api_key, "languageCode": "en"}
            response = requests.get(self.api_url, params=params, timeout=8)

            if response.status_code != 200:
                return {
                    "claim": claim,
                    "status": "error",
                    "details": f"Fact Check API returned {response.status_code}",
                }

            data = response.json()
            return self._parse_factcheck_response(claim, data)

        except requests.RequestException as e:
            return {
                "claim": claim,
                "status": "error",
                "details": f"Request failed: {str(e)}",
            }

    def _parse_factcheck_response(self, claim: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parses the Fact Check Tools API response into a simplified structure.
        """
        claims = data.get("claims", [])
        if not claims:
            return {
                "claim": claim,
                "status": "no_evidence",
                "details": "No fact-checks found for this claim.",
            }

        first = claims[0]
        review = first.get("claimReview", [{}])[0]
        return {
            "claim": claim,
            "status": review.get("textualRating", "unknown"),
            "publisher": review.get("publisher", {}).get("name", "unknown"),
            "url": review.get("url", ""),
            "details": review.get("title", ""),
        }

    def _mock_fact_check(self, claim: str) -> Dict[str, Any]:
        """
        Fallback verification logic if API key is unavailable.
        """
        keywords_true = ["earth", "india", "solar", "water"]
        verdict = "likely_true" if any(k in claim.lower() for k in keywords_true) else "uncertain"
        return {
            "claim": claim,
            "status": verdict,
            "details": "Offline heuristic used (mock mode).",
        }

    async def verify_with_llm(self, claim: str) -> Dict[str, Any]:
        """
        Uses OpenAI (via REST) to perform reasoning-based fact check if FactCheck API fails.
        """
        prompt = f"""
        You are a fact-checking assistant. Analyze the following statement:
        "{claim}"
        Provide a JSON with fields:
        - verdict: one of TRUE, FALSE, MIXED, or INSUFFICIENT
        - confidence: 0.0–1.0
        - rationale: short reasoning
        - sources: list of any known credible sources or '[]' if none.
        """
        try:
            raw = await call_openai_chat(prompt)
            return json.loads(raw)
        except Exception as e:
            return {
                "verdict": "INSUFFICIENT",
                "confidence": 0.0,
                "rationale": f"LLM fact-check failed: {str(e)}",
                "sources": [],
            }


# --- Example test harness (optional) ---
if __name__ == "__main__":
    import asyncio

    async def main():
        agent = FactCheckAgent()
        claim = "The Taj Mahal is located in Agra, India."
        print(agent.verify_fact(claim))

        llm_result = await agent.verify_with_llm("The Earth has two moons.")
        print(llm_result)

    asyncio.run(main())

from fastapi import FastAPI

app = FastAPI(title="FactCheck Agent")

@app.get("/")
def home():
    return {"message": "FactCheck Agent is running!"}
