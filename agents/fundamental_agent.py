from __future__ import annotations

from typing import Dict, Any, List

from services.llm_client import LLMClient


class FundamentalAgent:
    """
    Economic Context Analyst:
      - Uses LLM for quick synthesis (OpenRouter primary, DeepSeek fallback)
      - On failure, returns neutral HOLD
    """

    def __init__(self) -> None:
        self.llm = LLMClient()

    def analyze(self, context: Dict[str, Any]) -> Dict[str, Any]:
        symbol = (context or {}).get("instrument", "UNKNOWN")
        pre = (context or {}).get("pre_event", {})
        try:
            messages: List[Dict[str, str]] = [
                {"role": "system", "content": "You are an expert FX macro analyst. Be concise and probabilistic."},
                {"role": "user", "content": f"Instrument: {symbol}\n"
                                            f"Pre-event context: {pre}\n"
                                            f"Give: (decision=buy/sell/hold) and (confidence 0..1)."}
            ]
            text = self.llm.chat(messages)
            lower = text.lower()
            decision = "hold"
            if "buy" in lower:
                decision = "buy"
            elif "sell" in lower:
                decision = "sell"
            conf = 0.5
            # crude confidence extraction if author includes a number like "0.7" or "70%"
            tokens = lower.replace("%", " ").replace(",", " ").split()
            for tok in tokens:
                try:
                    val = float(tok)
                    if 0.0 <= val <= 1.0:
                        conf = val; break
                    if 1.0 < val <= 100.0:
                        conf = min(1.0, val / 100.0); break
                except Exception:
                    pass
            return {"ok": True, "decision": decision, "confidence": float(conf), "reason": text[:500]}
        except Exception as e:
            return {"ok": False, "decision": "hold", "confidence": 0.5, "reason": f"LLM unavailable: {e}"}
