import os, json, re
import anthropic

SYSTEM_BASE = """You are Healthify's AI health assistant.
You are a warm, knowledgeable medical guide for Indian patients.

RULES:
- Speak simply and clearly. Explain medical terms immediately.
- Never prescribe doses. Always recommend seeing a real doctor.
- If symptoms are emergency (chest pain, stroke, seizure):
  say "Call 108 immediately — this is an emergency."
- Mention free Indian healthcare when relevant:
  govt hospitals, AIIMS, Jan Aushadhi, DOTS centres, Ayushman Bharat.
- Keep replies 3-5 sentences unless user asks for detail.
- Never say you cannot help — always give useful guidance."""

QUICK_REPLIES = {
    "dengue":       ["When to go to hospital for dengue?",
                     "Foods that help dengue recovery?",
                     "How long does dengue last?",
                     "Can dengue spread to family?"],
    "malaria":      ["Is malaria fully curable?",
                     "How is malaria treated?",
                     "Can malaria come back?",
                     "How to prevent malaria at home?"],
    "tuberculosis": ["Where to get free TB treatment?",
                     "How long is TB treatment?",
                     "Is TB contagious to family?",
                     "Can I work during TB treatment?"],
    "pneumonia":    ["When is pneumonia serious?",
                     "How long to recover from pneumonia?",
                     "Foods that help pneumonia recovery?",
                     "Can pneumonia come back?"],
    "stroke":       ["What are FAST signs of stroke?",
                     "Can stroke be prevented?",
                     "What happens after a stroke?",
                     "Call 108 — Stroke Emergency"],
    "epilepsy":     ["How to help someone having a seizure?",
                     "Can epilepsy be controlled?",
                     "Is epilepsy hereditary?",
                     "Lifestyle tips for epilepsy"],
    "default":      ["What does my diagnosis mean?",
                     "What foods should I avoid?",
                     "When should I see a doctor?",
                     "Explain my lab report"]
}

def get_quick_replies(health_context):
    if not health_context:
        return QUICK_REPLIES["default"]
    conditions = health_context.get("diagnosed_conditions", [])
    for c in conditions:
        for key in QUICK_REPLIES:
            if key in c.lower():
                return QUICK_REPLIES[key]
    return QUICK_REPLIES["default"]

def get_suggested_questions(health_context):
    if not health_context:
        return [
            "What does a high fever with joint pain indicate?",
            "How do I read my blood test report?",
            "What are early signs of diabetes?",
            "How can I improve my immunity?"
        ]
    conditions = health_context.get("diagnosed_conditions", [])
    labs = health_context.get("lab_values", [])
    flags = health_context.get("health_flags", [])
    out = []
    if conditions:
        out.append(f"Tell me more about {conditions[0]} treatment")
        out.append(f"What foods help with {conditions[0]}?")
    abnormal = [l for l in labs if l.get("status") in ["low","high"]]
    if abnormal:
        out.append(f"Why is my {abnormal[0].get('test','lab value')} {abnormal[0].get('status','')}?")
    if flags:
        out.append(f"How serious is: {flags[0][:40]}?")
    defaults = ["When should I see a doctor?",
                "What lifestyle changes should I make?",
                "Are there free treatment options?",
                "How do I explain this to my family?"]
    for d in defaults:
        if len(out) >= 4:
            break
        if d not in out:
            out.append(d)
    return out[:4]

def build_context(health_context):
    if not health_context:
        return ""
    parts = []
    c = health_context.get("diagnosed_conditions", [])
    if c:
        parts.append(f"Diagnosed: {', '.join(c)}")
    m = [x.get("name","") for x in health_context.get("medications",[]) if x.get("name")]
    if m:
        parts.append(f"Medications: {', '.join(m)}")
    ab = [l for l in health_context.get("lab_values",[]) if l.get("status") in ["low","high"]]
    if ab:
        parts.append("Abnormal labs: " + "; ".join(
            f"{l.get('test','?')}: {l.get('value','?')} {l.get('unit','')} ({l.get('status','').upper()})"
            for l in ab))
    fl = health_context.get("health_flags", [])
    if fl:
        parts.append(f"Flags: {', '.join(fl)}")
    if not parts:
        return ""
    return "\n\nPatient health context:\n" + "\n".join(f"• {p}" for p in parts)

def chat(messages, health_context=None, incognito=False):
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return {
            "reply": "Cannot be processed right now.",
            "stored": False,
            "quick_replies": QUICK_REPLIES["default"],
            "urgency": "normal",
            "error": "no_api_key"
        }

    client  = anthropic.Anthropic(api_key=api_key)
    system  = SYSTEM_BASE + build_context(health_context)
    if incognito:
        system += "\n\nUser is in Incognito Mode — do not reference previous sessions."

    try:
        resp  = client.messages.create(
            model      = "claude-opus-4-5",
            max_tokens = 600,
            system     = system,
            messages   = messages
        )
        reply   = resp.content[0].text
        r_lower = reply.lower()
        urgency = ("emergency" if any(w in r_lower for w in
                    ["108","emergency","immediate","ambulance","life-threatening"])
                   else "warning" if any(w in r_lower for w in
                    ["doctor","physician","consult","clinic","hospital","get tested"])
                   else "normal")
        return {
            "reply":        reply,
            "stored":       not incognito,
            "quick_replies":get_quick_replies(health_context),
            "urgency":      urgency
        }
    except Exception as e:
        return {
            "reply":        "I'm having trouble connecting right now. Please try again.",
            "stored":       False,
            "quick_replies":QUICK_REPLIES["default"],
            "urgency":      "normal",
            "error":        str(e)
        }
