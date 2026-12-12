"""Synthetic help-desk ticket generator.

Every ticket is fake. Tickets are stitched together from phrase banks using a
seeded random.Random, so the same seed always produces the same CSV.

Each ticket gets a hidden "impact" (one user, a team, or a whole site) and
"urgency" (high, medium, low). The text includes phrases that hint at those,
and the priority label comes from an impact x urgency matrix.

Some noise is added on purpose: a few priorities are nudged by one level and a
few tickets are filed under the wrong category, like real ticket history.
"""

from __future__ import annotations

import csv
import random
import re
from pathlib import Path

DEFAULT_SEED = 42
DEFAULT_ROWS = 1000
DEFAULT_PATH = Path("data/tickets.csv")
FIELDS = ["ticket_id", "text", "category", "priority", "template"]

# Password resets dominate real queues; security incidents are rare.
CATEGORY_WEIGHTS = {
    "account_access": 22,
    "network_vpn": 17,
    "software_install": 15,
    "email": 14,
    "hardware": 13,
    "printer": 12,
    "security_incident": 7,
}

# (text, kind). kind is "incident", "request", "report" (security, not yet
# acted on), "active" (security, something already happened) or "critical".
PROBLEMS = {
    "account_access": [
        ("I forgot my password and can't log in", "incident"),
        ("my account is locked out after too many attempts", "incident"),
        ("my password expired and the reset page gives an error", "incident"),
        ("the MFA code isn't coming to my phone anymore", "incident"),
        ("I got a new phone and need to move my authenticator app", "request"),
        ("I need access to the shared finance drive", "request"),
        ("we have a new hire starting Monday who needs an account set up", "request"),
        ("the SSO page just loops back to the sign in screen", "incident"),
        ("windows says my password is incorrect but I know it's right", "incident"),
        ("I'm locked out of my email account after the password change", "incident"),
        ("can you add me to the marketing group so I can see their folders", "request"),
        ("self service password reset says my security answers are wrong", "incident"),
        ("I can't log in to Outlook since my password reset this morning", "incident"),
    ],
    "network_vpn": [
        ("my VPN keeps disconnecting every few minutes", "incident"),
        ("I can't connect to the VPN from home", "incident"),
        ("the wifi in conference room B keeps dropping", "incident"),
        ("internet is really slow today", "incident"),
        ("I can't reach the shared drive, it says network path not found", "incident"),
        ("GlobalProtect is stuck on connecting", "incident"),
        ("the ethernet port at my desk doesn't work", "incident"),
        ("websites won't load but I'm connected to the network", "incident"),
        ("can I get VPN access set up for working from home", "request"),
        ("the guest wifi password doesn't work for our visitor", "incident"),
        ("remote desktop to my office PC times out over the VPN", "incident"),
        ("I can't print to the office printer when I'm on the VPN at home", "incident"),
    ],
    "hardware": [
        ("my laptop won't turn on at all", "incident"),
        ("the screen on my laptop is flickering", "incident"),
        ("my second monitor isn't detected", "incident"),
        ("the keyboard is missing keys and some don't type", "incident"),
        ("my laptop battery dies in under an hour", "incident"),
        ("the docking station stopped charging my laptop", "incident"),
        ("I spilled coffee on my keyboard", "incident"),
        ("my mouse is not working even with new batteries", "incident"),
        ("the laptop fan is super loud and it gets really hot", "incident"),
        ("can I get a second monitor for my desk", "request"),
        ("my headset mic isn't picking up audio on calls", "incident"),
        ("the laptop wifi card isn't showing up in device manager", "incident"),
        ("my laptop screen went black after installing updates", "incident"),
    ],
    "software_install": [
        ("I need Visio installed on my laptop", "request"),
        ("can you install Python and VS Code for me", "request"),
        ("Teams won't install, it fails with error 1603", "incident"),
        ("Excel keeps crashing when I open large files", "incident"),
        ("Adobe Reader asks for an admin password to update", "incident"),
        ("I need a license for Adobe Acrobat Pro", "request"),
        ("the accounting app won't open after the update", "incident"),
        ("Zoom says the version is too old and won't let me join", "incident"),
        ("software center shows the install as failed", "incident"),
        ("can I get Tableau installed for a project", "request"),
        ("Chrome extensions are blocked and I need one for work", "request"),
        ("Word freezes every time I try to save", "incident"),
        ("I need the VPN client installed on my new laptop", "request"),
    ],
    "email": [
        ("Outlook keeps asking for my password", "incident"),
        ("I'm not receiving any emails since this morning", "incident"),
        ("my mailbox is full and I can't send", "incident"),
        ("emails to billing@example.com are bouncing back", "incident"),
        ("I need access to the shared support mailbox", "request"),
        ("my calendar invites aren't showing up for other people", "incident"),
        ("Outlook search doesn't find anything older than a week", "incident"),
        ("can you set up an out of office auto reply for me", "request"),
        ("email on my phone stopped syncing", "incident"),
        ("I accidentally deleted a folder in Outlook, can it be restored", "request"),
        ("attachments over 10MB won't send", "incident"),
        ("I need a distribution list created for the events team", "request"),
        ("my email password works on the website but not in the Outlook app", "incident"),
    ],
    "printer": [
        ("the printer on the 2nd floor is jammed", "incident"),
        ("my print jobs are stuck in the queue", "incident"),
        ("the printer says offline even though it's on", "incident"),
        ("prints come out with streaks and faded lines", "incident"),
        ("I can't scan to email from the copier", "incident"),
        ("the printer is out of toner", "incident"),
        ("can you add the new color printer to my laptop", "request"),
        ("the badge release printer won't read my card", "incident"),
        ("double sided printing stopped working", "incident"),
        ("the label printer in shipping prints blank labels", "incident"),
        ("the printer driver won't install on my laptop", "incident"),
    ],
    "security_incident": [
        ("I got a weird email asking me to verify my account, it looks like phishing", "report"),
        ("I clicked a link in a suspicious email and entered my password", "active"),
        ("there's a popup saying my computer is infected and to call a number", "active"),
        ("I got an alert about a sign in from a country I've never been to", "active"),
        ("my account sent emails to all my contacts that I didn't write", "active"),
        ("someone called pretending to be IT and asked for my MFA code", "report"),
        ("I found a USB stick in the parking lot, should I plug it in", "report"),
        ("antivirus quarantined something called trojan on my laptop", "active"),
        ("all my files have a weird extension and there's a ransom note", "critical"),
        ("a screen says our files are encrypted and we need to pay bitcoin", "critical"),
        ("I think I left my work laptop on the train", "active"),
        ("I got an email saying my password expires today with a link to keep it", "report"),
    ],
}

# Very short tickets, like the ones people send from their phone.
SHORT_FORMS = {
    "account_access": ["pw reset pls", "locked out", "password expired", "cant log in",
                       "mfa not working", "account locked again", "need password reset"],
    "network_vpn": ["vpn down", "vpn wont connect", "no internet", "wifi keeps dropping",
                    "vpn disconnecting", "network slow"],
    "hardware": ["laptop wont turn on", "monitor not working", "broken keyboard",
                 "laptop overheating", "dock not working"],
    "software_install": ["need visio", "install python pls", "excel crashing",
                         "teams install failed", "need adobe pro"],
    "email": ["not getting emails", "outlook not working", "mailbox full",
              "email bouncing", "outlook password prompt"],
    "printer": ["printer jammed", "printer offline", "cant print", "printer out of toner",
                "print queue stuck"],
    "security_incident": ["phishing email", "clicked a bad link", "virus popup",
                          "suspicious login alert", "possible phishing"],
}

IMPACT_CUES = {
    "user": ["it's just me as far as I know", "my coworkers seem fine",
             "I haven't heard of anyone else having it"],
    "team": ["a few people on my team have the same problem",
             "the whole accounting team is seeing this", "3 of us in HR are affected",
             "our department can't use it either", "several people in sales noticed it too"],
    "site": ["the entire office is affected", "nobody in the building can use it",
             "everyone at the Riverside branch has this", "all users on the 3rd floor are down",
             "it's company wide"],
}
# Requests are about need, not breakage, so they get their own team phrasing.
REQUEST_TEAM_CUES = ["a few people on my team need this too", "our whole team will need it",
                     "the new interns need the same thing"]

URGENCY_CUES = {
    "high": ["I can't work at all", "this is blocking payroll today",
             "we have a client demo in an hour", "URGENT", "please fix asap",
             "nothing works", "we are losing sales", "I have a deadline at 3pm"],
    "medium": ["it's slowing me down", "I can work around it for now",
               "it's pretty annoying", "it happens a couple times a day"],
    "low": ["no rush", "whenever you get a chance", "not urgent",
            "just a question really", "sometime this week is fine"],
}

GREETINGS = ["Hi IT,", "Hello,", "Hey team,", "Good morning,", "Hi,", "Helpdesk -"]
CONTEXT = ["I'm working from home today.", "I'm in the Building B office.",
           "This started after the update last night.", "It was fine yesterday.",
           "Not sure if this is the right place to ask.", "I'm on my work laptop."]
TRIED = ["I already restarted.", "I rebooted twice.", "I tried logging out and back in.",
         "I cleared my cache and it didn't help.", "I unplugged everything and plugged it back in."]
CLOSERS = ["Thanks!", "Thank you", "thx", "Appreciate it.", "Thanks in advance."]
NAMES = ["Dana", "Marcus", "Priya", "J.", "Alex (AP)", "Sam - Marketing", "Taylor", "Chris R."]

# People describe the same problem with different words. Each phrase found in
# a ticket is swapped for a random alternative half the time.
SYNONYMS = {
    "laptop": ["computer", "PC", "machine", "notebook"],
    "can't": ["cannot", "cant", "am unable to"],
    "won't": ["will not", "wont"],
    "isn't": ["is not", "isnt"],
    "doesn't": ["does not", "doesnt"],
    "keeps": ["is constantly", "keeps on"],
    "really": ["super", "very", "extremely"],
    "stopped": ["quit"],
    "I need": ["I'd like", "requesting", "could I get"],
    "Outlook": ["outlook", "my email app", "the mail app"],
    "VPN": ["vpn", "remote access"],
    "shared drive": ["S: drive", "network share", "file share"],
    "printer": ["copier", "MFP"],
    "monitor": ["screen", "display"],
    "log in": ["login", "sign in", "get in"],
    "phone": ["cell", "mobile"],
}

PRIORITY_NOISE_RATE = 0.04  # agents don't always agree on priority
MISROUTE_RATE = 0.03        # some tickets end up in the wrong category

# impact -> urgency -> priority. Low urgency is always P4.
PRIORITY_MATRIX = {
    "site": {"high": "P1", "medium": "P2", "low": "P4"},
    "team": {"high": "P2", "medium": "P3", "low": "P4"},
    "user": {"high": "P3", "medium": "P3", "low": "P4"},
}


def add_typos(text: str, rng: random.Random, rate: float = 0.08) -> str:
    """Randomly swap, drop or double letters in some longer words."""
    words = text.split(" ")
    for i, word in enumerate(words):
        if len(word) > 3 and word.isalpha() and rng.random() < rate:
            pos = rng.randrange(1, len(word) - 1)
            kind = rng.choice(["swap", "drop", "double"])
            if kind == "swap":
                word = word[:pos] + word[pos + 1] + word[pos] + word[pos + 2:]
            elif kind == "drop":
                word = word[:pos] + word[pos + 1:]
            else:
                word = word[:pos] + word[pos] + word[pos:]
            words[i] = word
    return " ".join(words)


def paraphrase(text: str, rng: random.Random) -> str:
    """Swap some phrases for synonyms so one template yields many wordings."""
    for phrase, options in SYNONYMS.items():
        pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
        if re.search(pattern, text) and rng.random() < 0.5:
            text = re.sub(pattern, rng.choice(options), text)
    return text


def _pick_impact_urgency(kind: str, rng: random.Random) -> tuple[str, str]:
    if kind == "request":
        impact = rng.choices(["user", "team"], [85, 15])[0]
        urgency = rng.choices(["low", "medium"], [80, 20])[0]
    elif kind == "report":
        impact, urgency = "user", "medium"
    elif kind in ("active", "critical"):
        impact = rng.choices(["user", "team", "site"], [70, 20, 10])[0]
        urgency = "high"
    else:
        impact = rng.choices(["user", "team", "site"], [65, 22, 13])[0]
        urgency = rng.choices(["high", "medium", "low"], [30, 55, 15])[0]
    return impact, urgency


def _priority(category: str, kind: str, impact: str, urgency: str) -> str:
    priority = PRIORITY_MATRIX[impact][urgency]
    if category == "security_incident":
        # Security tickets never sit in the normal queue.
        if kind == "critical" or impact == "site":
            return "P1"
        return min(priority, "P2")  # "P1" < "P2" < "P3", so min() picks the higher priority
    return priority


def _sentence(text: str) -> str:
    return text[0].upper() + text[1:] + ("" if text.endswith((".", "?", "!")) else ".")


def make_ticket(category: str, rng: random.Random) -> tuple[str, str, str]:
    """Return (text, priority, template id) for one fake ticket in the given category.

    The template id names the phrase the ticket was built from. It is not a
    model feature; it lets evaluation hold out whole phrasings (see model.py).
    """
    style = rng.choices(["short", "medium", "long"], [25, 50, 25])[0]
    if style == "short":
        index = rng.randrange(len(SHORT_FORMS[category]))
        template = f"{category}:short{index}"
        text, kind = SHORT_FORMS[category][index], "incident"
        if category == "security_incident":
            kind = "report" if "phishing" in text else "active"
        impact, urgency = "user", "medium"
        if rng.random() < 0.2:
            text += rng.choice([" urgent", "!!", " asap"])
            urgency = "high"
    else:
        index = rng.randrange(len(PROBLEMS[category]))
        template = f"{category}:{index}"
        problem, kind = PROBLEMS[category][index]
        impact, urgency = _pick_impact_urgency(kind, rng)
        parts = []
        if style == "long":
            parts.append(rng.choice(GREETINGS))
            parts.append(rng.choice(CONTEXT))
        parts.append(_sentence(paraphrase(problem, rng)))
        if style == "long" and kind == "incident":
            parts.append(rng.choice(TRIED))
        if kind == "request" and impact == "team":
            parts.append(_sentence(rng.choice(REQUEST_TEAM_CUES)))
        elif impact != "user" or (kind != "request" and rng.random() < 0.3):
            parts.append(_sentence(rng.choice(IMPACT_CUES[impact])))
        if urgency == "high" or rng.random() < 0.6:
            parts.append(_sentence(rng.choice(URGENCY_CUES[urgency])))
        if style == "long":
            parts.append(rng.choice(CLOSERS))
            parts.append(rng.choice(NAMES))
        text = " ".join(parts)

    if rng.random() < 0.35:
        text = add_typos(text, rng)
    if rng.random() < 0.4:
        text = text.lower()

    priority = _priority(category, kind, impact, urgency)
    if category != "security_incident" and rng.random() < PRIORITY_NOISE_RATE:
        level = int(priority[1]) + rng.choice([-1, 1])
        priority = f"P{min(4, max(1, level))}"
    return text, priority, template


def generate(rows: int = DEFAULT_ROWS, seed: int = DEFAULT_SEED) -> list[dict]:
    rng = random.Random(seed)
    names, weights = list(CATEGORY_WEIGHTS), list(CATEGORY_WEIGHTS.values())
    tickets = []
    for i in range(rows):
        category = rng.choices(names, weights)[0]
        text, priority, template = make_ticket(category, rng)
        if category != "security_incident" and rng.random() < MISROUTE_RATE:
            category = rng.choice([c for c in names if c not in (category, "security_incident")])
        tickets.append({"ticket_id": f"TCK-{10001 + i}", "text": text, "category": category,
                        "priority": priority, "template": template})
    return tickets


def write_csv(tickets: list[dict], path: Path = DEFAULT_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(tickets)
    return path


def read_csv(path: Path = DEFAULT_PATH) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
