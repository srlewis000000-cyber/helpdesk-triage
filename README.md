# helpdesk-triage

[![CI](https://github.com/srlewis000000-cyber/helpdesk-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/srlewis000000-cyber/helpdesk-triage/actions/workflows/ci.yml)

A small machine-learning app that routes IT help-desk tickets. You give it the
text of a ticket and it tells you:

- the **category** (password/account, network/VPN, hardware, software install, email, printer, security incident)
- the **queue** that should get it (Identity & Access, Network Ops, Desktop Support, Messaging, Security Operations)
- a **priority** from P1 to P4, with the reason
- how **confident** the model is, and the **words** that drove the decision

Low-confidence tickets are flagged so a person checks them before they get assigned.

The category comes from a scikit-learn model (TF-IDF + logistic regression).
The priority comes from rules, on purpose (see [How it works](#how-it-works)).
All of the training data is synthetic.

## Demo

Web page (`python -m triage serve`):

![Web page routing a VPN outage ticket to Network Ops as P1](docs/screenshot.png)

Command line:

```text
$ python -m triage predict "my vpn keeps disconnecting"
Ticket:     my vpn keeps disconnecting
Category:   network_vpn  ->  queue: Network Ops
Confidence: 0.98
Priority:   P3  (no impact or urgency words, so one user / normal urgency)
Top words:  vpn (+2.95), disconnecting (+1.33), keeps (+1.15)

$ python -m triage predict all my files have a weird extension and theres a ransom note
Ticket:     all my files have a weird extension and theres a ransom note
Category:   security_incident  ->  queue: Security Operations
Confidence: 0.97
Priority:   P1  (possible ransomware ("ransom"))
Top words:  weird (+1.12), ransom (+0.90), note (+0.90), extension (+0.90), files (+0.86)

$ python -m triage predict "hey can someone look at this thing"
Ticket:     hey can someone look at this thing
Category:   email  ->  queue: Messaging
Confidence: 0.26  (low, send to a human for review)
Priority:   P3  (no impact or urgency words, so one user / normal urgency)
Top words:  thing (+1.08)
```

The last one is a good example of why the review flag exists. The ticket says
nothing useful, so the model guesses and says so.

There is also a JSON endpoint:

```text
$ curl -s -X POST -H "Content-Type: application/json" \
    -d '{"ticket": "my vpn keeps disconnecting"}' http://127.0.0.1:5000/api/triage
{"category":"network_vpn","category_name":"Network / VPN","confidence":0.98,"needs_review":false,"priority":"P3","priority_reasons":["no impact or urgency words, so one user / normal urgency"],"queue":"Network Ops","top_terms":[["vpn",2.948],["disconnecting",1.327],["keeps",1.15]]}
```

## Results

From `python -m triage train` on the 1,000-ticket dataset (also saved to `reports/metrics.md`):

| Metric | Value |
|---|---|
| Category accuracy, random 80/20 split | 0.985 |
| Macro F1, same split | 0.984 |
| Majority-class baseline | 0.220 |
| Accuracy on unseen phrasings (grouped 5-fold CV) | 0.720 +/- 0.064 |
| Priority rules accuracy (test split) | 0.905 |

| Category | Precision | Recall | F1 | Test tickets |
|---|---|---|---|---|
| account_access | 1.00 | 1.00 | 1.00 | 44 |
| email | 0.94 | 1.00 | 0.97 | 29 |
| hardware | 1.00 | 0.92 | 0.96 | 26 |
| network_vpn | 1.00 | 0.97 | 0.99 | 36 |
| printer | 0.96 | 1.00 | 0.98 | 22 |
| security_incident | 1.00 | 1.00 | 1.00 | 13 |
| software_install | 1.00 | 1.00 | 1.00 | 30 |

How to read this:

- **98.5% is too good to be true, and I know why.** The generator builds tickets
  from a fixed set of problem templates, so near-copies of the same sentence end
  up in both train and test. The model is partly memorizing.
- **72% is the more honest number.** For that score I hold out whole templates
  (`StratifiedGroupKFold`), so the test tickets describe problems in words the
  model never saw during training. That is closer to what new, real tickets would look like.
- **All 3 errors on the random split were label noise.** The generator mislabels
  about 2% of tickets on purpose, because real ticket history has misrouted tickets.
  In all 3 cases the model was right and the label was wrong.
- The training command also prints a confusion matrix.

## How it works

```
ticket text
   |
   +--> TF-IDF (single words, English stop words removed)
   |       --> LogisticRegression --> category + confidence + top words
   |                                       |
   +--> priority rules (regex) <-----------+  (security tickets get a floor)
           --> impact x urgency matrix --> P1..P4 + reasons
```

**Dataset (`triage/generate.py`).** 1,000 fake tickets built from phrase banks with a
seeded `random.Random`, so the same seed always gives the same CSV. Tickets come in
three styles: short ("vpn down"), medium, and long (greeting, context, what I tried,
sign-off). About a third get random typos, 40% are all lowercase, and some phrases get
synonyms (laptop/PC/notebook, can't/cannot/unable to). Password tickets are the most
common and security incidents are the rarest, like a real queue.

Each ticket gets a hidden impact (one user, a team, a whole site) and urgency
(high, medium, low), and the text includes hints for both. The priority label comes
from this matrix, with 4% of labels nudged by one level because agents don't always agree:

| Impact \ Urgency | High | Medium | Low |
|---|---|---|---|
| Whole site | P1 | P2 | P4 |
| Team | P2 | P3 | P4 |
| One user | P3 | P3 | P4 |

Security incidents are never below P2, and ransomware is always P1.

**Category model (`triage/model.py`).** TF-IDF on single words feeds a multinomial
logistic regression with `class_weight="balanced"` so the small security class isn't
drowned out. I picked logistic regression over LinearSVC because it gives
probabilities, which I use as the confidence score. Each word has one weight per
class, so "top words" is just `tfidf value * class weight` for the words in the
ticket, sorted. Below 0.5 confidence the ticket is flagged for review.

**Priority rules (`triage/priority.py`).** Regex patterns look for impact words
("entire office", "everyone", "3 of us", "whole team") and urgency words ("can't work",
"is down", "deadline", "not urgent", "no rush"), then the matrix above picks the
priority. I used rules instead of a second model because priority is the part that
pages someone at 2am. Rules are easy to read, test and argue about, and every
priority comes with the phrase that caused it.

**Web app (`triage/web.py`).** Flask with one page and one JSON endpoint. Ticket text
is limited to 2,000 characters, request bodies to 64 KB, and Jinja auto-escaping
handles HTML in tickets (there is a test that posts a `<script>` tag). The dev server
binds to 127.0.0.1 with debug off.

## Install and run

Needs Python 3.11+ (tested on 3.14).

```bash
git clone https://github.com/srlewis000000-cyber/helpdesk-triage.git
cd helpdesk-triage
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m triage generate          # rebuild data/tickets.csv (already committed)
python -m triage train             # train, print metrics, save models/triage.joblib
python -m triage predict "outlook keeps asking for my password"
python -m triage predict --json "printer on 2nd floor is jammed"
python -m triage serve             # http://127.0.0.1:5000
```

If there is no saved model yet, `predict` and `serve` train one first (takes about a second).

## Project layout

```
triage/
  generate.py     synthetic dataset generator (phrase banks, typos, label noise)
  model.py        train/evaluate, Triager class (predict, explain, save, load)
  priority.py     impact/urgency rules -> P1-P4
  labels.py       category names, queues, priority meanings
  web.py          Flask app (form + JSON API)
  __main__.py     CLI: generate, train, predict, serve
  templates/index.html
tests/            pytest: generator, model, priority rules, web routes
data/tickets.csv  1,000 synthetic tickets
reports/metrics.md  latest metrics table
```

## Tests and CI

```bash
pytest -v
```

39 tests cover:

- **Generator:** same seed gives the same data, and the committed CSV matches the generator exactly.
- **Model:** it beats the majority baseline by a wide margin, the unseen-phrasing score
  stays below the random-split score (if that ever flips, something is leaking),
  obvious tickets land in the right place, gibberish is flagged, and save/load round-trips.
- **Priority:** every cell of the matrix that matters, the security floor, ransomware,
  and "not urgent" not being read as "urgent" (a bug I actually had).
- **Web:** the page returns 200, the form shows the routing, empty input is a 400,
  HTML is escaped, and the JSON API works and rejects bad input.

GitHub Actions (`.github/workflows/ci.yml`) runs the tests and a CLI smoke test on every push.

## Limitations

- **The data is synthetic.** It comes from a fixed set of phrase banks, so the model learned one way of
  describing problems. Real tickets are messier: screenshots, forwarded email chains,
  several problems in one ticket, other languages.
- **Generator and rules were written by the same person.** The 90% priority accuracy is
  optimistic for that reason. The rules know the kinds of phrases the generator uses,
  even though they don't copy them.
- **The model picks up template quirks.** "keeps" pushes toward VPN and "floor" toward
  printer only because of how my templates are worded. You can see this in the top words,
  which is one reason I wanted them shown.
- **Confidence is not calibrated.** It is the raw logistic regression probability. Long
  tickets with lots of filler words get lower confidence even when the answer is obvious.
- **Single label only.** "I can't print over the VPN" is really two categories.
- **Loading the model uses pickle** (through joblib). Only load model files you created yourself.

## What I learned

- A high accuracy number can be a warning sign. My first random split gave 99%, and it took a
  grouped split to see that the model was partly memorizing templates.
- How to build a held-out set that actually tests generalization (`StratifiedGroupKFold`).
- Why baselines matter. 22% is what you get by always guessing "password", so 72% on unseen
  phrasings is real signal, not luck.
- How logistic regression explains itself: per-class word weights times TF-IDF values.
- Small regex details matter. `\burgent\b` also matches "not urgent", so "not urgent" tickets
  were being bumped up. I fixed it with a lookbehind and added a test so it stays fixed.
- Keeping ML for the fuzzy part (category) and rules for the high-stakes part (priority).
- Writing a Flask app that can be tested without a running server (app factory + test client).

## Roadmap

- Evaluate on a small set of hand-written or anonymized real tickets, not from my generator.
- Try character n-grams for typos. In a quick test they scored better on unseen phrasings
  but made the "top words" explanation hard to read.
- Calibrate confidence (`CalibratedClassifierCV`) and tune the review threshold.
- Multi-label categories for tickets that mention two problems.
- Log reviewer corrections and retrain on them.
- Dockerfile and a production WSGI server (gunicorn/waitress) for the web app.

## How it was built

Built with help from AI coding tools.

## License

MIT. See [LICENSE](LICENSE).
