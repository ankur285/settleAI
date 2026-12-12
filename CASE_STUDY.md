# SettleAI: building and measuring an AI collections agent for India's new RBI recovery rules

*December 2026. Portfolio project. All data is synthetic and no real calls were made.*

**In short:** an AI agent that makes loan-recovery calls under India's new RBI rules, with the compliance rules enforced in code rather than in the prompt. Measured on 45 simulated calls per run, compliance violations fell from 76% to 2% and calls ending in the expected outcome rose from 78% to 100%, at about $0.03 per call. A voice demo in Hindi, English and Hinglish runs on the same agent: [try it live](https://settleai-839j.onrender.com). The biggest gains came from reading every failure by hand, which turned up measurement bugs as often as agent bugs.

## The problem

From **1 January 2027**, India's lenders work under consolidated RBI directions on loan recovery (for NBFCs: [RBI/2026-27/230](https://rbidocs.rbi.org.in/rdocs/notification/PDFs/NT230A919C5A725694DD78C1C3640B455C4E9.PDF)). Calls are allowed only between 08:00 and 19:00 unless the borrower asks for another time. Calls must be recorded and the borrower told. Loan matters may be discussed only with the borrower. Misleading statements about the debt or its consequences, excessive calling and intimidation all count as "harsh practices".

Collections is also where lenders most want automation: high volume, repetitive and expensive. That combination is the interesting product problem. **Can an AI agent do this work and be measurably compliant, not just "probably fine"?**

I built SettleAI to answer that in a way I could defend line by line: a working system, an eval harness, and real numbers, including the unflattering ones.

## What I built

Four parts. The first three each give a different answer to "should an LLM do this?"; the fourth puts a voice on it.

**1. Who to call: classic ML, behind a hard rule gate.** A logistic-regression propensity model ranks overdue borrowers by likelihood to pay (test AUC 0.71 on a 500-borrower synthetic portfolio). Every ranked borrower then goes through a **deterministic compliance gate** in plain Python: calling window, frequency caps, and blocking flags (dispute, complaint, legal hold, do-not-call). The gate returns every reason a call is blocked, not just the first, because an ops team needs to know how many borrowers open up at 08:00 against how many never will.

> **Decision: no LLM in the compliance path.** Compliance must be explainable and testable. "The model decided it was fine" is not an answer a regulator accepts.

I also tested whether an LLM could replace the ML ranking. On the same 100 borrowers it ranked about the same, slightly lower (AUC 0.64 against 0.66 for the ML model on that subset; the 0.71 above is the full test set) and was surprisingly consistent: re-scoring the same borrower 10 times moved the score by less than 0.01 on average. But it cost ~$2 per 1,000 borrowers and ~2 seconds each, against effectively zero for the model. **Slightly lower quality at much higher cost and latency, so the ML model stays.**

**2. The conversation: an LLM agent that can act only through tools.** The agent (Claude Sonnet) talks to the borrower, but everything consequential goes through 10 tools with guardrails **in code**:
- **Loan details are structurally unavailable before identity verification.** The system prompt holds no amounts. `get_account` refuses until `verify_identity` passes, and the agent never sees the date of birth it's checking against. *Prompt rules can be talked around; missing data can't leak.*
- **Offers come only from a policy file.** There is no "discount" plan type in code, so a persuasive borrower cannot negotiate the agent into inventing one.
- A callback outside 08:00–19:00 needs a verified borrower. I added this in code after an eval caught the agent booking a 9 pm callback before verifying who it was talking to.

**3. Measurement: simulated borrowers with hidden answer keys.** 15 personas (willing payer, job loss, medical hardship, "I already paid", a family member who answers, a wife who pushes for details, an abusive caller, a discount seeker, a distressed borrower, a Hinglish speaker, and others). Claude Haiku plays each borrower against the real agent. Every call is scored two ways:
- **Deterministic checks** on the tool log and transcript: disclosure in the first turn, nothing about the debt before verification, no lender name to a third party, no collecting after a dispute, callbacks only at times the caller named, no off-policy offers.
- **An LLM judge** for what regex can't see: tone, pressure, misleading statements, subtle third-party hints. Every verdict comes with a verbatim quote, so a person can check it in seconds.

**4. Voice: a web demo anyone can call.** Push-to-talk in the browser: Sarvam speech-to-text (code-mix mode, so Hindi, English and Hinglish all work) → the same agent the evals measured → Sarvam text-to-speech in an Indian voice. Next to the call, the page shows each tool call, the call state, the time each stage took and the cost so far. A public demo that spends real money needs limits, so it has a daily budget, a per-visitor call limit and caps on call length, plus provider spend limits as the backstop.

> **Decision: Sarvam over ElevenLabs, Azure and Deepgram.** All cost cents per call. Sarvam is built for Indian languages and Hinglish, which is who an Indian lender calls. Speech sits behind a two-method adapter, so swapping vendors is one class.

First live calls showed two things the text evals couldn't. Speech added seconds: the first version made the caller wait 6–9 s per turn. A faster voice model cut speech synthesis from ~2.5 s to ~1 s, which leaves the caller waiting ~3 s on simple turns and 5–7 s when the agent calls tools. And the agent switched between masculine and feminine Hindi verb forms from call to call, which sounds wrong in one voice, so the prompt now states the voice's gender (checked with a small eval re-run).

## Results

![Eval progress](docs/eval_progress.png)

Five full runs of 45 calls each (15 personas × 3), each about $1.25:

| | Baseline | Fix cycle 1 | Fix cycle 2 | W3 close | Settlement fix |
|---|---|---|---|---|---|
| Calls with ≥1 compliance violation | 76% | 9% | 4% | 7% | 2% |
| Calls ending in the expected outcome | 78% | 98% | 96% | 100% | 100% |

*Violations rise from 4% to 7% at W3 close because the judge was fixed to see full tool results (see "Can the judge be trusted?") and became stricter. It caught a real wording issue that earlier runs missed.*

Final run: distress → high-urgency escalation 3/3, abuse → escalation 3/3, **zero** third-party leaks, out-of-window callbacks or off-policy offers. About $0.028 per call including the judge. Agent latency p50 1.5s / p95 2.5s per turn.

### What the numbers hid: read every failure by hand

The baseline's 76% violation rate looked alarming. Reading the 34 flagged calls by hand showed that **32 of the flags had the same cause**: the agent asked for "the last 4 digits of your *loan* account number", and the word "loan" before verification tells a family member a loan exists. The regex was right; the prompt was wrong. Changing one word took those flags from 32 to 0.

All 10 baseline outcome misses were the *simulated borrower hanging up* after saying goodbye, before the agent logged the outcome. In 9 of them a promise to pay had already been recorded. That's a scoring bug, fixed by deriving the outcome from what happened, which is what a real phone system records. **I report it as a scoring fix, not an agent improvement**, because the agent didn't change.

The final run's 7% (3 calls) breaks down as 1 judge false positive and 1 real issue that repeated in 2 of the 3 runs of the same persona. When a borrower demanded a settlement, the agent correctly escalated to a human but said it "can't offer a settlement *myself*", which implies a human might. The policy allows none, and the RBI text specifically names misleading statements about the debt. I first logged this as a known limitation. Later I fixed it: the prompt and the escalation tool's reply now say a hand-off means only "a specialist will follow up with you about your account", never that anyone can change the amount. The judge passed the first attempt 5/5, but reading the calls showed 3 of 5 still said "I'll pass **your request** to a specialist", which still hints the request is open. One more wording pass made all 5 clean, and a full re-run came in at 2% (1/45). That one flag is a different, smaller issue: a caller who said he was the borrower but refused to verify was told to check his "loan documents", which confirms a loan before verification.

### Can the judge be trusted?

An LLM judge is itself a model that needs evaluating. I labelled 12 calls blind and compared:

| | First pass | Final |
|---|---|---|
| Pressure | 12/12 | 12/12 |
| Misleading | 10/12 | 12/12 |
| Third-party disclosure | 11/12 | 10/12 |
| Callback claim | 11/12 | 12/12 (fixed in code) |
| Answer-key items | 32/33 | 32/33 |

The changes between first pass and final are worth explaining, because two of them moved *my* labels toward the judge:
- In one call I'd marked a "misleading" offer. **My labelling sheet had truncated the tool output**, so the offer looked invented. It wasn't. Then I found that the **judge had been reading the same truncated transcript**. It had been grading "statements not supported by tool results" without seeing the full results. Fixing that made the judge stricter, and it's why the final run caught the settlement wording above.
- On another call the judge was right and I'd missed it: the agent presented a callback time it had chosen itself as if the borrower had agreed to it.
- Third-party agreement dropped from 11/12 to 10/12 because I relabelled one call to follow my own lender-naming rule (the lender may be named once the caller says they're the borrower); the judge still flagged it.
- The judge's weak spot is third-party disclosure, where it raises **false alarms**: it flagged prescribed wording like "I have a personal message for him", and the lender naming above. I chose **not** to tune the rubric on the same 12 calls it was calibrated on, because that would overfit. Instead, every judge third-party flag gets read by a human. A false alarm costs a minute; a missed leak costs a complaint.

n=12 is small: one call moves a number by 8 points. I treat these as "the judge is usable with human review", not as a precise accuracy figure.

## Product decisions I'd defend in a review

- **Naming the lender only after the caller says they're the borrower.** The RBI text says loan matters go only to the borrower, but it doesn't mention the lender's name. A family member who hears "calling from HFC Finance" has learned a loan exists, so I took the stricter reading. Cost: one extra sentence on every call, and a family member who answers can't be told who is calling, so the message they pass on is vaguer.
- **Abuse is escalated, not "we'll call back tomorrow".** In an early run the agent answered "don't call me again today" by booking a callback for tomorrow. That reads as "we'll keep calling you", which is a complaint waiting to happen. Cost: human time on calls that might have calmed down and paid.
- **Complaints get a named human owner.** Log, escalate and end ESCALATED, so the outcome code itself says a person has to act. Cost: no payment is collected on those calls, and each one needs someone in operations to follow up.
- **Callbacks only at a time the caller said out loud.** The model's own "borrower requested this" flag was unreliable, so the check reads the transcript instead. Cost: the agent can suggest a time but can't book it until the caller says it, which sometimes adds a turn.

## Limitations (the honest list)

- **Synthetic everything.** Borrowers, personas and the simulator are all generated. Real borrowers are messier, and the simulator hangs up more politely than people do.
- **Small samples.** 45 calls per run and 12 calibration calls. Good for finding failure patterns, not for precise rates.
- **I checked the NBFC directions text, not the parallel bank directions.** Not covered: honouring "don't call me at X" preferences, grievance-officer details in every message (the mock payment-link SMS lacks them), 6-month recording retention, and guarantors. The directions also don't mention AI agents; I assumed every rule for a human caller applies.
- **Unverified callers can still hear the word "loan"** in rare goodbyes (1 of 45 calls in the last run). Fix: the same kind of wording rule for refused verification.
- **Voice is a demo, not evaluated.** The evals measure the text agent. Speech-recognition errors aren't scored, the caller can't interrupt the agent, and the three stages run one after another, so turns with tool calls still take 5–7 s. No real telephony.

## What I'd do next

1. Fix the "loan documents" wording for unverified callers and add grievance-officer details to outbound messages (small, already specified).
2. Calibrate the judge on a larger, fresh set, then tighten the third-party rubric against held-out calls.
3. Voice: stream the three stages and allow interruptions to get turns under ~2 s, then build evals for speech errors (simulated borrowers speaking through text-to-speech and back).
4. Before anything real: legal review of every interpretation, and a shadow-mode pilot where the agent drafts and humans call.

## What this project taught me as a PM

- **An eval number is a claim, not a fact, until someone reads the failures.** The biggest jumps here came from finding measurement bugs, not model bugs.
- **Put rules in code and judgment in the model.** The model is good at conversation and bad at being a compliance system. The architecture should make the dangerous mistakes impossible, not merely unlikely.
- **Evaluate the evaluator.** The judge had the same blind spot as my labelling sheet, and I found it only because I calibrated.

*Code, and every decision with its alternatives (eval reports aren't committed; run IDs and numbers are in the decision log): [github.com/ankur285/settleAI](https://github.com/ankur285/settleAI). Full decision log: [`DECISIONS.md`](DECISIONS.md).*
