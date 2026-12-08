# Design

A cheap-model call (the sorter) puts every thread into a lane. For technical threads, a keyword search and a second cheap call find the doc sections that might answer it. The smart model writes the answer and has to quote the docs. My code checks the quote is really in the docs. Contested threads get a summary from the cheap model. Anything that fails a check abstains.

"My tests" below means threads I had written and labelled myself, since only 15 came with labels: 40 built to be hard and 24 held back until the design was fixed. They are my reading of the rules, not yours.

## Intent taxonomy and action mapping

I sort by one question: what does the asker need, and who can supply it?

| lane | who supplies it | action |
|---|---|---|
| Technical | the docs, or nobody here | `answer` or `abstain` |
| Needs a person | someone at the company | `escalate_human` |
| Resolved | the thread itself, confirmed by the asker | `close_resolved` |
| Contested | an engineer, since nobody agrees on the cause | `escalate_contested` |
| Unsure | unknown | `abstain` |

- I sort by need and not by topic because topic misleads. One batch thread is about interrupt behaviour, but what the asker wants is a commitment from someone senior before they leave. That goes to a person.
- The sorter doesn't pick between answer and abstain because it can't see the docs. The answering step decides that.
- Each lane leads to a different action. Splitting "needs a person" into sales, legal and hiring wouldn't change what the system does. Merging contested into it would lose the summary. I didn't collapse any of the five actions.

## Calibration and abstention

One wrong answer costs three right ones, so the system should only act when it is about 75% sure. I didn't use a confidence number: 15 labelled threads isn't enough to tune one, and models say they are more sure than they are. Instead the model proposes and my code checks what it can. If a check fails, a call fails, or the output can't be read, the thread abstains.

| action | what has to be true |
|---|---|
| `answer` | the model says the docs solve the main problem, and at least one quote is in the docs word for word |
| `close_resolved` | a question, a reply and a confirmation, with the original asker posting last |
| `escalate_contested` | 2+ people posted, and the summary names at least two of them |
| `escalate_human` | no code check is possible, so a second call asks whether docs or only a person would close the thread. If it says docs, the thread is treated as technical |

- The brief doesn't say where answer ends and abstain begins, so I worked it out from the 15 labelled threads. Three have a side question the docs can't answer and are still labelled answer (t02, t08, t13), so you label by the main problem. The one abstain (t12) is about a subject the docs never mention. I checked that with code: the words in t12 that appear nowhere in the docs are its subject, authorization. The same check on the 45 picked out MySQL, OpenTelemetry and middleware, the three threads the system abstained on.
- So: answer when the docs solve the main problem, say so when a side question isn't covered, abstain when the main subject is missing. This rests on one labelled abstain, which is thin.
- What protects the -3 on answers is mostly the model being told to say "not covered". In my tests it refused 16 of 17 threads it should not answer. The quote check is a backstop and never caught a wrong answer in my tests.

## Batch strategy and cost

Final run on the 45: **$0.105 of $0.15**, 85 seconds.

| step | model | calls | cost |
|---|---|---|---|
| sort, 10 threads per call | cheap | 5 | $0.005 |
| second check on "needs a person" | cheap | 1 | $0.001 |
| summaries, 1 per call | cheap | 4 | $0.004 |
| pick doc sections, 8 per call | cheap | 5 | $0.005 |
| answers, 4 per call | smart | 9 | $0.090 |

- The smart model only writes answers, because that is where the points and the -3 risk are. On 24 answerable threads in my tests the cheap model got 9 to 15 right and the smart model got 21, at four threads per call.
- Keyword search alone found the right doc section for 18 of 24 threads. A cheap call that picks sections from a list of headings got it to 22, because users often don't use the docs' words.
- The plan is worked out from the number of threads, with a hard stop at $0.15 and 15% held back since failed calls are charged. At 100 threads the money runs out first: about 54 of 78 technical threads get a smart call and the rest abstain.
- I skipped clustering duplicates. At this size it saves a call or two, and threads that look alike can need different answers.

## Observability

One JSON line per thread, plus one line at the start and end of the run.

| field | question it answers |
|---|---|
| `lane_model`, `need`, `human_confirm` | what did the sorter say, and did the second check agree? |
| `lane`, `lane_note` | where did it end up, and did code overrule the model? |
| `retrieved`, `absent_words` | was the right doc text found, and is the subject in the docs at all? |
| `draft`, `quote_checks`, `raw_outputs` | what did the model claim, and which quotes were real? |
| `action`, `rule` | what did we do, and which rule decided it? |
| `calls`, `cost_share_usd` | where did the money go, and which threads shared a call? |

I used it for real. One dev thread (t07) abstained, and the log showed the search step had pulled the wrong doc sections. I didn't have to rerun anything.

## Improvement loop

1. **Second look at "not covered" threads.** About 1 in 12 answerable threads abstains because search missed the section. The log marks them with `rule: not_covered`. I would spend the unused budget ($0.045 on the final run) re-asking those with more doc text and expect a thread or two back per batch. It is wrong if it starts answering threads whose subject really isn't in the docs.
2. **A second sorting pass.** I tested it: about 40% fewer wrong lanes, but 5 threads per 100 held back, a net gain of about one point per 100. I left it out and would add it if people start overturning escalations. It is wrong if the threads it holds back were mostly right.

## Predicted held-out score

**+13 on 45 threads (+0.29 per thread).**

- Answers: in my tests an answer had every fact I listed 82 to 88% of the time. At 85%, the 32 answers in the final run are about 27 right and 5 wrong: +12.
- Escalations to a person and closes: 6 threads, graded on the action alone: about +5.
- Summaries: I assume half of the four pass, so 2 right and 2 wrong: -4. The 3 abstains score 0.
- The main risk is the summaries. Mine usually miss one small detail out of about five. If that fails a summary, the total drops to about +5. If content is graded on the main fact, it could reach +28.
- There were no wrong actions on the 15 dev threads, which I tuned on, or on the 24 I held back.

## Assumptions

- Abstain always scores 0, even when the label is abstain.
- I didn't know the size of the hidden set, so I treated $0.15 as a hard cap at any size and made the plan scale.
- The brief doesn't say how many facts an answer needs or how they are matched. I tested against my own strict rule. Yours may be stricter or looser.
- A thread is resolved only if the original asker confirms last. A contested thread that the docs partly explain is still escalated.
- The starter client sent `temperature` to the smart model, which rejects it, so every smart call failed three times. I fixed that in `llm_client.py` and assume you run my copy.
- To check with a support lead: how strict the fact check really is, and whether a wrong escalation costs more than an abstain in practice.

## How I worked

- I made the design decisions and used Claude Code to research, build and test them. Sonnet agents built the modules from one spec, and a separate agent reviewed the code.
- Where I overrode it: it first recommended abstaining unless every part of a question had a quote. I pushed back, we checked the dev labels, and they showed the opposite. It also reported zero sorting errors from a test it had designed after seeing the results. I had it rerun with the rule fixed first, and the result didn't hold.
- Hooks check every edit for errors, and the full test suite has to pass before any turn ends.
