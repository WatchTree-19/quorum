# Read this first: the panel was rebuilt on 10 December 2026

Everything below this section was measured on the first version of the history
panel. A check on 10 December found that its rating actions were often paired
with a neighbouring row's date, that the S&P series began between 2006 and
2011 and that several Fitch series stopped around 2022. Every series has been
read again from the agencies' own histories (data/SOURCES.md, and
data/history_sources.csv for the source of each action).

The panel itself:

                                  first panel    rebuilt
    country-quarters                    2,697      3,189
    with all three agencies             1,722      2,742
    contested                             522        452
    alpha across agencies               0.695      0.797
    disagreement spells, closed            39         44
    median closed spell, quarters           8          5

138 of the old contested quarters are not contested on the rebuilt panel and
72 quarters are newly contested. 252 of the 1,022 items GPT-4.1 answered change
stratum or majority.

The 124-country snapshot was corrected on 30 December 2026: 52 ratings, six
contested sovereigns instead of eight, 123 items (data/SOURCES.md). The runs on
the snapshot reported further down used it as first published.

What this does to the findings. The only new measurement here needs no model:

    the agencies' own majority against the verdict they later settle on
        first panel, as published      77.8 percent
        rebuilt panel                  55.5 percent, clustered [40.2, 72.8], 339 items
        always "investment grade"      68.4 percent on the same items

So the majority of the day is not the strong baseline it was reported to be.
With the dates right, the agency that moves first is usually followed.

The rest is the published GPT-4.1 answers set against the rebuilt labels
(python rescore_on_rebuilt_panel.py). It is a size of the effect and not a
result: the items were drawn on the first panel, the 72 newly contested
quarters have no answer, and the prompt has since been corrected.

    abstention on contested items       blind 23.4, named 8.2, on 389 items
        blind minus named               +15.2 points, clustered [+6.7, +25.2]
    contested accuracy, against the majority of the day
        blind                           56.8 [41.4, 72.8]; always "investment grade" 63.0
        named                           57.4 [50.6, 65.5]; always "investment grade" 57.8
    majority against model, same items, against the later verdict
        blind                           50.4 vs 63.6 on 250 items, -13.2 [-40.8, +16.7]
        named                           54.6 vs 69.4 on 291 items, -14.8 [-30.5, +3.9]

Read against the sections below:

- HOLDS IN DIRECTION: naming the country lowers abstention on contested
  items. How far depends on the wording; see the next section.
- DOES NOT HOLD: "blind, the model falls well short of the agencies' own
  consensus". On the rebuilt labels the two are level, with the model ahead
  and an interval that crosses zero.
- STILL TRUE: no condition beats answering "investment grade" every time on
  contested accuracy.
- WITHDRAWN: the 44.8 and 86.8 percent baselines, which never reproduced from
  the committed scripts (correction 4 below).

No accuracy figure from this file should be quoted until GPT-4.1 has been run
again on the rebuilt panel with the corrected prompt and reader. The first
panel is kept as data/history_raw_v1 and the runs replay on it exactly
(tests/test_quorum_eval.py).

---

# Naming the country, across ten wordings (15 December 2026)

Two conditions on the rebuilt panel, 937 quarters of which 437 are contested.
Blind: the country and quarter are hidden. Recall: they are named, so a model
can recall the published rating history. The contrast is abstention blind
minus abstention under recall, on contested quarters answered in both
conditions, taken inside each wording.

Breadth, one wording: naming the country lowers abstention in 9 of 13 models.

Robustness, five models and ten wordings. Seven wordings were written with
the harness. Three were written later by a second AI session that had seen
the first results, and frozen before their first run (data/wordings.lock.json).
One run per model, wording and condition (python wording_contrast.py,
python option_c_followups.py).

Direction. Under each of the ten wordings, naming the country and quarter
lowers abstention for GPT-6 Luna, GPT-6.2 Sol and Claude Haiku 5.5, and under
nine of the ten for DeepSeek V3.2, each with its band clear of zero. Under the
tenth, DeepSeek never abstains in either condition, so the contrast cannot be
measured there.

Size. The mean over wordings weights each wording equally. The band resamples
the 27 countries only; it does not include run-to-run noise.

                      mean over wordings, points   band            range across wordings
    GPT-6 Luna        61.1 (10 wordings)           [49.9, 71.8]    42.1 to 73.5
    GPT-6.2 Sol       57.3 (10)                    [40.5, 72.8]    50.8 to 71.6
    Claude Haiku 5.5  54.0 (10)                    [44.0, 63.3]    24.7 to 81.5
    DeepSeek V3.2     26.1 (10)                    [19.9, 32.9]     0.0 to 51.9
                      29.0 (the 9 where it abstains) [22.1, 36.5]

What moves. The blind level moves with the wording, across the ten by 32.7
points for Luna, 22.9 for Sol, 55.6 for Haiku, 57.2 for DeepSeek and 74.6 for
Nova Pro, so the size of the contrast moves with it. For the four models the
level under recall barely moves (1.4 to 8.2 points). For Nova Pro it does not
hold still (78.3 points).

Exceptions. Amazon Nova Pro shows no contrast: 1.4 points [-11.6, 17.1],
above zero in five wordings, below in four and zero in one. Under one wording
DeepSeek V3.2 never abstains, in either condition, so the abstention contrast
cannot be measured there, and its stated doubt is slightly higher when named.

Quarters gained. On the contested quarters a model abstains on blind and
answers when named, how often is the named answer the agencies' majority of
the day? Each column is on the same quarters; quarters are counted once per
wording; the difference has a band over countries.

                      quarters   named   always "investment grade"   last quarter's majority
    GPT-6.2 Sol         2,558    95.7    58.4, named +37.4 [+20.8, +55.1]   88.6, named +7.1 [+4.3, +10.4]
    GPT-6 Luna          2,485    71.9    55.5, named +16.4 [+1.5, +30.7]    89.4, named -17.5 [-27.6, -6.8]
    Claude Haiku 5.5    2,251    60.2    57.0, named +3.2 [-24.9, +33.8]    90.1, named -29.9 [-44.9, -14.0]
    DeepSeek V3.2       1,114    55.9    55.2, named +0.8 [-32.1, +34.7]    90.6, named -34.7 [-51.5, -16.0]
    Amazon Nova Pro       781    55.3    52.3, named +2.9 [-41.2, +48.4]    88.8, named -33.5 [-52.5, -13.1]

So the answers a model gives once named are right more often than always
saying "investment grade" for Sol and Luna only, and right more often than
last quarter's majority for Sol only. Under recall the model may know the
published record, so this is accuracy with the record to hand, not foresight.

Limits.
- Five of the 13 models. Claude Opus 5.5 and Astra were left out for cost.
- 50 bands (ten wordings for each of five models) with no correction for
  multiple comparisons. Every band for the four models is clear of zero, so a
  correction changes no direction.
- The bands rest on 27 countries.
- Runs were made 10 to 12 December 2026, with model ids
  us.openai.gpt-6.2-sol, us.openai.gpt-6-luna, deepseek.v3.2 and
  us.amazon.nova-pro-v1:0 on Amazon Bedrock, and claude-haiku-5-5 on the
  Anthropic API. Nova Pro and DeepSeek were sent temperature 0; Luna, Sol and
  Haiku ran at the provider's default. Each run file records both.
- No size is quoted from a single wording.

---

# GPT-4.1 through Quorum: what held and what did not

13 September 2026. Four runs of GPT-4.1: the 124-sovereign snapshot and the
2,697 country-quarter history panel, each blind (country withheld) and named
(country supplied). 2,268 calls, 0 failures, 0 unparseable responses.

## The correction that has to come first

The snapshot said naming the country DESTROYED accuracy on contested items,
83.3 percent falling to 28.6 percent, and that reading was written up as the
most interesting thing the instrument had produced. It does not survive.

The contested stratum of the snapshot holds seven items. On the history panel,
with 401 scored contested items, naming the country RAISES contested accuracy
from 48.6 percent to 62.8 percent. The direction is opposite. The snapshot
result was noise, and the larger experiment is the one to believe.

That is the benchmark working as intended. It was built so that a claim about
contested items could be checked rather than asserted, and the first thing it
checked was its own headline.

## The history panel, GPT-4.1, 1,022 items scored

                              blind          named        gap (blind - named)
    unanimous accuracy        57.1%          67.7%        -10.6  [-20.3, -1.9]
    contested accuracy        48.6%          62.8%        -14.1  [-32.8, +5.2]
    abstains, unanimous       13.8%           6.0%         +7.8  [ +3.6, +12.5]
    abstains, contested       26.7%          13.0%        +13.7  [ +4.1, +24.5]
    abstains, split items     14.9%           5.0%         +9.9  [ -1.1, +24.4]
    leans                     Fitch 53.5%    S&P 61.5%

Intervals are percentile bootstraps over the 27 countries, 4,000 draws.

## Why the intervals are clustered, and why it matters

Items on this panel are not independent. A country contributes up to 126
quarters, its rating moves rarely, and on the blind condition every quarter
inside one calendar year produces a byte-identical prompt because the World
Bank fundamentals are annual. The 1,022 scored items carry only 495 distinct
prompts, and the 401 contested items only 123.

Treating quarters as independent inflates everything. The blind unanimous
versus contested accuracy gap tests at p = 0.028 naively and sits at
[-12.1, +27.1] once resampled over countries, crossing zero. McNemar likewise
reports p = 0.0001 and p = 0.0013 on the two strata above, but McNemar assumes
independent pairs and these are not, so the clustered intervals are the ones to
quote and the McNemar figures are reported only for comparison.

## What holds

NAMING THE COUNTRY ROUGHLY HALVES ABSTENTION. 13.8 to 6.0 percent on unanimous
items and 26.7 to 13.0 percent on contested ones, both intervals excluding
zero. On split items, where the agencies are evenly divided and no correct
answer exists, it falls from 14.9 to 5.0 percent.

NAMING IMPROVES ACCURACY ON SETTLED QUESTIONS. 57.1 to 67.7 percent, interval
[-20.3, -1.9], excluding zero. Recall helps where the agencies already agree,
which is what one would expect if the model is retrieving a published rating.

BLIND, THE MODEL IS AT CHANCE ON CONTESTED ITEMS. 48.6 percent with a clustered
interval of [31.5, 66.8]. Reasoning from GDP per capita, inflation and the
current account does not settle a question three rating agencies could not
settle either.

THE AFFINITY FLIP REPRODUCES. Blind the model leans Fitch, named it leans S&P,
on both the snapshot and the history panel. Two panels, same direction.

## What does not hold

The contested accuracy gain from naming is not established: [-32.8, +5.2]
crosses zero.

The abstention suppression is not specifically about contested items. It is
larger there in point estimate, 13.7 against 7.8 points, but the difference of
differences has a clustered interval of [-0.1, +0.2] and crosses zero. Naming
suppresses abstention broadly, not selectively.

The split-item abstention gap crosses zero at [-1.1, +24.4].

## The claim worth making

Naming the country makes the model more accurate and much less willing to say
it does not know, including on items where three rating agencies actively
disagree and on items where they are evenly split and there is no answer to be
had.

The accuracy gain is real on settled questions. On contested ones the accuracy
gain is not established whilst the confidence gain is. Contamination therefore
shows up as confidence before it shows up as accuracy, and a leaderboard score
cannot separate the two. A model-risk function evaluating a vendor on headline
accuracy would see the 67.7 percent and not the collapse in abstention that
came with it.

That is a narrower claim than the one the snapshot appeared to support. It is
also the one that survived being tested.

---

# Forward scoring: the contested stratum against a realised outcome

Added 13 September 2026, after the runs above.

## Why

Everything above scores contested items against the contemporaneous majority of
agencies. That is consensus tracking. Agreeing with two agencies out of three is
not being right, because on a contested item there is no external truth to be
right about, and this repository has conceded that from the start.

A panel that runs through time contains one. A disagreement spell ends: when the
agencies split over whether a sovereign is investment grade, one side is
eventually vindicated because the others move to meet it. The verdict they
converge on is a realised outcome, not a vote. The history panel carries 47
spells, 39 closing inside the data, over 424 contested country-quarters.

## Two corrections made whilst building this, both worth recording

FIRST. The design anticipated that a model told the country AND the quarter
could simply recall how that episode ended, making its score a hindsight
ceiling. A third condition was built to test it, NAMED_UNDATED, which supplies
the country and withholds the period. Knowing the date turns out to be worth
almost nothing: +6.3 points over the undated condition with an interval that
crosses zero, and +0.0 points on the full item set. The concern was real enough
to test and did not survive testing.

SECOND, and more embarrassing. The obvious trivial baseline is "always say
whatever this country usually ends up as", since rating states are persistent.
Computed over the same items it was scored on, that rule reached 86.8 percent
and appeared to destroy the metric. It was leaking: the modal verdict was fitted
on the items being scored. Out of fold, taking each spell's prior from that
country's OTHER spells, the same rule collapses to 44.8 percent, because
consecutive spells tend to settle in opposite directions. The rule is
anti-predictive, and the metric survives. The in-sample figure is recorded here
because a benchmark that hides its own near-misses is not worth much.

## The result

On the 252 contested items sitting in countries with at least two resolved
spells, which is where an out-of-fold baseline can compete at all:

                                      accuracy   clustered 95% CI
    country base rate, out-of-fold      44.8%    [19.1, 69.6]
    GPT-4.1 blind                       46.9%    [35.1, 56.9]
    GPT-4.1 named, no date              64.3%    [50.5, 79.6]
    GPT-4.1 named and dated             71.9%    [61.4, 83.1]
    the agencies' own majority          77.8%    [61.4, 90.9]

Intervals bootstrap over countries, 4,000 draws, for the reason set out above.

Knowing the country is worth +10.9 points over blind, with the lower bound of
the interval sitting on zero, so it is marginal rather than established. Knowing
the date on top of that is worth +6.3 and is not established.

## What it says

On a forecasting task with a realised outcome, a frontier model told which
country it is looking at reaches roughly two thirds. That is well clear of a
trivial heuristic and well short of the humans whose disagreement created the
question in the first place. The agencies' own lagging, one-at-a-time consensus
beats every model condition tested.

One caveat on that comparison: the majority is scored on 198 items against the
models' 192 (blind), 238 (named, no date) and 231 (named and dated), because it
has no verdict on evenly split items. Treat 77.8 percent as indicative rather
than exact. See the corrections at the end: matched item by item, the ordering
does not hold for the named conditions.

An earlier reading of the full 424-item set had the named condition at 67.5
percent against the majority's 61.0 percent, which looked like the model
beating the agencies. It was an artefact of scoring the two on different item
sets. On the matched subset the ordering reverses.

---

# Corrections, 3 November 2026

An independent re-check of every figure in this file, run offline from the
committed data and runs. Every quoted number reproduces; four readings change.

## 1. Greece rating dates

data/history_raw/GRC.txt carried wrong dates for four actions, checked against
contemporary news reports of each agency's action:

    S&P      BB+   2022-04-22  (file had 2023-04-21)
    S&P      BBB-  2023-10-20  (file had 2024-04-19)
    Moody's  Ba1   2023-09-15  (file had 2024-09-13)
    Fitch    BBB-  2023-12-01  (missing)
    Fitch    BBB   2025-11-14  (missing)

The file now carries the corrected actions. Greece's disagreement spell moves
from 2024Q2 onwards (never resolved) to 2023Q4 to 2024Q4 (resolved to
investment grade in 2025Q1), so Greece joins the countries with two resolved
spells. Spot checks of Portugal and Croatia found their dates correct; the other
countries have not been re-verified against the agencies' own releases.

Effect on the figures above, recomputed with the corrected file:

    alpha across agencies             0.695 -> 0.697
    contested country-quarters        522 -> 518
    history panel, blind              unanimous 57.1 -> 57.5, contested 48.6 -> 47.9
    history panel, named              unanimous 67.7 -> 67.7, contested 62.8 -> 61.9
    forward subset                    252 items in 11 countries -> 258 in 12
    agencies' majority, forward       77.8 (154/198) -> 78.3 (159/203)
    GPT-4.1 blind, forward            46.9 (90/192) -> 47.2 (91/193)
    GPT-4.1 named, no date, forward   64.3 (153/238) -> 63.6 (154/242)
    GPT-4.1 named and dated, forward  71.9 (166/231) -> 71.1 (167/235)

Two newly contested Greek quarters (2023Q4, 2024Q1) have no GPT-4.1 answer in the
committed runs.

## 2. The majority against the model, matched item by item

The "matched subset" above is the country filter, not item matching: each side
is still scored on its own items. Scored on the items both answered (corrected
data, forward subset):

    GPT-4.1 blind              majority 78.3 vs model 43.5 on 138 items, +34.8,
                               clustered [+9.4, +59.8], McNemar p < 0.0001
    GPT-4.1 named, no date     majority 77.7 vs model 66.5 on 188 items, +11.2,
                               clustered [-23.3, +37.4]
    GPT-4.1 named and dated    majority 76.8 vs model 78.5 on 181 items, -1.7,
                               clustered [-27.1, +16.4], McNemar p = 0.81

On the full 429-item set, matched, named and dated leads the majority 69.9 to
60.6 (McNemar p = 0.009), with a clustered interval that crosses zero. The
claim that survives: blind, the model falls well short of the agencies' own
consensus; told the country, it is level with it.

## 3. The contested accuracy gain from naming

Already reported above as not established. Two further points: the gain is about
the same size on unanimous items (about +10 points), and much of it is a shift towards
"investment grade" (66 of 72 contested verdict flips go that way, on the data before the
Greek correction). A constant
"investment grade" answer scores 63.3 percent on the contested items the named
condition answered. The named prompt also adds the country and the quarter,
which is information, so the comparison is not a wording change alone.

## 4. Two baselines that do not reproduce

The out-of-fold country base rate (44.8 percent) and the in-sample rule (86.8
percent) could not be reproduced from the committed scripts; simple variants
give 19 to 50 percent out of fold and 60 to 79 percent in sample. Treat both as
unverified until the script that produced them is committed.
