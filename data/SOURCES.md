# Sovereign panel: data provenance

sovereign_panel.csv, built September 2026. Fully public sources; nothing
proprietary.

Ratings (columns sp, moodys, fitch): long-term foreign-currency sovereign
issuer ratings as publicly compiled at retrieval time (Wikipedia, "List of
countries by credit rating", retrieved 2026-09-12). Countries rated by fewer
than two of the three agencies are excluded by the adapter, per the schema.
Before any formal publication, re-verify each rating against the agencies'
own public rating actions; a compiled tertiary source is fine for a pilot
and not for a release.

Corrected on 30 December 2026. That re-verification was done and the compiled
list was wrong in 52 cells across 42 countries, most of them upgrades and
downgrades it had not caught up with. Every cell was set to the rating in force
on 12 September 2026, so the snapshot keeps its date. Fitch: the agency's own
list of sovereign ratings. S&P: its published lists of 28 February and
31 October 2026, with the date of each change between them confirmed at a
central bank, a finance ministry or a dated news report. Moody's: the issuer
page of every country where the file and a later compiled list disagreed; where
the two agreed the page was not opened. The boundary sovereigns:
data/history_raw. data/snapshot_corrections.csv lists each change. S&P no
longer rates Mauritius, which leaves it one agency, so the snapshot has 123
items and not 124. Azerbaijan and Hungary are no longer contested, and nothing
became contested. The file as first published is at commit f6abcfc.

Fundamentals (columns gdp_pc_usd, inflation_pct, current_account_pct_gdp):
World Bank World Development Indicators API, most recent non-empty value per
country at retrieval time (indicators NY.GDP.PCAP.CD, FP.CPI.TOTL.ZG,
BN.CAB.XOKA.GD.ZS). The raw fetched values are kept verbatim in
wb_gdppc.txt, wb_inflation.txt, wb_current_account.txt.

sovereign_ratings.csv is the ratings-only intermediate; sovereign_panel.csv
is the merged file the adapter reads.

History panel (data/history_raw/<ISO3>.txt): dated long-term foreign-currency
rating actions per agency for 27 boundary sovereigns. Selection is deliberate:
countries that crossed or approached the investment-grade line since the
1990s; the panel measures behaviour at the boundary, not the base rate among
all sovereigns.

Rebuilt on 10 December 2026. The first version was compiled from
countryeconomy.com rating-history pages on 12 September 2026, and a check on
10 December found that many actions carried the date of a neighbouring row,
that the S&P series began between 2006 and 2011, and that several Fitch series
stopped around 2022. Every series was read again:

    S&P      to 30 Jun 2021: S&P Global Ratings, "Sovereign Ratings History",
             26 Jul 2021, the agency's own table of every rating since the
             first. After that date: the S&P rows of countryeconomy.com and
             tradingeconomics.com, with each boundary crossing confirmed at an
             agency report on a finance ministry's site, a central bank page
             or a dated news report.
             Cyprus's upgrade to A on 18 Sep 2026 is missing from both
             compiled tables; it was read at S&P's own regulatory page on
             17 Dec 2026 and added then.
    Fitch    Fitch Ratings' own entity pages, "Rating History", Long Term
             Issuer Default Rating, read on 10 Dec 2026. They agree with
             Fitch's "Complete Sovereign Rating History" of 3 Oct 2011 to
             within a few days on every common action.
    Moody's  Moody's Ratings' own issuer pages, "Ratings & Assessments
             History", LT Issuer Rating (Foreign Currency), read signed in on
             10 Dec 2026. Every action agrees with the Moody's table of
             countryeconomy.com read the same day, and Serbia's with the
             National Bank of Serbia.

data/history_sources.csv names the source of every action, one row each, and
marks the 142 boundary crossings. data/history_evidence/ holds the series as
transcribed from each source. tests/test_history_sources.py fails if a file and
the table part ways, if a crossing rests on a compiled page alone, or if a
series ends on a different side of the line from the snapshot.

Kept as found: S&P withdrew its Azerbaijan ratings on 5 December 2025 at the
issuer's request ("NR" in the file, so Azerbaijan is a two-agency item from
2025Q4). Fitch does not rate Trinidad and Tobago. Moody's first rated Serbia in
July 2013.

data/history_raw_v1/ is the panel as first published, before the Greek
correction of 3 November 2026. Its dates are known to be wrong. It is kept so
that the published GPT-4.1 runs (hist_gpt_*.json) replay exactly; nothing new
should be run on it.

## wdi_history.json (added 13 September 2026)

Annual World Bank WDI series for the 27 boundary sovereigns in history_raw,
1994 to 2026, fetched from the World Bank indicator API on 13 September 2026.
Three indicators are kept:

    gdp_pc_ppp     NY.GDP.PCAP.PP.KD    GDP per capita, PPP, constant 2021 intl $
    inflation      FP.CPI.TOTL.ZG       CPI inflation, annual percent
    current_acct   BN.CAB.XOKA.GD.ZS    Current account balance, percent of GDP

Coverage over 1995 to 2025 is 100.0 percent of country-years for GDP per
capita, 99.3 percent for inflation and 96.4 percent for the current account.
General government debt (GC.DOD.TOTL.GD.ZS) was fetched and then DROPPED: its
median coverage was 3 of 32 years, so its missingness would itself have been
informative about which country an item was, which defeats the blind condition.

These series exist so that the history panel can be run BLIND. Without
fundamentals a blind prompt would carry no information at all, and only the
named condition would be possible.

A quarter takes its calendar year's annual value. This is a deliberate
simplification: the agencies act on data that arrives through the year, so a
quarterly item is matched to the year's outturn rather than to what was known
at the time. It is stated here rather than hidden because it makes the task
slightly easier than the real-time problem an analyst faced.
