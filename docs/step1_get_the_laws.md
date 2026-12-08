# Step 1: Get the laws

## What we did
We downloaded the EU AI Act and the GDPR in English and German from EUR-Lex, the EU's official law website.
Then we cut each law into its natural pieces: **recitals**, **articles** and **annexes**.

Result: **1,170 pieces**, saved in `data/processed/laws.jsonl`.

| | Recitals | Articles | Annexes |
|---|---|---|---|
| AI Act | 180 | 119 | 14 |
| GDPR | 173 | 99 | – |

(Each number is the same in English and German.)

## Why
- The app must answer **only from the official law**, so we use the official source.
- The app must say **which article** an answer comes from, so every piece has labels:
  law, type, number, title, chapter, language.
- **Two languages**, so people can ask in German or English.

## How
1. `src/sources.py` lists the 6 web pages we need.
2. `src/download_laws.py` downloads them into `data/raw/`.
3. `src/parse_laws.py` reads each page line by line:
   - a line like `Article 6` starts a new article; the next line is its title,
   - a line like `(12)` (after "Whereas:") starts a new recital,
   - a line like `ANNEX III` starts a new annex.
   It removes footnotes and change markers (like ▼M1) and saves everything.
4. `tests/test_parse_laws.py` checks the cutting with small example pages.

## Things we learned
- **The AI Act was changed in July 2026** (Regulation (EU) 2026/1744). The updated ("consolidated")
  version has the newest articles but no recitals. So we take articles and annexes from the updated
  version, and recitals from the original 2024 text. The update added 6 articles (4a, 60a, 75a–75d)
  and Annex XIV.
- Different EUR-Lex pages use different HTML. The first parser run gave 66 empty articles,
  because the updated AI Act stores paragraphs in `<div class="norm">`. We fixed it and added a test.

## One example piece
```json
{"id": "gdpr-en-article-17", "law": "GDPR", "lang": "en", "type": "article", "number": "17",
 "title": "Right to erasure (‘right to be forgotten’)", "chapter": "CHAPTER III Rights of the data subject",
 "text": "1. The data subject shall have the right to obtain from the controller the erasure ..."}
```
