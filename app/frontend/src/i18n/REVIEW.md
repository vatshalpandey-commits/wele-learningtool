# Interface text: what a native reader should check (ADR-0028)

The Hindi (`hi.ts`), Tamil (`ta.ts`) and Malayalam (`ml.ts`) catalogues were machine-drafted on 2026-11-14. Nobody
who speaks these languages natively has read them yet. Settings → General says so next to the language choice. This
file lists where a reader's time is best spent. When a language has been reviewed, write the reviewer's name and the
date in the table at the end, and remove the draft note from the Settings description (key
`"The words of WeLe itself. …"`).

## How the catalogues work

- The key is the English text exactly as written in the code (`tx("…")`, `N("…")`, `plural(n, "…", "…")`). A missing
  key falls back to English, so a typo in a key shows English rather than breaking the page.
- `{name}` placeholders must stay, spelled the same; `i18n.test.ts` fails if one is lost or added.
- Media times (`12:40`, `01:02:03`) stay in Latin digits on purpose. Dates, numbers and file sizes are formatted by
  the browser for the chosen language.
- Lecture titles, transcripts, answers and slide text are never translated by these catalogues: they keep the
  lecture's own language.

## 1. Sentence fragments (highest risk)

These keys are pieces of one sentence that the code joins around a value (a time, a number, a link, a language name).
Word order differs from English in all three languages, so the joined sentence can read wrongly even when each piece
is a correct translation. Read each one **in the app**, in place, not in the catalogue. Where a piece cannot be made
to read well, the fix is in the code: replace the pieces with one key with a `{placeholder}`.

| Key | Where it appears |
|---|---|
| `", and every slide."` / `", and the match is loose. Play it to check."` | Search results and answer evidence |
| `". Every answer points to its moment."` / `". They appear here when they are ready."` | Library, first run |
| `"Afterwards:"`, `"Removes:"`, `"Understood as:"`, `"Low recognition confidence:"` | Labels before a value |
| `"Drop a"` … `"file here"` | Import drop zone, around a file type |
| `"Every day at"` | Backup schedule, before a time |
| `"Lecture ·"` | Lecture header, before the lecture's position |
| `"Note at"`, `"Play the moment at"` | Notes and citations, before a media time |
| `"Preparing captions in"`, `"The speech in"` | Before a language name |
| `"Questions to start with"` | Heading above suggested questions |
| `"and"`, `"or"`, `"is"`, `"left"` | Joined lists and counts |
| `"can be freed safely."`, `"of lectures."`, `"ready to study."`, `"working on."`, `"yours."` | Ends of sentences that start with a number or a name |
| `"in a terminal."`, `"in a terminal in the WeLe folder."` | After a command such as `wele open` |
| `"not signed in."` | After a service name |
| `"then you can learn."`, `"understand today?"` | Ends of the first-run and library prompts |
| `"edited"`, `"unsure"`, `"self-test not passed"` | Small tags beside a transcript line or a model |

Keys that must stay exactly as English in every language: `.srt`, `.vtt`, `.welepack`, `https://youtu.be/...`,
`wele backup list`, `wele open`.

## 2. Terms to make consistent

The draft picks one word per idea, but a reader may prefer another. Check that each is used the same way everywhere
(search the catalogue for it) and is the word a student would use:

| English | Note |
|---|---|
| lecture | Hindi uses लेक्चर (as students say it), not व्याख्यान; Tamil விரிவுரை; Malayalam ലെക്ചർ |
| transcript | the written text of what was said |
| slide | as students say it; most drafts keep the English word in the script |
| chapter / outline | the parts of a lecture, not of a book |
| note | the student's own note, not a footnote |
| graphics card / graphics memory | GPU and VRAM in plain words |
| backup / restore / share file | everyday words, not technical ones |
| study / learn | "Ready to study", "Learn" tab: the same verb each time |

## 3. Plurals

`plural()` uses the browser's plural rules. Hindi, Tamil and Malayalam have only "one" and "other", so each pair in
the code (`"Deleted 1 lecture"` / `"Deleted {count} lectures"`) has two translations. Check that the "one" form
reads naturally with the number 1 written in, and the "other" form with 0 and with large numbers.

## 4. Error sentences

`src/lib/messages.ts` has one sentence per error code (`E_DISK_FULL` …). These are what a student sees when something
goes wrong, so they should be plain and say what to do next. They are worth reading in full.

## Review record

| Language | Reviewer | Date | Notes |
|---|---|---|---|
| हिन्दी | not reviewed yet | | |
| தமிழ் | not reviewed yet | | |
| മലയാളം | not reviewed yet | | |
