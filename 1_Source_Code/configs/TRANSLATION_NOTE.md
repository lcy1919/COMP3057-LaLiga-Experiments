# Note on the translated preregistration files

The analysis plan and its six addenda (`preregistration*.md` in this folder) were written in Chinese, and their
SHA-256 hashes were recorded on the dates in their names (`preregistration.sha256`) and again in the freeze record
(`frozen.json`, 10 December 2026).

For this English-only submission the files were translated into English on 21 December 2026 with Gemini (Google),
then checked: every number, date and file path was preserved. One utility script, `scripts/archive_project_to_obsidian.py`,
had its Chinese folder names written as `\uXXXX` escapes; it behaves exactly as before.

Because the translated files are different bytes, their hashes no longer match the recorded ones. As a result,
`final_test.py --final` and `forward.py predict`, which refuse to run when `frozen.json` does not match, will refuse
in this copy. Both have already been run: the test season was scored on 10 December 2026, and its results are in
`data/results/final/`. The untranslated originals, whose hashes do match, are kept in the author's working copy and
can be provided on request.
