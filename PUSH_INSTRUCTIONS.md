# Pushing this repository to GitHub

Everything is committed already. Three commands and it is public.

```bash
cd factor-bl
git remote add origin https://github.com/<your-username>/factor-bl.git
git push -u origin main
```

Create the repository on GitHub first (**New repository**, name it `factor-bl`,
leave "Add a README" unticked — this repository already has one, and ticking it
creates a conflicting first commit).

Or, with the GitHub CLI, one command does both:

```bash
cd factor-bl
gh repo create factor-bl --public --source=. --push
```

## What is in the commit

Code, tests, the frozen design file, the fifteen result tables, the seven
figures, and the report source. No raw data: `data/raw/` holds only a
`.gitkeep`, because the French library and FRED ask that their files be
downloaded from them rather than redistributed. `fetch_data.py` does that in
one command and checks every SHA-256 against the frozen vintage.

No cached forecasts either. `results/cache/` is empty in the commit — the
pickles are several hundred megabytes and regenerate from the code. Someone
cloning the repository runs `run_all.py` and gets them back.

## Then put the URL in the report

The report's data-and-code statement still says `<github-url>`. Replace it
with the repository's address once the push succeeds.

## Check it clones clean

Worth doing once, from a different folder:

```bash
git clone https://github.com/<your-username>/factor-bl.git /tmp/clone-check
cd /tmp/clone-check
pip install -r requirements.txt
python fetch_data.py
python -m pytest tests/ -q      # expect 32 passed
```

If those four commands work on a machine that has never seen the project, the
"cloneable repository" requirement is met.
