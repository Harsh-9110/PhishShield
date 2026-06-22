# PhishGuard

PhishGuard checks public website URLs, domain structure, forms, scripts, and visible
content for explainable phishing warning signs. It is a risk-assessment aid, not a
guarantee that a website is safe.

## Run locally

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:SESSION_SECRET = "local-development-secret"
flask --app app run --debug
```

Open `http://127.0.0.1:5000`. The health check is available at `/healthz`.

## Deploy to Vercel

1. Push this repository to GitHub, GitLab, or Bitbucket.
2. Import the repository in Vercel and keep the default build settings.
3. Add a `SESSION_SECRET` environment variable for Production, Preview, and
   Development. Generate a long random value; do not commit it.
4. Deploy. `vercel.json` sends all routes to the Flask function in `api/index.py`.

Without `DATABASE_URL`, Vercel uses temporary SQLite storage under `/tmp`. Analysis
works, but history can disappear during a cold start or deployment. For durable
history, add a PostgreSQL `DATABASE_URL` (for example, from Neon or Supabase) and
redeploy.

You can also deploy with the CLI after signing in:

```powershell
npx vercel
npx vercel env add SESSION_SECRET production
npx vercel --prod
```

## Deploy to Render

Create a new Blueprint in Render and select this repository. `render.yaml` supplies
the build, start, generated secret, and health-check settings. Add `DATABASE_URL` if
you want durable history.
