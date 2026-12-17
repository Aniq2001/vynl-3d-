# Setting up the SketchMapper community (once)

The code is all here; these steps need your own accounts and tokens, so only you can do them. Nothing in them
costs money (GitHub Free and the Cloudflare Workers free plan). About 30 minutes.

How it fits together:

```
App "Share"  ->  relay (Cloudflare Worker)  ->  pull request in the PRIVATE intake repository  ->  check job
                 keeps the file 60 days                                                            |  it passes
                                                                                                   v
App "Community"  <-  index.json + files in the PUBLIC community repository  <-  publish job
```

Nobody has to approve anything: a preset that passes the check is published by itself, and you take down what should
not be there (see **Every day**). To approve each one by hand instead, add a repository **variable** (not a secret) in
the intake repository, **Settings > Secrets and variables > Actions > Variables**: `AUTO_PUBLISH` = `off`.

Keep every token and secret out of files, chats and screenshots: paste them only where these steps say.

## 1. Make the two repositories

On <https://github.com/new>, signed in as `Anthony03s`:

1. `sketchmapper-community-intake`: **Private**, tick **Add a README file**.
2. `sketchmapper-community`: **Public**, tick **Add a README file**.

The names matter: the app reads `https://raw.githubusercontent.com/Anthony03s/sketchmapper-community/main/`, and
the relay and the jobs name these repositories (`relay/wrangler.toml` `INTAKE_REPO`, `PUBLIC_REPO` in the
workflows). If you choose other names, change those places too.

## 2. Fill the intake repository

In PowerShell (the paths assume the app is in `C:\Users\User\Documents\Vynl 3D`):

```powershell
cd $HOME\Documents
git clone https://github.com/Anthony03s/sketchmapper-community-intake.git
Copy-Item -Recurse -Force "Vynl 3D\community_service\intake\*" sketchmapper-community-intake\
Copy-Item -Recurse -Force "Vynl 3D\community_service\intake\.github" sketchmapper-community-intake\
cd "Vynl 3D"
python -m postterra_sketchmapper.community --export-checks ..\sketchmapper-community-intake
cd ..\sketchmapper-community-intake
New-Item -ItemType Directory -Force submissions | Out-Null
New-Item -ItemType File -Force submissions\.gitkeep | Out-Null
git add -A
git commit -m "Community review jobs"
git push
```

`--export-checks` writes `tools/presets.py` (the app's own checks) and `catalogue/designs.json` (the designs and
theme fields the app knows). Run it again, commit and push, whenever the app gets new designs or preset rules.

## 3. Fill the public repository

```powershell
cd $HOME\Documents
git clone https://github.com/Anthony03s/sketchmapper-community.git
Copy-Item -Force "Vynl 3D\community_service\public\README.md" sketchmapper-community\
python sketchmapper-community-intake\tools\community_jobs.py rebuild-index --public sketchmapper-community
cd sketchmapper-community
git add -A
git commit -m "Empty community index"
git push
```

## 4. Make two fine-grained tokens

On <https://github.com/settings/personal-access-tokens/new> make two tokens. For each, choose **Only select
repositories** and set an expiry (one year at most; write the date down, and make a new token before then).

| Token | Repository | Permissions | Goes into |
|---|---|---|---|
| SketchMapper relay | `sketchmapper-community-intake` | Contents: Read and write; Pull requests: Read and write | the Worker's `GITHUB_TOKEN` (step 5) |
| SketchMapper publish | `sketchmapper-community` | Contents: Read and write | the intake repository's `PUBLIC_TOKEN` (step 6) |

GitHub shows each token once: keep the page open until you have pasted it.

## 5. Put the relay on Cloudflare

1. Make a free account at <https://dash.cloudflare.com/sign-up> (no card needed for Workers).
2. Make two long random strings, one for `JOBS_SECRET` and one for `SALT`. Run this twice and keep both:

   ```powershell
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```

3. In `Vynl 3D\community_service\relay`:

   ```powershell
   npm install
   npx wrangler login
   npx wrangler kv namespace create PENDING
   ```

   Copy the `id` that the last command prints into `wrangler.toml`, in place of
   `PASTE-THE-ID-FROM-wrangler-kv-namespace-create-PENDING`.

4. Set the three secrets; each command asks you to paste the value:

   ```powershell
   npx wrangler secret put GITHUB_TOKEN
   npx wrangler secret put JOBS_SECRET
   npx wrangler secret put SALT
   ```

   `GITHUB_TOKEN` is the **SketchMapper relay** token; `JOBS_SECRET` and `SALT` are the two strings from 2.

5. Put it online:

   ```powershell
   npx wrangler deploy
   ```

   It prints the relay's address, like `https://sketchmapper-community-relay.<your-name>.workers.dev`. That address
   is not a secret.

You can check the relay's own tests at any time with `npm test` in the same folder.

## 6. Give the intake repository its secrets

In `sketchmapper-community-intake` on GitHub: **Settings > Secrets and variables > Actions > New repository
secret**, three times:

| Name | Value |
|---|---|
| `RELAY_URL` | the relay's address from step 5.5 |
| `JOBS_SECRET` | the same string you gave the Worker |
| `PUBLIC_TOKEN` | the **SketchMapper publish** token |

A preset whose check is red is never published: the publish job runs only after a green check, and checks the file
again itself.

## 7. Tell the app where the relay is

Give Claude the relay's address from step 5.5 and it puts it in `postterra_sketchmapper/community.py` as
`RELAY_URL`. Until then, **Share to the community** says that sharing is not set up yet.

**At the same time `RAW_BASE` must change**, in the same file: today it reads the starter presets from
`Aniq2001/vynl-3d-` (folder `community_catalog`), not the public repository of step 1, so shared presets would be
published but never show in the app. It becomes
`https://raw.githubusercontent.com/Anthony03s/sketchmapper-community/main/` (and `DEFAULT_REPO_URL`
`https://github.com/Anthony03s/sketchmapper-community`). To keep the starter presets, copy
`community_catalog\presets` into the public repository in step 3, before `rebuild-index`.

## Every day

- **A preset was shared**: a pull request `Preset: <name> by <author>` appears in the intake repository; the check
  job comments what is in it, publishes it and merges the pull request, all within a few minutes. Apps see it at
  their next refresh (within an hour, or at once with Refresh). Nothing for you to do.
- **A check failed**: the pull request stays open, with the reason in a comment. Close it; the file at the relay
  goes by itself after 60 days.
- **Someone reports one** (**Report...** in a tile's menu): it comes in with the feedback reports and names the
  preset's id. To look at the file itself, open the check's run in **Actions** > **Artifacts** > `preset-<id>` (kept
  14 days), then **File > Import preset file...** in SketchMapper.
- **Take one down**: in the intake repository, **Actions > Take down preset > Run workflow**, and type its id
  (from `index.json` in the public repository). Apps drop it, and delete their downloaded copy, at their next
  refresh.
- **Before a token runs out**: make a new one (step 4) and replace it (`npx wrangler secret put GITHUB_TOKEN`, or
  the `PUBLIC_TOKEN` secret).

The relay refuses files over 8 MB, more than 5 shares an hour (20 a day) from one address (an IPv6 network's
whole /64 counts as one), more than 100 shares a day from everyone together, and new shares while 600 MB are
waiting for review (close or merge some and it takes them again). It never keeps anyone's IP address: it keeps
only a salted hash, for the hour's and the day's counts.
