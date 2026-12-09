# Setting up Send feedback (once, about 10 minutes)

Help › **Send feedback…** in SketchMapper sends each report to a Google Form that you own. The answers land in a
Google Sheet, one row per report. You only need a Google account. Nothing secret goes into the app: the form's
link is public.

Until you do these steps, the app keeps each report on the user's PC (up to 60 days, at most 20 reports) and sends it
by itself once a version with your form is installed. Users can always **Save to file…** and e-mail you the page.

## 1. Make the form

1. Go to <https://forms.google.com> and start a **Blank form**.
2. Title: `SketchMapper feedback`.
3. Add these five questions **in this order, spelled exactly like this**. None of them is required (leave
   **Required** off on every one).

   | Question title | Type | Options |
   |---|---|---|
   | `Kind` | Multiple choice | `Problem`, `Idea`, `Praise`, `Criticism` |
   | `Rating` | Linear scale | 1 to 5 |
   | `Message` | Paragraph | |
   | `Contact e-mail` | Short answer | |
   | `Details` | Paragraph | |

4. **Settings** (the tab at the top):
   - **Responses › Collect email addresses**: **Do not collect**.
   - **Responses › Limit to 1 response**: **off** (otherwise people must sign in to Google).
   - If you use a Google Workspace (company) account: **Restrict to users in <your organisation>** must be **off**.
     It is on by default there, and then no one outside your company can send a report.
5. Click **Publish** (top right) and confirm. A new form takes no answers until it is published.

## 2. Get the pre-filled link (this tells the app which box is which)

1. Click **⋮** (top right) › **Get pre-filled link**. The form opens with empty boxes.
2. Fill it in like this:
   - Kind: pick **Problem**
   - Rating: pick **1**
   - Message: type `MESSAGE`
   - Contact e-mail: type `CONTACT`
   - Details: type `DETAILS`
3. Click **Get link** › **Copy link**.
4. Give that link to Claude. It goes into `postterra_sketchmapper/feedback.py` as `FORM_LINK`, and every copy of the
   app built after that sends to your form.
5. Check it once: in SketchMapper, Help › **Send feedback…**, send a short test report, and make sure a new row
   appears in the Sheet (step 3). If the app says the form "did not take it (answer 302)", the form still asks people
   to sign in: look at the settings in step 1.4 again.

The link is safe to share: it only lets people answer the form, not see the answers.

## 3. Read the reports

- **One row per report**: in the form, **Responses › Link to Sheets › Create a new spreadsheet**. Columns:
  Timestamp, Kind, Rating, Message, Contact e-mail, Details. In the Sheet, **Data › Create a filter** lets you show
  only Problems, only Criticism, and so on.
- **The overview**: the form's **Responses › Summary** shows a chart of the kinds and the ratings.
- **An e-mail for each new report**: **Responses › ⋮ › Get email notifications for new responses**.
- **Saved files** that users e-mail you (`SketchMapper feedback <date>.html`) open in any web browser and can show a
  picture of their window.

`Details` holds only what the user ticked: app version, graphics mode, Windows version and the last error message
(home-folder names are replaced with `~`). `Contact e-mail` is filled only if they typed one.

## If it gets spammed

The app sends at most 10 reports an hour from one PC, but the form itself has no limit. If junk arrives:
**Responses › Accepting responses** off for a while (reports sent while it is off may not arrive), or make a new
form and give Claude its new pre-filled link.
