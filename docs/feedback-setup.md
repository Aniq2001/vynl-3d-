# Setting up Send feedback (once, about 15 minutes)

Help › **Send feedback…** in SketchMapper sends each report to a private **feedback dashboard** that you own: a
small Google Apps Script in your Google account. Reports are kept in your Google Drive, and only you (and anyone you
share the folder with) can read them. Nothing goes to your e-mail. Nothing secret goes into the app: the address the
app sends to can only add reports, never read them.

Until you do these steps, the app keeps each report on the user's PC (up to 60 days, at most 20 reports) and sends it
by itself once a version with your address is installed. Users can always **Save to file…** to keep a copy.

You need a Google account. A personal Gmail is fine; you can move to another account later (see the last part).

## What you will have

- A Drive folder **PostTerra feedback**. In it: the Sheet **PostTerra feedback reports** (one row per report, tabs
  **Reports** and **Deleted**), a folder **Pictures** (the pictures users chose to send: a picture of the window, or
  ones they pasted) and a folder **Videos** (the videos users recorded in PostTerra or attached).
- Two web addresses from the same script:
  - the **receiving address**: SketchMapper sends reports here. Opened in a browser it only says "nothing here".
  - the **dashboard**: the page where you read reports. Bookmark it.

## 1. Make the script

1. Go to <https://script.google.com> and click **New project**.
2. Click **Untitled project** at the top and name it `PostTerra feedback`.
3. Open the file `server/feedback_dashboard/PostTerraFeedback.gs` from the SketchMapper folder in Notepad, select
   everything (Ctrl+A) and copy it.
4. In the script page, click in **Code.gs**, select everything there (Ctrl+A), and paste. Click **Save** (the disk
   icon).

That one file holds everything: the receiving code and the dashboard page.

## 2. Run setup once

1. In the bar above the code, pick **setup** in the function list, then click **Run**.
2. Google asks for permission: **Review permissions**, pick your account.
3. You will see **"Google hasn't verified this app"**. That is normal: it is your own script, not a published app.
   Click **Advanced**, then **Go to PostTerra feedback (unsafe)**.
4. Google lists what the script may do, each with a box. Tick **Select all** (every box must be ticked), then
   **Continue**. With a box left empty the script cannot tell that you are its owner and does nothing.
5. The log at the bottom says "Set up. Reports are kept in the Drive folder "PostTerra feedback"…". The folder, the
   Sheet and **Pictures** are now in your Drive.

If the log says "Nothing done: only the owner of this script can run this…", read the rest of that line: it says
what is missing. Most often a box was left empty; click **Run** again and Google shows its permission screen again.

Running setup again is safe: it makes only what is missing.

## 3. The receiving address (for the app)

1. Click **Deploy › New deployment**. Click the gear next to **Select type** and choose **Web app**.
2. Description: `Receiving`.
3. **Execute as: Me**. **Who has access: Anyone**.
4. Click **Deploy**, then copy the **Web app** address. It looks like
   `https://script.google.com/macros/s/…/exec`.
5. Give that address to Claude. It goes into `postterra_sketchmapper/feedback.py` as `RECEIVER_URL`, and every copy
   of the app built after that sends to your dashboard.

The receiving address is safe to have inside the app: it can only add reports. People who open it in a browser see
"PostTerra feedback — nothing here."

## 4. The dashboard address (for you and your team)

1. Click **Deploy › New deployment** again, **Web app** again.
2. Description: `Dashboard`.
3. **Execute as: User accessing the web app**. **Who has access: Anyone with a Google account**.
4. Click **Deploy**, copy this second address and **bookmark it**. This is your dashboard.
5. Open it. Google asks you to approve once more (the same "hasn't verified" screen: **Advanced › Go to PostTerra
   feedback**, then tick **Select all** and **Continue**). Google shows a grey banner at the top ("This application was created by a Google Apps Script
   user"); that is normal.

Keep the two addresses apart: the receiving one goes in the app, the dashboard one is only for the team. If they get
mixed up, the app's reports are not taken and wait on users' PCs; nothing is lost.

The dashboard runs with each visitor's own Google rights, so someone who opens it without access to the **PostTerra
feedback** folder sees only "You don't have access. Ask the owner to share the PostTerra feedback folder with you."

## 5. Share with your team (optional)

In Google Drive, right-click the **PostTerra feedback** folder › **Share**, and add your teammates:

- **Editor**: can read reports, mark them New / Seen / Done, write notes, and Delete junk.
- **Viewer**: can only read. Opening a report does not change it for anyone else.

Share the **folder** (the one with the folder icon), not the script: both are called PostTerra feedback. Sharing the
script gives no access to the reports, and Editor on the script lets people change its code and deployments. Leave
the script's own Share box at **Restricted**, with nobody added.

Send them the dashboard address. They approve once on their first visit, ticking **Select all** (they see your
e-mail address on Google's approval screen; users of the app never do). Google's screen asks them to let "PostTerra
feedback" see, edit, create and delete their Google Drive files and connect to outside services. That is how Google
words what the script's code may do. The dashboard runs it with their own rights while they use it, and it only reads
and changes the **PostTerra feedback** folder.

If the dashboard cannot open for someone, it says why:

- **No access** (with the account they are signed in as): the folder is not shared with that account. Share the
  folder with that exact address, or they sign in with the address you shared it with.
- **Signed in to more than one Google account**: Google ran the page as another of their accounts. They open the link
  in a private (Incognito) window and sign in only with the shared account.
- **Google needs your permission**: a box was left unticked when they approved the page. They click **Give
  permission** and tick **Select all**.
- A plain page saying Google gave no e-mail address: the same, for the e-mail box. They go to
  myaccount.google.com/permissions, remove PostTerra feedback, open the dashboard again and tick **Select all**.

## 6. Check it works

Once Claude has put the receiving address in the app, send a short test report from SketchMapper (Help › Send
feedback…) with the picture ticked. Type a message like `Café ☕ =1+1`. Within a few seconds the window should say
**Sent**, and the report should be on the dashboard (click ↻) with its picture and the message exactly as typed.

If the app says the page "did not answer as expected", check step 3: **Execute as: Me** and **Who has access:
Anyone**. If it says the page is "busy", the daily limit was reached (see below).

## Reading reports

- Newest first. The top shows "N new · M in all", a count for each kind and the average rating.
- Filter by kind and by status (All / New / Seen / Done), or search the text.
- Click a report to read it all, see its pictures (click one for full size), and its details (only what the user
  ticked: app version, graphics mode, Windows version, the last error; home-folder names show as `~`). A report with
  a video has **Open the video in Google Drive**; a video still on its way says "Video arriving (3 of 7 pieces)", and
  one that never came says "The video did not arrive". In the list, 📷 marks pictures (with how many) and 🎬 a video.
- **Write back** opens an e-mail to the user, if they gave a contact address.
- Opening a New report marks it **Seen** (for you and Editors). You can set it back to New.
- The note box saves when you click outside it; "Changed by … on …" shows who changed it last.
- The page refreshes when you come back to its tab; ↻ refreshes now. It loads the newest 2,000 reports; **Show
  older** loads more.

## Deleting junk

**Delete** (you and Editors) asks "Delete this report?" first. The row moves to the **Deleted** tab of the Sheet, so
a mistake can be undone: copy the row back to the **Reports** tab. When you delete, its pictures and video go to your
Drive bin too (restore them from the bin within 30 days if needed). When an Editor deletes, they stay in **Pictures**
and **Videos**: Google lets only a file's owner put it in the bin.

## Limits

- The app sends at most 10 reports an hour from one PC.
- The dashboard takes at most **500 reports a day** in all. Past that the app keeps reports and sends them later, so
  a flood of junk cannot fill your Drive.
- It keeps at most **100 MB of pictures a day** and **300 MB of videos a day** in all. Past that, reports are still
  kept but without them, and the report's note says so.
- When your Google Drive has less than **1 GB** free, reports are kept without pictures or videos (the note says so),
  so the feedback can never fill your Drive.
- Each report: message up to 4,000 characters, up to **5 pictures** of up to 1.5 MB each, and one video of up to
  **25 MB**. A video comes in pieces after its report; the app sends them in the background, even after a restart.
- **setup**, **moveTo**, **undoMove** and **bringOver** run only for you, the script's owner, from the script editor.
  Nobody else can run them, through either address.

## Updating the script

When Claude changes the script, `PostTerraFeedback.gs` is made again. To put the new one in place (about 3 minutes):

1. Paste the new file into **Code.gs** (as in step 1), replacing everything there, and save.
2. Pick **setup** in the function list and **Run** it once. It only adds what is missing (for example the **Videos**
   folder and the Sheet's new columns **More pictures** and **Video**) and never touches your reports. If Google shows
   its permission screen, tick every box (**Select all**).
3. **Deploy › Manage deployments**, and for **each** of the two deployments: click the pencil, set **Version** to
   **New version**, click **Deploy**.

The two addresses stay the same; nothing needs to change in the app. Until you do this, a report with pictures or a
video waits on the user's PC (it says "The PostTerra feedback page needs an update…") and goes out by itself once the
new script is deployed. If you moved accounts (below), update the old account's script the same way too, so it can
pass pictures and videos on.

## Moving to another account

You can start on one Google account (for example a personal Gmail) and move to another later, without losing reports
and without breaking copies of the app already installed (they keep sending to the old receiving address until users
update).

1. **New account:** do steps 1 to 4 above. You get a new receiving address and a new dashboard address.
2. **Old account:** open the old script. At the top of **Code.gs** fill in
   `var MOVE_TO_RECEIVER = "<the new receiving address>";` and
   `var MOVE_TO_DASHBOARD = "<the new dashboard address>";`, save, pick **moveTo** in the function list and **Run**.
   The log says "Moved: reports sent here now go on to …". (moveTo first checks that the new address answers as a
   receiving address; if the log says it did not, check that you copied the new account's **Receiving** address, not
   its Dashboard one.) From now on the old receiving address passes each report on to the new one. If that fails, the
   app keeps the report and tries again later. The old dashboard shows "This dashboard has moved" with a link to the
   new one. (**undoMove** stops passing reports on.)
3. **Old account:** share the old **PostTerra feedback** folder with the new account (Viewer is enough).
4. **New account:** open the old **PostTerra feedback reports** Sheet (from "Shared with me" in Drive) and copy its
   address from the browser. Open the new script, and at the top of **Code.gs** fill in
   `var BRING_OVER_FROM = "<that address>";`, save, pick **bringOver** and **Run**. It copies the old reports with
   their marks, notes and pictures, and skips any already there, so running it twice is safe. The log says how many
   it brought over. With very many reports it may stop at Google's 6-minute limit and say "Not finished": run
   **bringOver** again until it is done.
5. Give Claude the new receiving address for the next version of the app.

Keep the old account's script until nearly everyone has the new version; it costs nothing. If it is deleted earlier,
reports from old copies wait on users' PCs (up to 60 days, as when offline) until they update.

## Privacy

- The app sends only the kind, the rating and the message, plus what the user ticks (a picture of the SketchMapper
  window, app version, graphics, Windows version, the last error), the pictures and video they add, and a contact
  e-mail if they type one. A recording made with **Record the problem** shows only PostTerra's own windows and the
  pointer: never the desktop or other programs, and no sound.
- Reports stay in your Google Drive. The dashboard reads them with each visitor's own rights.
- Report text is always shown as plain text on the dashboard, and the page loads nothing from outside.
