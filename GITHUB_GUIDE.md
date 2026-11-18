# GitHub Guide for the xGOATS Team

A practical guide to start working on our repository right away.
Every step is shown in two ways: **first with GitHub Desktop** (buttons, recommended), **then with the terminal** (commands).

---

## Contents

1. [What GitHub is](#1-what-github-is)

**Setup (do it once)**

2. [What to install](#2-what-to-install)
3. [Create your GitHub account](#3-create-your-github-account)
4. [Install Git](#4-install-git)
5. [GitHub Desktop](#5-github-desktop)
6. [VS Code](#6-vs-code)
7. [GitHub Copilot](#7-github-copilot)

**How it works**

8. [Key concepts](#8-key-concepts)
9. [Our repository and rules](#9-our-repository-and-rules)

**Working every day**

10. [Daily routine](#10-daily-routine)
11. [Pull Requests](#11-pull-requests)
12. [Conflicts](#12-conflicts)
13. [Practice: your first Pull Request](#13-practice-your-first-pull-request)

**Reference**

14. [Troubleshooting](#14-troubleshooting)
15. [Cheat sheet](#15-cheat-sheet)

---

## 1. What GitHub is

GitHub keeps our project online, with the **full history of every change**.
Each of us works on a **personal copy (branch)** and, when a piece of work is ready, adds it to the **official version (`main`)**.
This way nobody overwrites anyone else's work, and any previous version can always be recovered.

---

## 2. What to install

| # | What | What it is for | Link |
|---|---|---|---|
| 1 | **GitHub account** | Access to our private repository | https://github.com/signup |
| 2 | **Git** | The program that tracks the versions of the files. VS Code and the terminal need it | https://git-scm.com |
| 3 | **GitHub Desktop** | An app that does all Git operations with buttons | https://desktop.github.com |
| 4 | **VS Code** | The editor for code and notebooks, with a built-in terminal and Copilot | https://code.visualstudio.com |

Follow the sections below in this order. The setup takes about 20–30 minutes.

---

## 3. Create your GitHub account

1. Go to https://github.com/signup.
2. Enter your email, a password and a **username** (choose something the team can recognize, e.g. `name-surname`).
3. Verify your email with the code GitHub sends you.
4. Choose the **Free** plan if asked.
5. Send your username to Elena, who will invite you to the repository.
6. Accept the invitation from the email, or from https://github.com/elenabastianelli/xGOATS/invitations.

> [!NOTE]
> GitHub may ask you to turn on **two-factor authentication (2FA)**. Use an authenticator app or the GitHub Mobile app.

---

## 4. Install Git

- **Mac:** open the **Terminal** app (`Cmd + Space` → type `Terminal`) and run:

  ```bash
  git --version
  ```

  If Git is missing, macOS offers to install it: click **Install**.
- **Windows:** download the installer from https://git-scm.com/download/win and install it with the default options.

---

## 5. GitHub Desktop

GitHub Desktop **simplifies the work**: it shows which files you changed, and you save and upload your work by clicking buttons instead of typing commands. It also handles the login to GitHub for you. **We recommend it to everyone**, especially at the beginning.

1. Download and install it from https://desktop.github.com.
2. Open it and click **Sign in to GitHub.com**, then authorize it in the browser.
3. On the **Configure Git** screen, confirm your name and the email of your GitHub account. Git attaches them to every save (commit).
4. Download the repository: **File → Clone repository** → **GitHub.com** tab → select `elenabastianelli/xGOATS` → choose a folder → **Clone**.
5. Go to your branch: click **Current Branch** at the top → select **your name**.

---

## 6. VS Code

1. Download and install it from https://code.visualstudio.com (Mac: drag it into **Applications**).
2. Sign in: click the **Accounts** icon (bottom-left) → **Sign in with GitHub** → authorize in the browser.
3. Connect it to GitHub Desktop: in GitHub Desktop open **Settings** (Windows: **File → Options**) → **Integrations** → **External Editor** → **Visual Studio Code**.
4. Open the project: in GitHub Desktop, **Repository → Open in Visual Studio Code**.
5. For notebooks: open **Extensions** (`Cmd + Shift + X` / `Ctrl + Shift + X`) and install **Python** and **Jupyter** (both by Microsoft).

> [!TIP]
> The **bottom-left corner** of VS Code always shows the branch you are on.

### The terminal in VS Code

Open it with **Terminal → New Terminal**. It opens directly in the project folder and uses the GitHub login of VS Code, so you don't need passwords.

Run these lines **once** (put your name and your GitHub email; skip the first two if you already set them in GitHub Desktop):

```bash
git config --global user.name "Your Name"
git config --global user.email "your-github-email@example.com"
git config --global pull.rebase false
```

The third line tells Git to combine work by merging when you pull. Without it, some pulls stop with an error.

**Terminal only (if you don't use GitHub Desktop):** download the repository and go to your branch:

```bash
cd ~/Desktop
git clone https://github.com/elenabastianelli/xGOATS.git
cd xGOATS
git switch YourName
```

Then open the folder in VS Code: **File → Open Folder → xGOATS**.

> [!NOTE]
> Branch names are case-sensitive: `Andrew` works, `andrew` does not.

---

## 7. GitHub Copilot

Copilot is an AI assistant built into VS Code. It is free (with a monthly limit) once you sign in to VS Code with GitHub. Use it to:

- get **code suggestions** while you type (`Tab` to accept);
- **ask questions** about your code in the Chat (`Ctrl + Cmd + I` on Mac, `Ctrl + Alt + I` on Windows), e.g. *"explain this code"*.

Always check what it writes before you commit it.

---

## 8. Key concepts

| Term | Meaning |
|---|---|
| **Repository (repo)** | The project folder: all the files plus the full history of changes. Ours is `xGOATS`. |
| **Clone** | Download a copy of the repository to your computer. You do it once. |
| **Branch** | A separate line of work. Each of us has one. Changes on a branch don't affect the others until they are merged. |
| **Commit** | A saved snapshot of your changes, with a message that describes them. The list of commits is the history of the project. |
| **Stage** | Choose which changes go into the next commit (in Desktop: tick the file; in the terminal: `git add`). |
| **origin** | The name Git gives to the copy of the repository on GitHub (e.g. `origin/main`). |
| **Push** | Upload your commits to GitHub. Until you push, they exist only on your computer. |
| **Fetch / Pull** | Fetch checks GitHub for new commits. Pull downloads them into your folder. |
| **Pull Request (PR)** | A request to merge your branch into `main`. Teammates can review the changes before the merge. |
| **Merge** | Combine the changes of one branch into another. |
| **Conflict** | Two branches changed the same lines of the same file. Git can't choose, so you choose which version to keep. |

---

## 9. Our repository and rules

- **Repository:** https://github.com/elenabastianelli/xGOATS (private: only invited people can see it)
- **Branches:** `main` (the official version) plus one branch per person.

```mermaid
flowchart LR
    M["main<br/>official version"]
    M --> E["Elena"]
    M --> A["Andrew"]
    M --> F["Flavio"]
    M --> MI["Mila"]
    M --> B["Baris"]
```

`main` receives work **only through Pull Requests**. Everyone works on their own branch.

### Rules

1. Never commit directly to `main`.
2. Work only on your own branch. Check it before you start (Desktop: **Current Branch**; VS Code: bottom-left corner; terminal: `git status`).
3. Get the latest changes before you start (see the [daily routine](#10-daily-routine)).
4. Commit often, in small steps, with clear messages.
5. Push at the end of every work session, otherwise your work exists only on your computer.
6. Never upload passwords, API keys or personal data. GitHub rejects files over **100 MB**: keep large datasets outside the repository (e.g. in the team's shared Drive).
7. If two people work on the same file, agree on who edits which part. Don't edit the same notebook (`.ipynb`) at the same time: notebook conflicts are hard to fix.
8. Don't delete your branch after a merge: we keep using it.

---

## 10. Daily routine

### With GitHub Desktop

1. **Current Branch** → select your name.
2. Click **Fetch origin**. If the button becomes **Pull origin**, click it.
3. **Branch → Update from main** (brings in the work merged by teammates).
4. **Repository → Open in Visual Studio Code** and work on your files.
5. Back in GitHub Desktop, the **Changes** tab lists the modified files. Tick the ones to save.
6. Write a **Summary** (the commit message) and click **Commit to YourName**.
7. Click **Push origin**.

### With the terminal

```bash
git switch YourName                 # 1. go to your branch
git pull                            # 2. latest version of your branch
git pull origin main --no-edit      # 3. bring in the team's work from main

# 4. work on your files...

git status                          # see what changed
git add .                           # 5. select ALL changes (or: git add file_name)
git commit -m "Add shot map for match 3"   # 6. commit with a message
git push                            # 7. upload to GitHub
```

`--no-edit` uses the automatic message for the merge, so Git doesn't open a text editor.

### Writing commit messages

The message says **what** you changed. It should complete the sentence *"This commit will..."*.

| Bad | Good |
|---|---|
| `stuff` | `Add xG model for penalties` |
| `fix` | `Fix date format in the match loader` |
| `final v2` | `Clean player names in the tracking data` |

---

## 11. Pull Requests

When your work is ready to go into `main`, open a Pull Request.

### With GitHub Desktop

1. Click **Push origin** (if there are commits to upload).
2. **Branch → Create Pull Request**. The browser opens on GitHub. Continue from *On the website* below.

### With the terminal

1. Run `git push`.
2. Open https://github.com/elenabastianelli/xGOATS. Click **Compare & pull request** on the yellow banner (or **Pull requests → New pull request**). Continue below.

### On the website

1. Check the direction: from your branch **into `main`**.

   ```text
   ┌──────────────────────────────────────────────────────────┐
   │  base: main   <──   compare: YourName    Able to merge   │
   └──────────────────────────────────────────────────────────┘
       destination         your branch
   ```

2. Write a **title** and a short **description**: what you did and how to check it.
3. Click **Create pull request**.
4. Under **Reviewers** (right column), choose a teammate.
5. After the approval, click **Merge pull request → Confirm merge**.
6. Don't click **Delete branch**.

To fix something after opening the PR, just commit and push again on your branch: the PR updates automatically.

**Reviewing a teammate's PR:** **Pull requests** tab → open the PR → **Files changed** → comment on the lines if needed → **Review changes** → **Approve** (or **Request changes**) → **Submit review**.

---

## 12. Conflicts

When you update your branch from `main`, Git combines the changes by itself. It stops only if your branch and `main` changed **the same lines of the same file** (or lines right next to each other): this is a **conflict**. Git marks the file like this:

```text
<<<<<<< HEAD
team_name = "xGOATS"
=======
team_name = "The GOATs"
>>>>>>> origin/main
```

- Between `<<<<<<< HEAD` and `=======`: **your version** (the branch you are on).
- Between `=======` and `>>>>>>>`: **the version coming from `main`**. After `>>>>>>>` you may see `main`, `origin/main` or a commit code (e.g. `ed16114...`): they all mean the same thing.

### With GitHub Desktop

1. GitHub Desktop opens a window with the list of files in conflict.
2. Click **Open in Visual Studio Code** next to each file.
3. VS Code shows buttons above each conflict: **Accept Current Change** (yours), **Accept Incoming Change** (from `main`), **Accept Both Changes**. Choose one, or edit the text by hand. Save.
4. Back in GitHub Desktop, click the button at the bottom of the window to complete the merge.
5. Click **Push origin**.

### With the terminal

1. `git status` lists the files in conflict as **both modified**.
2. Open each file, keep the version you want and delete the three marker lines (`<<<<<<<`, `=======`, `>>>>>>>`). The VS Code buttons work here too.
3. Save, then:

   ```bash
   git add .
   git commit -m "Resolve conflict in analysis.py"
   git push
   ```

**To avoid conflicts:** update from `main` often, tell the team which files and which parts you are working on, and commit in small steps.

---

## 13. Practice: your first Pull Request

A safe exercise to try the whole workflow once:

1. Go to your branch and update it (steps 1–3 of the [daily routine](#10-daily-routine)).
2. Create the file `players/YourName.md` (create the `players` folder if it doesn't exist) with one line about yourself.
3. Commit with the message `Add YourName player card` and push.
4. Open a Pull Request into `main`, ask a teammate to review it, then merge it.

Everyone creates a different file, so there are no conflicts.

---

## 14. Troubleshooting

<details>
<summary><b>I worked on <code>main</code> by mistake</b></summary>

If you **haven't committed yet**:

- **GitHub Desktop:** **Current Branch** → select your name → choose **Bring my changes to YourName**.
- **Terminal:**

  ```bash
  git stash              # set the changes aside
  git switch YourName    # go to your branch
  git stash pop          # put the changes back
  ```

If you **already committed** on `main`: don't push, ask Elena for help.

</details>

<details>
<summary><b>The terminal shows a screen full of <code>~</code> and doesn't respond</b></summary>

Git opened the Vim text editor to ask for a message. Press `Esc`, type `:wq`, press `Enter`. Using `--no-edit` with `git pull` avoids it.

</details>

<details>
<summary><b>Push rejected ("failed to push some refs")</b></summary>

GitHub has commits that you don't have yet. Download them first, then push again.

- **GitHub Desktop:** **Pull origin**, then **Push origin**.
- **Terminal:** `git pull`, then `git push`.

</details>

<details>
<summary><b>"Repository not found"</b></summary>

The repository is private. Check that you accepted the invitation ([section 3](#3-create-your-github-account)) and that you are signed in with the right account.

</details>

<details>
<summary><b>The terminal asks for a password / "Password authentication is not supported"</b></summary>

GitHub doesn't accept your account password in the terminal. Use the terminal inside VS Code (signed in with GitHub), or GitHub Desktop. Alternatively, install the GitHub CLI (https://cli.github.com) and run `gh auth login` once.

</details>

<details>
<summary><b>"Need to specify how to reconcile divergent branches"</b></summary>

Run once: `git config --global pull.rebase false`, then pull again.

</details>

<details>
<summary><b>"fatal: not a git repository"</b></summary>

The terminal is not in the project folder. In VS Code open the `xGOATS` folder (**File → Open Folder**) and open a new terminal.

</details>

<details>
<summary><b>"fatal: invalid reference" when switching branch</b></summary>

Branch names are case-sensitive: use `Andrew`, not `andrew`.

</details>

---

## 15. Cheat sheet

| Action | GitHub Desktop | Terminal |
|---|---|---|
| Download the repository (once) | **File → Clone repository** | `git clone https://github.com/elenabastianelli/xGOATS.git` |
| Go to my branch | **Current Branch** → your name | `git switch YourName` |
| See what I changed | **Changes** tab | `git status`, `git diff` |
| Get the latest version of my branch | **Fetch origin** → **Pull origin** | `git pull` |
| Bring in the team's work from `main` | **Branch → Update from main** | `git pull origin main --no-edit` |
| Select changes for the commit | Tick the files | `git add .` |
| Commit | **Summary** + **Commit to YourName** | `git commit -m "message"` |
| Upload to GitHub | **Push origin** | `git push` |
| Open a Pull Request | **Branch → Create Pull Request** | Repository page → **Compare & pull request** |
| See the history | **History** tab | `git log --oneline` |
