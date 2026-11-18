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
10. [The GitHub website](#10-the-github-website)

**Working every day**

11. [Daily routine](#11-daily-routine)
12. [Pull Requests](#12-pull-requests)
13. [Getting your teammates' work](#13-getting-your-teammates-work)
14. [Conflicts](#14-conflicts)

**Examples and practice**

15. [Example: two people, one file](#15-example-two-people-one-file)
16. [Example: how this guide was added](#16-example-how-this-guide-was-added)
17. [Practice: your first Pull Request](#17-practice-your-first-pull-request)

**Reference**

18. [Troubleshooting](#18-troubleshooting)
19. [Cheat sheet](#19-cheat-sheet)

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

```mermaid
flowchart LR
    A["GitHub account"] --> B["Git"] --> C["GitHub Desktop<br/>sign in + clone"] --> D["VS Code<br/>sign in + Copilot"] --> E["Ready to work"]
```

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

The main window:

```text
┌──────────────────────┬──────────────────────┬──────────────────────┐
│ Current Repository   │ Current Branch       │ Fetch origin         │
│ xGOATS               │ Andrew               │ (Pull / Push origin) │
├──────────────────────┼──────────────────────┴──────────────────────┤
│ Changes  |  History  │                                             │
│ [x] analysis.py      │  The lines you changed in the selected file │
│ [x] shot_map.ipynb   │  (red = removed, green = added)             │
│                      │                                             │
│ Summary (required)   │                                             │
│ Description          │                                             │
│ [ Commit to Andrew ] │                                             │
└──────────────────────┴─────────────────────────────────────────────┘
```

- **Top bar:** which repository and which branch you are on, and the button to sync with GitHub.
- **Changes:** the files you modified. The ticked ones go into the next save.
- **History:** all the saves (commits) of the branch.

The sync button (top-right) changes depending on the situation:

```mermaid
flowchart LR
    F["Fetch origin<br/>checks GitHub for news"] -->|"GitHub has new commits"| P["Pull origin<br/>downloads them"]
    F -->|"you have commits not uploaded yet"| U["Push origin<br/>uploads them"]
    F -->|"nothing new"| N["Nothing to do"]
```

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

Copilot is an AI assistant built into VS Code. It suggests code while you type and answers questions about your code.

**Activate it:** sign in to VS Code with GitHub (section 6). **Copilot Free** is included, with a monthly limit. Verified students can get more through [GitHub Education](https://education.github.com). If Copilot doesn't appear, install the **GitHub Copilot** extension from Extensions.

| Feature | How to use it |
|---|---|
| **Code suggestions** | Start typing: a suggestion appears in gray. `Tab` accepts it, `Esc` ignores it |
| **Chat** | `Ctrl + Cmd + I` (Mac) / `Ctrl + Alt + I` (Windows). Ask things like *"explain this code"*, *"why does this cell fail?"*, *"plot the speed of player 7"* |
| **Edit selected code** | Select some code, press `Cmd + I` / `Ctrl + I`, describe the change |
| **Commit messages** | In the **Source Control** panel of VS Code, the sparkle icon in the message box writes the commit message for you |

> [!WARNING]
> Always read and test what Copilot writes before you commit it, and follow the course rules on AI use. Never paste passwords or API keys into the chat.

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

### How your changes travel

You edit files on your computer (local). A commit saves them **locally**. A push sends them to **GitHub** (remote). A pull brings other people's commits to you.

```mermaid
flowchart TB
    subgraph LOCAL["Your computer (local)"]
        A["Working folder<br/>files you edit"] -->|"stage<br/>Desktop: tick the file<br/>Terminal: git add"| B["Staged changes<br/>ready to be saved"]
        B -->|"commit<br/>Desktop: Commit to YourName<br/>Terminal: git commit"| C["Local history<br/>your commits"]
    end
    subgraph REMOTE["GitHub (origin)"]
        D["xGOATS repository"]
    end
    C -->|"push<br/>Desktop: Push origin<br/>Terminal: git push"| D
    D -->|"pull<br/>Desktop: Pull origin<br/>Terminal: git pull"| A
```

### GitHub is the meeting point

Our computers never talk to each other directly. Everything goes through GitHub: each person **pushes** their work up to GitHub and **pulls** the others' work down from it.

```mermaid
flowchart TB
    E["Elena's computer"] <-->|"push / pull"| GH
    A["Andrew's computer"] <-->|"push / pull"| GH
    F["Flavio's computer"] <-->|"push / pull"| GH
    M["Mila's computer"] <-->|"push / pull"| GH
    B["Baris's computer"] <-->|"push / pull"| GH
    GH["GitHub<br/>main + one branch per person"]
```

Inside GitHub, finished work moves from your branch to `main` with a Pull Request (see the [life of a piece of work](#the-life-of-a-piece-of-work)).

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

### The life of a piece of work

Every piece of work follows the same cycle:

```mermaid
flowchart TB
    A["Step 1: Update your branch from main"] --> B["Step 2: Work and commit"]
    B --> C["Step 3: Push"]
    C --> D["Step 4: Open a Pull Request"]
    D --> E["Step 5: A teammate reviews"]
    E -->|"changes requested"| B
    E -->|"approved"| F["Step 6: Merge into main"]
    F --> G["Step 7: Everyone updates from main"]
    G -->|"next piece of work"| A
```

### Rules

1. Never commit directly to `main`.
2. Work only on your own branch. Check it before you start (Desktop: **Current Branch**; VS Code: bottom-left corner; terminal: `git status`).
3. Get the latest changes before you start (see the [daily routine](#11-daily-routine)).
4. Commit often, in small steps, with clear messages.
5. Push at the end of every work session, otherwise your work exists only on your computer.
6. Never upload passwords, API keys or personal data. GitHub rejects files over **100 MB**: keep large datasets outside the repository (e.g. in the team's shared Drive).
7. If two people work on the same file, agree on who edits which part (see the [example](#15-example-two-people-one-file)). Don't edit the same notebook (`.ipynb`) at the same time: notebook conflicts are hard to fix.
8. Don't delete your branch after a merge: we keep using it.

---

## 10. The GitHub website

The repository page (https://github.com/elenabastianelli/xGOATS):

```text
┌────────────────────────────────────────────────────────────────────┐
│ elenabastianelli / xGOATS   [Private]                         (1)  │
│ Code   Issues   Pull requests   Actions   ...   Settings      (2)  │
├────────────────────────────────────────────────────────────────────┤
│ [ main v ]  6 Branches                   [Go to file] [ Code v ]   │
│    (3)         (4)                                        (6)      │
│ ┌────────────────────────────────────────────────────────────────┐ │
│ │ Last commit: "Add beginner GitHub guide"      [ 2 Commits ] (5)│ │
│ │ LICENSE                                                     (7)│ │
│ │ README.md                                                      │ │
│ └────────────────────────────────────────────────────────────────┘ │
│ README                                                        (8)  │
└────────────────────────────────────────────────────────────────────┘
```

1. **Name and visibility** of the repository.
2. **Tabs:** **Code** (files and history), **Pull requests** (propose, review and merge work), **Issues** (an optional to-do list for the team), **Settings** (owner only).
3. **Branch menu:** shows `main` by default. Select a name to see that person's files.
4. **Branches:** the list of all branches. For each one, GitHub shows how many commits it is **ahead** of `main` (work not merged yet) and **behind** `main` (new work in `main` that the branch doesn't have yet).
5. **Commits:** the history of the selected branch.
6. **Code button:** the link to clone the repository, or **Open with GitHub Desktop**.
7. **Files:** click a file to read it. The pencil icon edits it online: **select your branch first**, otherwise you edit `main`.
8. **README:** the description of the project, shown under the files.

The **bell icon** (top-right) shows your notifications: invitations, review requests, comments.

---

## 11. Daily routine

```mermaid
flowchart TD
    S1["Step 1: Go to your branch<br/>Desktop: Current Branch<br/>Terminal: git switch YourName"] --> S2["Step 2: Get the latest version of your branch<br/>Desktop: Fetch origin / Pull origin<br/>Terminal: git pull"]
    S2 --> S3["Step 3: Bring in the team's work from main<br/>Desktop: Branch → Update from main<br/>Terminal: git pull origin main --no-edit"]
    S3 --> S4["Step 4: Work on your files in VS Code"]
    S4 --> S5["Step 5: Select the changes<br/>Desktop: tick the files<br/>Terminal: git add ."]
    S5 --> S6["Step 6: Commit<br/>Desktop: Summary + Commit to YourName<br/>Terminal: git commit -m 'message'"]
    S6 --> S7["Step 7: Push<br/>Desktop: Push origin<br/>Terminal: git push"]
    S7 -->|"keep working"| S4
```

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

## 12. Pull Requests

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
   │  base: main   <──   compare: Andrew      Able to merge   │
   └──────────────────────────────────────────────────────────┘
       destination         your branch
   ```

2. Write a **title** and a short **description**: what you did and how to check it.
3. Click **Create pull request**.
4. Under **Reviewers** (right column), choose a teammate.
5. After the approval, click **Merge pull request → Confirm merge**.
6. Don't click **Delete branch**.

**Reviewing a teammate's PR:** **Pull requests** tab → open the PR → **Files changed** → comment on the lines if needed → **Review changes** → **Approve** (or **Request changes**) → **Submit review**.

```mermaid
sequenceDiagram
    actor A as Andrew
    participant G as GitHub
    actor T as Teammate
    A->>G: Push the commits of branch Andrew
    A->>G: Open a Pull Request: Andrew into main
    G->>T: Review request
    T->>G: Reads the changes, comments, approves
    A->>G: Merge pull request
    Note over G: main now contains Andrew's work
```

### The states of a Pull Request

```mermaid
flowchart LR
    O["Open"] --> R["In review"]
    R -->|"Request changes"| C["The author fixes the code,<br/>commits and pushes<br/>to the same branch"]
    C -->|"the PR updates automatically"| R
    R -->|"Approve"| M["Merged into main"]
```

You don't need a new Pull Request to fix something: new commits pushed to the same branch **appear in the open PR automatically**.

---

## 13. Getting your teammates' work

When a Pull Request is merged, the work is in `main` but **not in your branch**. Bring it in:

**With GitHub Desktop:** **Branch → Update from main**, then **Push origin**.

**With the terminal:**

```bash
git pull origin main --no-edit
git push
```

```mermaid
gitGraph
    commit id: "Initial commit"
    branch Mila
    commit id: "Mila: clean data"
    checkout main
    branch Flavio
    commit id: "Flavio: new chart"
    checkout main
    merge Flavio
    checkout Mila
    merge main
    commit id: "Mila: keeps working"
```

Flavio's work is merged into `main`. Then Mila updates the `Mila` branch from `main` and gets Flavio's chart too.

Do it at the start of every work session: the more often you update, the fewer conflicts you get.
To just **look** at a teammate's work, use the branch menu on the website (section 10).

---

## 14. Conflicts

When you bring `main` into your branch, Git combines the two versions of each file **by itself**, as long as the changes are in different places. It stops only if both sides changed **the same lines** (or lines right next to each other):

```mermaid
flowchart TD
    Q{"Did both branches change the same lines<br/>(or lines right next to each other)?"}
    Q -->|"No"| A["Git merges automatically.<br/>Nothing to do."]
    Q -->|"Yes"| C["Conflict:<br/>you choose which version to keep"]
```

In case of conflict, Git marks the file like this:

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

**To avoid conflicts:** update from `main` often, tell the team which files and which parts you are working on, and commit in small steps. A complete example is in the next section.

---

## 15. Example: two people, one file

Elena and Mila work **on the same file at the same time**, each on their own branch. This is exactly what happens, step by step.

### The starting point

`main` contains `example.py`, with three empty functions. Both branches are up to date with `main`.

```python
import pandas as pd


def load_data():
    """Load the tracking data."""
    pass


def player_speed():
    """Compute the speed of each player."""
    pass


def pitch_control():
    """Compute the pitch control map."""
    pass
```

They agree: **Elena writes `player_speed`, Mila writes `pitch_control`.**

### The whole story at a glance

```mermaid
sequenceDiagram
    actor E as Elena
    participant G as GitHub
    actor M as Mila
    Note over E,M: Both branches start from the same main
    E->>E: Step 1. Writes player_speed and commits
    M->>M: Step 2. Writes pitch_control and commits
    E->>G: Push branch Elena
    M->>G: Push branch Mila
    E->>G: Step 3. Pull Request Elena into main
    M->>G: Reviews and approves
    Note over G: main now has player_speed
    M->>G: Step 4. Update from main
    G->>M: player_speed
    Note over M: Git combines the two sections automatically
    M->>G: Step 5. Push + Pull Request Mila into main
    E->>G: Reviews and approves
    Note over G: main now has both functions
    E->>G: Step 6. Update from main
    G->>E: pitch_control
    Note over E,M: Everyone has the complete file
```

### Step 1. Elena writes `player_speed` (branch `Elena`)

```diff
-def player_speed():
+def player_speed(distance, time):
     """Compute the speed of each player."""
-    pass
+    return distance / time
```

| GitHub Desktop | Terminal |
|---|---|
| Tick `example.py` → Summary *"Add player speed"* → **Commit to Elena** → **Push origin** | `git add example.py`<br>`git commit -m "Add player speed"`<br>`git push` |

### Step 2. At the same time, Mila writes `pitch_control` (branch `Mila`)

```diff
-def pitch_control():
+def pitch_control(home, away):
     """Compute the pitch control map."""
-    pass
+    return home / (home + away)
```

| GitHub Desktop | Terminal |
|---|---|
| Tick `example.py` → Summary *"Add pitch control"* → **Commit to Mila** → **Push origin** | `git add example.py`<br>`git commit -m "Add pitch control"`<br>`git push` |

Now there are **three different versions** of `example.py`: the original one in `main`, the one with `player_speed` in `Elena`, the one with `pitch_control` in `Mila`. Nobody disturbs anybody.

### Step 3. Elena's Pull Request is merged

Elena opens a Pull Request `Elena` → `main`, Mila reviews it and approves, Elena clicks **Merge pull request**. Now `main` contains `player_speed`.

### Step 4. Mila updates from `main`

| GitHub Desktop | Terminal |
|---|---|
| **Branch → Update from main** | `git pull origin main --no-edit` |

The terminal shows:

```text
Auto-merging example.py
Merge made by the 'ort' strategy.
 example.py | 4 ++--
 1 file changed, 2 insertions(+), 2 deletions(-)
```

**No conflict:** the two changes are in different parts of the file, so Git combines them by itself. Mila's file now contains both functions:

```python
def player_speed(distance, time):
    """Compute the speed of each player."""
    return distance / time


def pitch_control(home, away):
    """Compute the pitch control map."""
    return home / (home + away)
```

Mila clicks **Push origin** (terminal: `git push`).

### Step 5. Mila's Pull Request is merged

Mila opens a Pull Request `Mila` → `main`, Elena reviews it, Mila merges it. Now `main` contains **both functions**.

### Step 6. Elena updates from `main`

Elena clicks **Branch → Update from main** (terminal: `git pull origin main --no-edit`) and gets `pitch_control`. Everyone has the same, complete file.

### What each branch contains, step by step

| After step | `main` | `Elena` | `Mila` |
|---|---|---|---|
| Start | original | original | original |
| 1. Elena commits | original | speed | original |
| 2. Mila commits | original | speed | pitch control |
| 3. Elena's PR merged | speed | speed | pitch control |
| 4. Mila updates from main | speed | speed | speed + pitch control |
| 5. Mila's PR merged | **speed + pitch control** | speed | speed + pitch control |
| 6. Elena updates from main | **speed + pitch control** | **speed + pitch control** | **speed + pitch control** |

The same story as branches:

```mermaid
gitGraph
    commit id: "Add example.py"
    branch Elena
    checkout main
    branch Mila
    checkout Elena
    commit id: "1. Add player speed"
    checkout Mila
    commit id: "2. Add pitch control"
    checkout main
    merge Elena id: "3. Elena PR merged"
    checkout Mila
    merge main id: "4. Mila updates"
    checkout main
    merge Mila id: "5. Mila PR merged"
    checkout Elena
    merge main id: "6. Elena updates"
```

### What if both change the same line? A conflict

Later, both need to load the data. **Without talking to each other**, they both change the same line of `load_data`:

| Elena (branch `Elena`) | Mila (branch `Mila`) |
|---|---|
| `return pd.read_csv("tracking_10hz.csv")` | `return pd.read_csv("tracking_25hz.csv")` |

Elena's Pull Request is merged first. When Mila updates from `main`, Git can't decide which line to keep:

```text
Auto-merging example.py
CONFLICT (content): Merge conflict in example.py
Automatic merge failed; fix conflicts and then commit the result.
```

(GitHub Desktop shows the same thing as a window with the list of files in conflict.)

In VS Code, Mila sees:

```text
def load_data():
    """Load the tracking data."""
<<<<<<< HEAD
    return pd.read_csv("tracking_25hz.csv")
=======
    return pd.read_csv("tracking_10hz.csv")
>>>>>>> origin/main
```

- `HEAD` = Mila's version (the branch Mila is on).
- Below `=======` = the version in `main` (Elena's, already merged).

Mila and Elena agree to use the 10 Hz data. Mila clicks **Accept Incoming Change**, and the file becomes:

```python
def load_data():
    """Load the tracking data."""
    return pd.read_csv("tracking_10hz.csv")
```

Then Mila completes the merge and pushes:

| GitHub Desktop | Terminal |
|---|---|
| Save the file → button at the bottom of the conflicts window to complete the merge → **Push origin** | `git add example.py`<br>`git commit -m "Resolve conflict in load_data"`<br>`git push` |

```mermaid
gitGraph
    commit id: "Complete example.py"
    branch Elena
    checkout main
    branch Mila
    checkout Elena
    commit id: "Load 10 Hz data"
    checkout Mila
    commit id: "Load 25 Hz data"
    checkout main
    merge Elena id: "Elena PR merged"
    checkout Mila
    merge main id: "Conflict resolved" type: HIGHLIGHT
```

### What to take away

- Two people **can** work on the same file at the same time, as long as they change **different parts**: Git merges automatically.
- If they change **the same lines**, there is a conflict. It is not an error: Git just asks you to choose.
- Before starting, **agree on who edits which part**, and update from `main` often.

---

## 16. Example: how this guide was added

This guide was added following the steps above, on the `Elena` branch:

```bash
git switch Elena                            # go to the branch
# write GITHUB_GUIDE.md in VS Code
git status                                  # the new file appears as untracked
git add GITHUB_GUIDE.md                     # stage it
git commit -m "Add beginner GitHub guide"   # commit
git push                                    # upload to GitHub
```

With GitHub Desktop the same steps are: tick `GITHUB_GUIDE.md` → Summary *"Add beginner GitHub guide"* → **Commit to Elena** → **Push origin**.

Then a Pull Request from `Elena` into `main` was opened and merged:

```mermaid
gitGraph
    commit id: "Initial commit"
    branch Elena
    commit id: "Add beginner GitHub guide"
    checkout main
    merge Elena
```

To see it on the website: select the `Elena` branch in the branch menu and click **Commits**.

---

## 17. Practice: your first Pull Request

A safe exercise to try the whole workflow once:

1. Go to your branch and update it (steps 1–3 of the [daily routine](#11-daily-routine)).
2. Create the file `players/YourName.md` (create the `players` folder if it doesn't exist) with one line about yourself.
3. Commit with the message `Add YourName player card` and push.
4. Open a Pull Request into `main`, ask a teammate to review it, then merge it.

Everyone creates a different file, so there are no conflicts.

---

## 18. Troubleshooting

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

## 19. Cheat sheet

### Which action do I need?

```mermaid
flowchart TD
    Q{"What are you doing?"}
    Q -->|"Starting to work"| A1["Go to your branch<br/>Pull origin<br/>Update from main"]
    Q -->|"Finished a small step"| A2["Commit"]
    Q -->|"Stopping for today"| A3["Commit + Push"]
    Q -->|"Work ready for the team"| A4["Push + Pull Request"]
    Q -->|"A teammate's PR was merged"| A5["Update from main + Push"]
```

### Actions and commands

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
