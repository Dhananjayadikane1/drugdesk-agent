# How to run, pause and restart DrugDesk

Three ways to run it. Pick one:

| Option | Best for | Who can open it |
|---|---|---|
| **A. On your own PC** | demos, development | you (and people on your Wi-Fi with *Share*) |
| **B. Docker** | any computer or server with Docker | anyone who can reach that machine |
| **C. AWS EC2** | an always-on public link | anyone with the link |

You need a free LLM key from https://console.groq.com/keys for every option. **Never share it or commit it.**

---

## A. On your own PC (Windows)

### One-time setup (about 10 minutes)

Needs Python 3.11+ and Git. Open PowerShell:

```powershell
git clone https://github.com/Dhananjayadikane1/drugdesk-agent
cd drugdesk-agent
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
notepad .env                      # replace your_key_here with your Groq key, save, close
```

Build the patient-review database (download about 40 MB, takes about 1 minute):

```powershell
curl.exe -L -o drugs.zip https://archive.ics.uci.edu/ml/machine-learning-databases/00462/drugsCom_raw.zip
mkdir data; tar -xf drugs.zip -C data
.venv\Scripts\python load_reviews.py data      # -> "loaded 215,063 reviews ... into reviews.db"
```

Optional check: `.venv\Scripts\python -m pytest -q` should report all tests passed.

The first time you run it, the router model (Qwen2.5-0.5B, about 1 GB) downloads automatically. After that it starts in about 30 seconds.

### Run it

| What you want | Do this |
|---|---|
| Use it yourself, in its own window | double-click **`DrugDesk.bat`** |
| Show it to people on the same Wi-Fi | double-click **`Share DrugDesk.bat`**. It prints a link like `http://192.168.x.x:8000` that others open on their phone or laptop. If Windows Firewall asks, allow Python on **Private** networks. |
| Use it in your browser | `.venv\Scripts\python api.py`, which opens http://localhost:8000 |

Wait for **"All systems ready"** at the bottom of the sidebar, then ask a question.

### Pause / stop it

- Close the DrugDesk window, or close the black console window, or press **Ctrl+C** in it.
- Nothing keeps running and nothing costs money. Your chats are kept in `history.db`.

### Start it again

Double-click `DrugDesk.bat` (or `Share DrugDesk.bat`) again. Setup is only needed once. Your history is still there.

---

## B. Docker (any machine)

```bash
docker build -t drugdesk .          # one time, about 10 min; builds the review DB and downloads the model inside
docker run -d --name drugdesk --restart unless-stopped --env-file .env \
  -e HISTORY_DB=/data/history.db -v drugdesk-data:/data -p 8000:8000 drugdesk
```

Open http://localhost:8000, or `http://<server-ip>:8000` on a server.

| Action | Command |
|---|---|
| Pause | `docker stop drugdesk` |
| Run again | `docker start drugdesk` |
| See logs | `docker logs -f drugdesk` |
| Update to the latest code | `git pull && docker build -t drugdesk . && docker rm -f drugdesk`, then the `docker run` line above |
| Remove completely | `docker rm -f drugdesk && docker volume rm drugdesk-data` |

The `-v drugdesk-data:/data` part keeps chat history when the container is replaced.

---

## C. AWS EC2 (always-on link)

An instance **keeps running, and keeps being billed, until you stop it**, even when your laptop is off.

### Pause (stop billing for compute)
AWS Console → EC2 → Instances → select it → **Instance state → Stop**.
The disk is kept, and only a small amount is charged for storage.

### Run again
1. EC2 → select it → **Instance state → Start**.
2. Copy the new **Public IPv4 address**. It changes after every stop/start unless you attach an Elastic IP.
3. If the container was started with `--restart unless-stopped`, the app comes back by itself. Otherwise SSH in and start it:
   ```bash
   ssh -i path/to/your-key.pem ubuntu@<new-ip>      # Amazon Linux images use ec2-user@ instead of ubuntu@
   docker start drugdesk
   ```
4. Open `http://<new-ip>:8000`. Port 8000 must be allowed in the instance's security group.

### Turn it off for good
EC2 → select it → **Instance state → Terminate**. Then delete its key pair (EC2 → Key Pairs) and any Elastic IP.
An Elastic IP that isn't attached to a running instance is billed.

---

## Troubleshooting

| You see | Fix |
|---|---|
| "Some checks failing" or a red item in **System status** | That page names the missing piece: the `.env` key, `reviews.db`, or the `router-lora` folder |
| "Ready · warming up model" | Wait 30–60 s; the model is loading |
| Answers are slow or show a 429 error | Groq free-tier rate limit. Wait a minute; the app retries automatically |
| Others can't open the share link | Use `Share DrugDesk.bat` (not `DrugDesk.bat`), stay on the same Wi-Fi, and allow Python in the firewall. Some office or guest Wi-Fi blocks devices from reaching each other; a phone hotspot works |
| `.venv` missing | Run the one-time setup above |
| Port 8000 busy | `.venv\Scripts\python api.py --port 8001` |
