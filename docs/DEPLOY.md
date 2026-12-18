# Deploy FraudLens for free (Oracle Cloud Always Free)

The whole system (Kafka, Spark, Redis, Postgres, Grafana, Go ingest, scorer, graph job and a
simulator that streams traffic forever) runs on one free ARM virtual machine. Visitors only
see the Grafana dashboard. Every other service is reachable only from inside the machine.

> Free-tier terms change. Check Oracle's current Always Free limits before you create anything,
> and only pick shapes marked **"Always Free-eligible"**.

---

## 1. Create the account
1. Sign up at **cloud.oracle.com**, choosing the **Free Tier**. A credit or debit card is used to verify
   your identity. Always Free resources are not charged.
2. Pick a **home region** close to you (e.g. India West - Mumbai, or India South - Hyderabad).
   **It can't be changed later.**

## 2. Create the virtual machine
**Compute → Instances → Create instance**
- **Image:** Canonical **Ubuntu 22.04** (or 24.04)
- **Shape:** *Change shape* → **Ampere** → **VM.Standard.A1.Flex** → **4 OCPU, 24 GB RAM**
  (the minimum that works well is 2 OCPU / 12 GB)
- **Networking:** keep the defaults, and make sure **"Assign a public IPv4 address"** is on
- **SSH keys:** *Generate a key pair for me* → **download the private key** (e.g. `fraudlens.key`)
- Boot volume: the default size (about 47 GB) is enough

If you see **"Out of capacity"**, try another *availability domain* in the same screen, or retry
later. Free ARM capacity is sometimes busy.

## 3. Open port 3000 (two places)
1. **Oracle firewall:** Instance page → *Subnet* link → *Security Lists* → *Default Security List* →
   **Add Ingress Rule**: Source CIDR `0.0.0.0/0`, IP protocol **TCP**, destination port **3000**.
2. **Ubuntu's own firewall** (Oracle's Ubuntu images block ports by default). Do this after step 4.

## 4. Connect and install Docker
From Windows PowerShell:
```powershell
ssh -i C:\path\to\fraudlens.key ubuntu@YOUR_PUBLIC_IP
```
On first connect, type `yes`. If Windows complains about key permissions, right-click the key →
Properties → Security → Advanced → disable inheritance and leave only your own user.

On the server:
```bash
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 3000 -j ACCEPT
sudo netfilter-persistent save
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker ubuntu
exit
```
Then reconnect with the same `ssh` command, so the docker group applies.

## 5. Start FraudLens
```bash
git clone https://github.com/YOUR-USERNAME/fraudlens.git
cd fraudlens
echo "GRAFANA_ADMIN_PASSWORD=choose-a-strong-password" > infra/.env
docker compose -f infra/docker-compose.yml --profile app --profile spark up -d --build
```
The first start builds the images and trains the models (about 10–20 minutes on ARM). Follow along with:
```bash
docker compose -f infra/docker-compose.yml --profile app --profile spark ps
docker logs -f fl-model-init      # trains models once, then exits with code 0
docker logs -f fl-spark           # wait for "streaming queries started"
docker logs -f fl-simulator       # "sent 10,000/..." lines
```

## 6. Open the dashboard
**http://YOUR_PUBLIC_IP:3000**. The FraudLens dashboard is the home page. Visitors are read-only.
Log in as `admin` with your password to edit. Panels fill in about 5 minutes after the simulator starts.

The simulator loops forever (a fresh hour of traffic each round), and the graph job deletes data
older than 3 hours, so the disk stays small. Every service restarts automatically after a reboot.

## Useful commands
```bash
# LLM agent report (mock LLM - no GPU or model download needed)
docker compose -f infra/docker-compose.yml run --rm scorer python -m agent.investigator --latest-flagged --llm mock

# update after you push new code to GitHub
git pull && docker compose -f infra/docker-compose.yml --profile app --profile spark up -d --build

# stop / start everything (keeps data and Kafka topics)
docker compose -f infra/docker-compose.yml --profile app --profile spark stop
docker compose -f infra/docker-compose.yml --profile app --profile spark start
```

## Security checklist
- Only port **3000** is open. Kafka, Redis, Postgres, Prometheus and ingest bind to `127.0.0.1`.
- Change the Grafana admin password (step 5). Anonymous visitors can only view.
- Never commit `infra/.env` (it's in `.gitignore`).
- Keep the VM updated now and then: `sudo apt update && sudo apt upgrade -y`.
