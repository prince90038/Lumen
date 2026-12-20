# Lumen — Deployment Guide (Docker + AWS)

Complete step-by-step record of how **Lumen** was containerized with **Docker Desktop**, pushed to **Amazon ECR**, and deployed to **Amazon ECS Express Mode** in **`ap-south-1` (Asia Pacific — Mumbai)**.

> **Security note:** Replace placeholders like `<ACCOUNT_ID>` and `<YOUR_GOOGLE_API_KEY>` with your own values. Never commit `.env`, API keys, or AWS access keys to Git.

---

## Architecture Overview

```mermaid
flowchart LR
    U["Users (Multiple Browsers)"] -->|HTTPS| ALB["Application Load Balancer (Express Mode)"]
    ALB -->|":8501"| ECS["AWS Fargate Task (lumen container)"]
    ECR["Amazon ECR (lumen:latest)"] -.->|"pull image"| ECS
    ECS -->|"API calls"| G["Google Gemini API"]
    ECS -->|"logs"| CW["CloudWatch Logs"]
    ECS -->|"local SQLite\n(scoped by browser cookie)"| DB["/app/data/checkpoints.db"]
```

> **Why ECS Express Mode instead of AWS App Runner?**
> Starting **April 30, 2026**, AWS App Runner stopped accepting new customers. **Amazon ECS Express Mode** is AWS's official replacement — it provisions Fargate, an ALB, HTTPS, and CloudWatch Logs from a single-page setup.

---

## 1. Files Created & Updated for Deployment

| File | Purpose |
| :--- | :--- |
| [`Dockerfile`](Dockerfile) | Builds a `python:3.12-slim` image, caches `pip install -r requirements.txt`, copies `app.py` and `src/`, exposes `8501`, and runs Streamlit headless on `0.0.0.0:${PORT}`. |
| [`.dockerignore`](.dockerignore) | Excludes `.env`, `.env.*`, `data/`, `*.db*`, `.venv/`, `__pycache__/`, `.git/`, and IDE files so secrets and local chat history are never baked into the image. |
| [`requirements.txt`](requirements.txt) | Added `streamlit-cookies-controller>=0.0.4` for persistent browser cookies. |
| [`src/memory.py`](src/memory.py) | Added `make_scoped_thread_id`, `thread_belongs_to`, and `short_thread_label`, and scoped `list_threads()` / `delete_thread()` by `owner_id` so different browsers don't see or delete each other's chats. |
| [`app.py`](app.py) | Reads a browser UUID from `st.context.cookies` and persists a 1-year `lumen_user_id` cookie via `CookieController` (auto-enabling `secure=True` over HTTPS / ALB `x-forwarded-proto`). |

---

## 2. Build & Test Locally with Docker Desktop (Windows PowerShell)

Make sure **Docker Desktop** is running.

> **Windows PATH note:** If `docker` or `docker-credential-desktop` isn't found in your terminal, prepend Docker Desktop's bin directory:
> ```powershell
> $env:PATH = "C:\Program Files\Docker\Docker\resources\bin;" + $env:PATH
> ```

```powershell
# Check Docker engine is running
docker info --format "{{.ServerVersion}}"

# Build the image
docker build -t lumen:latest .

# Run locally (injects .env at runtime and mounts local data/ for SQLite persistence)
docker run -d `
  --name lumen `
  -p 8501:8501 `
  --env-file .env `
  -v "${PWD}/data:/app/data" `
  lumen:latest

# Check logs and health endpoint
docker logs lumen
Invoke-WebRequest -Uri "http://localhost:8501/_stcore/health" -UseBasicParsing

# Verify cookie helper inside the image (optional sanity check)
docker run --rm lumen:latest python -c "from streamlit_cookies_controller import CookieController; print('IMPORT OK')"

# Stop & remove local test container when done
docker rm -f lumen
```

Open **http://localhost:8501** in your browser to test.

---

## 3. AWS CLI & IAM Setup

### Install AWS CLI v2 (Windows)
```powershell
winget install Amazon.AWSCLI
```
*(Restart your terminal afterwards so `aws` is on `PATH`. If needed in the same session, prepend `$env:LOCALAPPDATA\Programs\Amazon\AWSCLIV2` to `$env:PATH`.)*

### Create IAM Deployer User (AWS Console)
1. **IAM → Users → Create user** (e.g., `lumen-deployer`).
2. Attach policy **`AmazonEC2ContainerRegistryPowerUser`**.
3. Open the user → **Security credentials → Create access key → Command Line Interface (CLI)**.

### Configure & Verify Locally
```powershell
aws configure
# AWS Access Key ID:     <your access key>
# AWS Secret Access Key: <your secret key>
# Default region name:   ap-south-1
# Default output format: json

aws sts get-caller-identity
aws configure get region
```

> **Note:** `AmazonEC2ContainerRegistryPowerUser` allows listing, pulling, and pushing images, but does **not** include `ecr:CreateRepository`. Create the repository once in the AWS Console (next step) to keep permissions least-privilege.

---

## 4. Push the Docker Image to Amazon ECR

### Create the Repository (One-Time, AWS Console)
1. Open **Amazon ECR** in region **`ap-south-1` (Asia Pacific — Mumbai)**.
2. Click **Create repository**.
3. **Visibility:** `Private`
4. **Repository name:** `lumen`
5. Click **Create**.

### Authenticate, Tag & Push (PowerShell)
```powershell
# Include AWS CLI & Docker Desktop if not already on PATH
$env:PATH = "$env:LOCALAPPDATA\Programs\Amazon\AWSCLIV2;C:\Program Files\Docker\Docker\resources\bin;" + $env:PATH

# Confirm repository URI
aws ecr describe-repositories `
  --repository-names lumen `
  --region ap-south-1 `
  --query "repositories[0].repositoryUri" `
  --output text

# Log Docker Desktop into ECR
aws ecr get-login-password --region ap-south-1 | `
  docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com

# Tag & push
docker tag lumen:latest <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com/lumen:latest
docker push <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com/lumen:latest
```

---

## 5. Deploy on Amazon ECS Express Mode (`ap-south-1`)

1. Open **Amazon ECS Console** (region **`ap-south-1`**) → **Express mode** → **Create**.
2. **Main settings:**
   - **Image URI:** `<ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com/lumen:latest` *(or select the latest digest via **Browse ECR images**)*
   - **Private registry authentication:** Unchecked *(same-account Amazon ECR)*
   - **CPU architecture:** `x86_64`
   - **Task execution role:** `Create new role` (`ecsTaskExecutionRole`)
   - **Infrastructure role:** `Create new role` (`ecsInfrastructureRoleForExpressServices`)
3. Expand **Additional configurations – optional**:
   - **Name:** `lumen`
   - **Container port:** `8501`
   - **Health check path:** `/_stcore/health`
   - **Environment variables:**
     - `GOOGLE_API_KEY` = `<YOUR_GOOGLE_API_KEY>` *(for production, store in **AWS Secrets Manager** and choose it as value source instead of plain text)*
     - `GEMINI_MODEL` = `gemini-2.5-flash`
   - **Command:** Leave blank *(uses `CMD` from `Dockerfile`)*
   - **Task role:** Leave blank *(app code doesn't call AWS APIs)*
   - **Compute:** `0.25 vCPU` / `0.5 GB` or `1 GB` *(recommended to minimize cost vs. `1 vCPU / 2 GB`)*
   - **Auto scaling:** Min tasks = `1`, Max tasks = `1` *(keeps all requests on the same SQLite instance)*
   - **Networking:** Leave default (`Customise networking configurations` unchecked)
4. Click **Create** and wait ~3–5 minutes for the HTTPS URL to come live.

---

## 6. Updating the Deployed App Later

```powershell
# 1. Rebuild & push the new image
$env:PATH = "$env:LOCALAPPDATA\Programs\Amazon\AWSCLIV2;C:\Program Files\Docker\Docker\resources\bin;" + $env:PATH

docker build -t lumen:latest .
aws ecr get-login-password --region ap-south-1 | `
  docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com
docker tag lumen:latest <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com/lumen:latest
docker push <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com/lumen:latest
```

2. Open **ECS Console (`ap-south-1`) → Express mode → `lumen` → Update**.
3. If your service is pinned to an older `@sha256:...` digest, select the **new digest** (or switch to `:latest`) via **Browse ECR images**, then click **Update / Deploy**.

---

## 7. Known Limitations & Next Upgrades

- **Ephemeral SQLite on Fargate:** Chat history is isolated per browser (via the `lumen_user_id` cookie), so different browsers never see each other's chats and refreshes keep history *while the task is running*. However, restarting or redeploying the container resets `/app/data/checkpoints.db`.
  - *Upgrade path:* Swap `SqliteSaver` in `src/memory.py` for `PostgresSaver` (`langgraph-checkpoint-postgres`) backed by **RDS PostgreSQL** or a managed Postgres (Neon/Supabase).
- **No user login / rate limiting:** Anyone with the public URL can chat using your Gemini API key quota.
  - *Upgrade path:* Add Streamlit OIDC login (`st.login()`) with Google Sign-In and scope `thread_id`s by `st.user.email`.
- **Secrets Manager:** Move `GOOGLE_API_KEY` from a plain text env var into **AWS Secrets Manager**.

---

## 8. AWS Services Used & Cost Summary

| Service / Resource | Purpose | Costs Money? | Notes |
| :--- | :--- | :---: | :--- |
| **IAM** (`lumen-deployer`, roles) | CLI deploy access + ECS roles | **Free** | Always free. |
| **AWS CLI** | Local tool to push to ECR | **Free** | Runs locally. |
| **Amazon ECR** (`lumen`) | Private Docker image storage | **Free / Pennies** | 500 MB/mo free for 12 months on eligible accounts; ~$0.10/GB-mo after. |
| **ECS Express Mode** (feature) | One-page deployment orchestrator | **Free** | No surcharge; you pay for underlying resources below. |
| **AWS Fargate** (1 task, `x86_64`) | Runs the container 24/7 | **Yes** | Billed per second for vCPU + memory. |
| **Application Load Balancer (ALB)** | HTTPS endpoint & health checks | **Yes** | Fixed hourly charge 24/7 + small traffic charge (usually largest fixed cost). |
| **Public IPv4 (VPC)** | ALB / task public IPv4 address(es) | **Yes** | $0.005/hr (~$3.60/mo) per active IPv4 unless covered by Free Tier. |
| **CloudWatch Logs** | Container stdout/stderr logs | **Free / Pennies** | First 5 GB/mo ingestion & storage in Always Free tier. |

*(Outside AWS: **GitHub** and **Docker Desktop** are free; **Gemini API** usage is billed separately in [Google AI Studio](https://aistudio.google.com/).)*

### How to Monitor Costs & Active Resources
- **Billing & Cost Management → Bills:** Current month's spend by service (takes up to 24 hours for new resources).
- **Cost Explorer:** Set **Granularity: Daily** and **Group by: Service**.
- **Budgets → Create budget:** Set a free monthly email alert (e.g., `$5` or `$10`).
- **Resource Groups & Tag Editor → Tag Editor:** Select `ap-south-1` (or `All regions`) and `All supported resource types` → **Search resources** to list every active AWS resource.

### How to Stop Ongoing Charges
1. Go to **ECS Console (`ap-south-1`) → Express mode → `lumen` → Delete**.
2. Confirm the load balancer is gone under **EC2 → Load Balancers**.
3. Optionally delete old untagged images in **ECR → `lumen`** (keeping `:latest` lets you redeploy anytime for pennies/free).

---

## 9. Security Checklist

- [ ] Store `GOOGLE_API_KEY` in **AWS Secrets Manager** instead of plain text environment variables.
- [ ] Rotate `GOOGLE_API_KEY` immediately if it was ever shared or shown in a screenshot.
- [ ] Keep `lumen-deployer` scoped to least privilege (do not use root account access keys).
- [ ] Add a monthly **AWS Budget alert**.
- [ ] Add authentication before sharing the public URL widely.
