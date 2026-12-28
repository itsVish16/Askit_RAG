# Deploying Askit RAG (Vercel + EC2 `t3.small`)

All heavy services are already managed in the cloud:
- **Vector DB:** Qdrant Cloud (`14,819` vectors)
- **Uploads & Queue:** Amazon S3 + Amazon SQS
- **Models:** Nebius (`Qwen3-Embedding-8B`, `DeepSeek-V4.1-Flash-1017-fast`) + Fireworks (`qwen3-reranker-8b`)

So EC2 only needs to run **FastAPI + SQS Worker + Caddy** (HTTPS), and Vercel hosts **Next.js**.

---

## Step 1 — Create an EC2 IAM Role (no static AWS keys on EC2)

1. AWS Console → **IAM → Roles → Create role**
2. Trusted entity: **AWS service → EC2**
3. Attach your existing **`askit-ingest-policy`**
4. Name it **`askit-ec2-role`** → **Create role**

---

## Step 2 — Launch EC2 `t3.small` (`ap-south-1`)

1. AWS Console → **EC2 → Launch instance**
2. **Name:** `askit-backend`
3. **AMI:** Ubuntu Server 24.04 LTS (64-bit x86)
4. **Instance type:** `t3.small` (2 vCPU, 2 GB RAM)
5. **Key pair:** create or select your `.pem` key
6. **Network / Security Group:** allow inbound:
   - `SSH (22)` → **My IP**
   - `HTTP (80)` → `0.0.0.0/0`
   - `HTTPS (443)` → `0.0.0.0/0`
   *(Keep port `8000` closed — Caddy handles HTTPS cleanly on `443`.)*
7. **Storage:** `20 GB gp3`
8. **Advanced details → IAM instance profile:** select **`askit-ec2-role`**
9. **Launch instance** and note the **Public IPv4 address** (e.g. `13.232.10.20`).
   - Your free automatic HTTPS hostname is **`13.232.10.20.sslip.io`**.

---

## Step 3 — Install Docker & Start Backend on EC2

SSH into your instance:
```bash
ssh -i your-key.pem ubuntu@YOUR_EC2_IP
```

Install Docker + Compose and clone the repo:
```bash
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker ubuntu
exit
```

Reconnect via SSH, then clone and deploy:
```bash
git clone -b clean-start https://github.com/itsVish16/Askit_RAG.git
cd Askit_RAG
cp backend/.env.example backend/.env
nano backend/.env
```

Set these values inside `backend/.env` (leave `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` **blank** — EC2 uses `askit-ec2-role` automatically!):
```env
ENV=prod
JWT_SECRET=PASTE_A_64_CHAR_RANDOM_HEX_SECRET
JWT_EXPIRE_HOURS=168
CORS_ORIGINS=http://localhost:3000

LLM_PROVIDER=cloud
NEBIUS_API_KEY=your-nebius-key
NEBIUS_BASE_URL=https://api.tokenfactory.eu-south1.nebius.com/v1/
NEBIUS_MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1017-fast
NEBIUS_JUDGE_MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1017-fast

EMBEDDING_PROVIDER=nebius
NEBIUS_EMBED_BASE_URL=https://api.tokenfactory.eu-north1.nebius.com/v1/
EMBEDDING_MODEL_NAME=Qwen/Qwen3-Embedding-8B
EMBEDDING_DIM=4096

RERANKER_MODE=fireworks
FIREWORKS_API_KEY=your-fireworks-key
FIREWORKS_RERANK_MODEL=accounts/fireworks/models/qwen3-reranker-8b

QDRANT_URL=https://YOUR-CLUSTER.aws.cloud.qdrant.io
QDRANT_API_KEY=your-qdrant-key
QDRANT_COLLECTION=financebench_full150_qwen3

AWS_REGION=ap-south-1
S3_BUCKET=your-s3-bucket-name
S3_PREFIX=uploads
S3_PRESIGN_EXPIRES=300
SQS_QUEUE_URL=https://sqs.ap-south-1.amazonaws.com/YOUR_ACCOUNT_ID/your-queue-name
LANGFUSE_ENABLED=false
```

Start the stack (replace `YOUR_EC2_IP`):
```bash
API_DOMAIN=YOUR_EC2_IP.sslip.io docker compose -f docker-compose.prod.yml up -d --build
```

Verify:
```bash
curl https://YOUR_EC2_IP.sslip.io/api/ready
```

---

## Step 4 — Deploy Frontend to Vercel (Free)

1. Go to [vercel.com/new](https://vercel.com/new) and import `itsVish16/Askit_RAG` (branch `clean-start` or `main` after merging).
2. Set **Root Directory** → `frontend`.
3. Add server-only Environment Variable (keeps your EC2 IP hidden from the browser and eliminates CORS errors):
   - `BACKEND_URL` = `https://YOUR_EC2_IP.sslip.io`
4. Click **Deploy** and copy your Vercel URL (e.g. `https://askit-rag.vercel.app`).

---

## Step 5 — Final CORS Whitelist (Important!)

1. **EC2 `backend/.env`:** update `CORS_ORIGINS`:
   ```env
   CORS_ORIGINS=https://askit-rag.vercel.app,http://localhost:3000
   ```
   Then restart API:
   ```bash
   API_DOMAIN=YOUR_EC2_IP.sslip.io docker compose -f docker-compose.prod.yml restart api
   ```
2. **S3 bucket → Permissions → CORS:** add your Vercel URL to `AllowedOrigins`:
   ```json
   [
     {
       "AllowedOrigins": ["https://askit-rag.vercel.app", "http://localhost:3000"],
       "AllowedMethods": ["PUT", "HEAD"],
       "AllowedHeaders": ["Content-Type"],
       "ExposeHeaders": ["ETag"],
       "MaxAgeSeconds": 3000
     }
   ]
   ```

*(Bonus: generate a strong `JWT_SECRET` on EC2 with `openssl rand -hex 32`.)*
