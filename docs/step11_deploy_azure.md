# Step 11: Put it online with Azure

## What we do
Run the API and the chat page on **Azure Container Apps**, with the vector database on **Qdrant Cloud** and
the LLM on **Azure OpenAI**. Result: a link a recruiter can open.

```
Recruiter ──> chat page (Container App) ──> API (Container App) ──┬─> Qdrant Cloud (free 1 GB cluster)
                                                                  └─> Azure OpenAI (or backup LLM)
```

## Why these choices
| Choice | Why |
|---|---|
| **Container Apps** | Runs our Docker images without managing servers. **Scales to zero**: when nobody uses it, it sleeps and costs (almost) nothing. |
| **Qdrant Cloud free tier** | Free forever 1 GB cluster, no credit card. Our 2,051 vectors need about 15 MB. A database in a container that sleeps would lose its data. |
| **Images from GitHub (ghcr.io)** | GitHub Actions already builds them (Step 10); public images are free. No paid Azure registry needed. |
| **One resource group** | Everything in one "folder": one command deletes it all. |

## Cost (with your $100 student credit)
- Container Apps free grant every month: 180,000 vCPU-seconds, 360,000 GiB-seconds, 2 million requests.
  The API uses 2 vCPUs + 4 GiB only while awake, so about **25 awake hours per month are free**.
- Qdrant Cloud: free tier. Azure OpenAI: pay per token (cents for a demo).
- **Set a budget alert** (below) so you get an e-mail before you spend too much.
- **Downside of scale to zero:** the first visit after a break takes 2–5 minutes (the app wakes up and loads
  the models). Tell recruiters, or add a short note on the chat page.

## Steps
1. **Qdrant Cloud:** sign up at https://cloud.qdrant.io (free, no card) → create a **Free** cluster in a
   European region → copy the **cluster URL** and create an **API key**.
2. **Upload your chunks to Qdrant Cloud** (from your laptop, PowerShell):
   ```
   $env:QDRANT_URL = "https://YOUR-CLUSTER.cloud.qdrant.io:6333"
   $env:QDRANT_API_KEY = "YOUR-QDRANT-KEY"
   python -m src.index_qdrant
   Remove-Item Env:QDRANT_URL, Env:QDRANT_API_KEY
   ```
3. **Azure OpenAI:** Azure portal → create **Azure OpenAI** (or a **Microsoft Foundry** resource) in e.g. Sweden
   Central → **Deploy a model**, e.g. `gpt-5.4-mini` (check what is available to you) → copy endpoint + key.
   - If you get "insufficient quota" or "RequestDisallowedByAzure": student subscriptions sometimes have no
     Azure OpenAI access. Use the backup: a free Groq key with `CLOUD_LLM_PROVIDER=openai_compatible`.
4. **Fill in `.env`:** `QDRANT_CLOUD_URL`, `QDRANT_CLOUD_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`,
   `AZURE_OPENAI_DEPLOYMENT`. For GPT-5 models, leave `LLM_TEMPERATURE=` empty.
5. **Make the GitHub images public:** GitHub → your profile → Packages → `eu-law-rag-api` → Package settings →
   Change visibility → Public. The same for `eu-law-rag-ui`.
6. **Install the Azure CLI** and log in: `winget install Microsoft.AzureCLI`, then (new PowerShell) `az login`.
7. **Run the script:** `.\deploy\azure_deploy.ps1 -GithubUser YOUR-GITHUB-NAME`
8. **Budget alert:** Azure portal → Cost Management → Budgets → Add → $20 per month → e-mail alerts at 50 %, 80 %, 100 %.
9. **Test** the chat page link. When you are done showing it: `az group delete --name eu-law-rag-rg`.

## Optional: Azure AI Search instead of Qdrant
Azure's own search service can also do vector + keyword search. It would replace Qdrant Cloud, but its free tier
is small and it needs code changes in `src/vector_db.py`. Keep Qdrant unless a job ad asks for Azure AI Search.

## Files
| File | What it does |
|---|---|
| `deploy/azure_deploy.ps1` | creates everything on Azure with the Azure CLI |
| `.env.example` | the cloud settings (`QDRANT_CLOUD_*`, `AZURE_OPENAI_*`, `CLOUD_LLM_PROVIDER`) |
