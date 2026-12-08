# Step 11: put the assistant online with Azure Container Apps.
#
# Before you run this, read docs/step11_deploy_azure.md. You need:
#   - the Azure CLI (az), logged in:            az login
#   - your images on GitHub (made by GitHub Actions in Step 10, set to "Public")
#   - a Qdrant Cloud cluster with your chunks in it (URL + API key)
#   - an LLM in the cloud: Azure OpenAI (endpoint, key, deployment name)
#     or the backup "openai_compatible" option (e.g. Groq)
#
# Run it in PowerShell from the project folder:
#   .\deploy\azure_deploy.ps1 -GithubUser "your-github-name"
#
# Everything is created in ONE resource group, so you can delete it all with one command:
#   az group delete --name eu-law-rag-rg

param(
    [Parameter(Mandatory = $true)] [string] $GithubUser,
    [string] $ResourceGroup = "eu-law-rag-rg",
    [string] $Location = "germanywestcentral",   # if Azure says "not allowed", try "swedencentral" or "westeurope"
    [string] $Environment = "eu-law-rag-env"
)
$ErrorActionPreference = "Stop"
$owner = $GithubUser.ToLower()

# ---- Read the secrets from your .env file (they are never written into this script) ----
$settings = @{}
foreach ($line in Get-Content .env) {
    if ($line -match "^\s*([A-Z_]+)\s*=\s*(.*)$") {
        $settings[$Matches[1]] = $Matches[2].Trim().Trim('"')
    }
}
function Need($name) {
    if (-not $settings[$name]) { throw "Please set $name in your .env file first (see docs/step11_deploy_azure.md)" }
    return $settings[$name]
}
$qdrantUrl = Need "QDRANT_CLOUD_URL"
$qdrantKey = Need "QDRANT_CLOUD_API_KEY"
$provider = if ($settings["CLOUD_LLM_PROVIDER"]) { $settings["CLOUD_LLM_PROVIDER"] } else { "azure" }

if ($provider -eq "azure") {
    $llmEnv = @(
        "LLM_PROVIDER=azure",
        "AZURE_OPENAI_ENDPOINT=$(Need 'AZURE_OPENAI_ENDPOINT')",
        "AZURE_OPENAI_DEPLOYMENT=$(Need 'AZURE_OPENAI_DEPLOYMENT')",
        "AZURE_OPENAI_API_VERSION=$(if ($settings['AZURE_OPENAI_API_VERSION']) { $settings['AZURE_OPENAI_API_VERSION'] } else { '2024-10-21' })",
        "AZURE_OPENAI_API_KEY=secretref:llm-key"
    )
    $llmKey = Need "AZURE_OPENAI_API_KEY"
} else {
    $llmEnv = @(
        "LLM_PROVIDER=openai_compatible",
        "OPENAI_BASE_URL=$(Need 'OPENAI_BASE_URL')",
        "OPENAI_MODEL=$(Need 'OPENAI_MODEL')",
        "OPENAI_API_KEY=secretref:llm-key"
    )
    $llmKey = Need "OPENAI_API_KEY"
}
# LLM_TEMPERATURE: empty for GPT-5 models (they only allow their default temperature)
if ($settings["LLM_TEMPERATURE"]) { $llmEnv += "LLM_TEMPERATURE=$($settings['LLM_TEMPERATURE'])" }
else { $llmEnv += "LLM_TEMPERATURE=default" }

Write-Host "`n1/5 Preparing Azure (extensions and providers) ..."
az extension add --name containerapp --upgrade --only-show-errors
az provider register --namespace Microsoft.App --wait
az provider register --namespace Microsoft.OperationalInsights --wait

Write-Host "2/5 Creating resource group $ResourceGroup in $Location ..."
az group create --name $ResourceGroup --location $Location --output none

Write-Host "3/5 Creating the Container Apps environment (takes a few minutes) ..."
az containerapp env create --name $Environment --resource-group $ResourceGroup --location $Location --output none

Write-Host "4/5 Starting the API (2 CPUs, 4 GB memory, sleeps when nobody uses it) ..."
az containerapp create `
    --name eu-law-api --resource-group $ResourceGroup --environment $Environment `
    --image "ghcr.io/$owner/eu-law-rag-api:latest" `
    --target-port 8000 --ingress external `
    --cpu 2 --memory 4Gi --min-replicas 0 --max-replicas 1 `
    --secrets "qdrant-key=$qdrantKey" "llm-key=$llmKey" `
    --env-vars "QDRANT_URL=$qdrantUrl" "QDRANT_API_KEY=secretref:qdrant-key" $llmEnv `
    --output none
$apiHost = az containerapp show --name eu-law-api --resource-group $ResourceGroup `
    --query properties.configuration.ingress.fqdn --output tsv

Write-Host "5/5 Starting the chat page ..."
az containerapp create `
    --name eu-law-ui --resource-group $ResourceGroup --environment $Environment `
    --image "ghcr.io/$owner/eu-law-rag-ui:latest" `
    --target-port 8501 --ingress external `
    --cpu 0.5 --memory 1Gi --min-replicas 0 --max-replicas 1 `
    --env-vars "API_URL=https://$apiHost" `
    --output none
$uiHost = az containerapp show --name eu-law-ui --resource-group $ResourceGroup `
    --query properties.configuration.ingress.fqdn --output tsv

Write-Host "`nDone!"
Write-Host "  API test page: https://$apiHost/docs"
Write-Host "  Chat page:     https://$uiHost"
Write-Host "The first visit can take 2-5 minutes: the app wakes up and loads the AI models."
Write-Host "Delete everything later with:  az group delete --name $ResourceGroup"
