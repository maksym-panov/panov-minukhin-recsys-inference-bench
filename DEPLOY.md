# Deploying the model on a cloud platform

Every platform below runs **the same container image** built from `serving/`. Only Lambda uses a variant (`serving/Dockerfile.lambda`) that adds the AWS Lambda Web Adapter. After deployment you describe the endpoint in a target file (`targets/*.json`), set the environment variables it references, and run the benchmark:

```bash
export EC2_HOST=203.0.113.10
python -m bench check --target targets/aws-ec2.json
python -m bench run   --target targets/aws-ec2.json --mode stationary
python -m bench run   --target targets/aws-ec2.json --mode bursty
python -m bench summarize
```

**Verification status.** The AWS steps below were run end-to-end on 1 December 2026 in eu-central-1 with this image: EC2 c6i.xlarge, a SageMaker ml.c5.xlarge real-time endpoint, and Lambda 1024 MB through both the Invoke API and a Function URL. The Google Cloud and Azure steps follow the documented container contracts of those platforms, and the routes and environment variables they use were tested locally; they have not been run on those clouds.

**Where to run the client.** Latency includes the network between the client and the endpoint. For comparable numbers, run the client on a VM in the same region as the endpoint. Compare platforms by `server_ms` when you want pure compute time.

**Stop what you start.** Every always-on option below bills per hour until you delete it.

## Build and push the image

Build for the CPU architecture of the target. Most managed services default to x86_64:

```bash
docker buildx build --platform linux/amd64 --provenance=false -f serving/Dockerfile -t recsys-proxy:1.0 --load .
```

Run the commands from the repository root: the build context must contain both `serving/` and `model/`. `--provenance=false` keeps a plain image manifest; SageMaker and Lambda reject the OCI image index that buildx produces otherwise. Then tag and push the image to the registry of your platform (ECR, Artifact Registry or ACR).

Image contract:
* port `8080`, or `$PORT`, or `$AIP_HTTP_PORT`;
* health: `GET /ping`, `/health`, `/healthz`, or `$HEALTH_ROUTE` / `$AIP_HEALTH_ROUTE`;
* prediction: `POST /invoke`, `/invocations`, `/predict`, `/score`, `/`, or `$PREDICT_ROUTE` / `$AIP_PREDICT_ROUTE`;
* body: `{"sessions": [[...]]}`, `{"instances": [[...]]}` (Vertex AI), or `{"body": "<json>"}` (raw Lambda event);
* response: `{"top_k": [[...]], "elapsed_ms": ..., "wall_ms": ...}`, or `{"predictions": [{"top_k": [...], "elapsed_ms": ...}]}` for `instances`.

## AWS

Push to ECR first:

```bash
aws ecr create-repository --repository-name recsys-proxy
aws ecr get-login-password | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com
docker tag recsys-proxy:1.0 <account>.dkr.ecr.<region>.amazonaws.com/recsys-proxy:1.0
docker push <account>.dkr.ecr.<region>.amazonaws.com/recsys-proxy:1.0
```

### EC2 (`targets/aws-ec2.json`)

1. Launch an instance, for example c6i.xlarge with Amazon Linux 2023, with a security group that allows TCP 8080 from the client's IP only.
2. On the instance:
   ```bash
   sudo dnf install -y docker && sudo systemctl start docker
   sudo docker run -d --restart always -p 8080:8080 <ecr-image-uri>
   ```
   Pulling from ECR needs an instance profile with `AmazonEC2ContainerRegistryReadOnly`.
3. `export EC2_HOST=<public IP>`.
4. Pricing: set `usd_per_hour` to the on-demand price of the instance type in your region.

### ECS Fargate (`targets/aws-fargate.json`)

1. Create a cluster and a task definition with `cpu=2048`, `memory=4096`, network mode `awsvpc`, container port 8080 and the ECR image.
2. Run the task in a public subnet with `assignPublicIp=ENABLED` and a security group that allows TCP 8080 from the client.
3. `export FARGATE_HOST=<task public IP>`.
4. Pricing: `usd_per_hour = vCPU × price per vCPU-hour + GB × price per GB-hour` for your region.

### SageMaker real-time endpoint (`targets/aws-sagemaker.json`)

The image satisfies the SageMaker bring-your-own-container contract (`GET /ping`, `POST /invocations` on port 8080). The model is baked into the image, so no `ModelDataUrl` is needed.

```bash
aws sagemaker create-model --model-name recsys-proxy \
  --primary-container Image=<ecr-image-uri> \
  --execution-role-arn <sagemaker-execution-role-arn>
aws sagemaker create-endpoint-config --endpoint-config-name recsys-proxy-c5xl \
  --production-variants VariantName=main,ModelName=recsys-proxy,InstanceType=ml.c5.xlarge,InitialInstanceCount=1
aws sagemaker create-endpoint --endpoint-name recsys-proxy-c5xl --endpoint-config-name recsys-proxy-c5xl
aws sagemaker wait endpoint-in-service --endpoint-name recsys-proxy-c5xl
```

`export AWS_REGION=<region> SAGEMAKER_ENDPOINT=recsys-proxy-c5xl`. Requests are signed with your default AWS credentials, which need `sagemaker:InvokeEndpoint`. Pricing: the hourly price of the instance type for SageMaker real-time inference. Clean up with `aws sagemaker delete-endpoint --endpoint-name recsys-proxy-c5xl`.

### Lambda (`targets/aws-lambda-invoke.json`, `targets/aws-lambda-url.json`)

Build and push the Lambda variant:

```bash
docker buildx build --platform linux/amd64 --provenance=false -f serving/Dockerfile.lambda -t recsys-proxy-lambda:1.0 --load .
docker tag recsys-proxy-lambda:1.0 <account>.dkr.ecr.<region>.amazonaws.com/recsys-proxy:lambda-1.0
docker push <account>.dkr.ecr.<region>.amazonaws.com/recsys-proxy:lambda-1.0
aws lambda create-function --function-name recsys-proxy-1gb --package-type Image \
  --code ImageUri=<account>.dkr.ecr.<region>.amazonaws.com/recsys-proxy:lambda-1.0 \
  --role <lambda-execution-role-arn> --memory-size 1024 --timeout 30 --architectures x86_64
```

* **Invoke API** (`aws-lambda-invoke.json`): `export AWS_REGION=<region> LAMBDA_FUNCTION=recsys-proxy-1gb`. The adapter forwards the raw event to `/invoke`; your credentials need `lambda:InvokeFunction`.
* **Function URL** (`aws-lambda-url.json`): create a public URL and allow calls through it:
  ```bash
  aws lambda create-function-url-config --function-name recsys-proxy-1gb --auth-type NONE
  aws lambda add-permission --function-name recsys-proxy-1gb --statement-id url-public \
    --action lambda:InvokeFunctionUrl --principal '*' --function-url-auth-type NONE
  ```
  then `export LAMBDA_URL_HOST=<id>.lambda-url.<region>.on.aws`.
* Pricing: `usd_per_request` plus `usd_per_second = memory in GB × price per GB-second`. With `billed_duration: server_ms` the cost uses model compute time; Lambda actually bills the whole handler duration, so `rtt_ms` gives an upper bound.
* The concurrency sweep needs a Lambda concurrency quota of at least 64. New accounts often have 10; use `--levels 1,2,4,8` or request a quota increase. Lambda also limits invocations per second to 10 × the concurrency quota: with a quota of 10, concurrency 8 exceeds 100 req/s and part of the requests get HTTP 429 `FunctionInvocationRateLimitExceeded`. Such requests have `ok=0` in the results.

## Google Cloud

Push to Artifact Registry:

```bash
gcloud artifacts repositories create recsys --repository-format=docker --location=<region>
gcloud auth configure-docker <region>-docker.pkg.dev
docker tag recsys-proxy:1.0 <region>-docker.pkg.dev/<project>/recsys/recsys-proxy:1.0
docker push <region>-docker.pkg.dev/<project>/recsys/recsys-proxy:1.0
```

### Cloud Run (`targets/gcp-cloud-run.json`)

```bash
gcloud run deploy recsys-proxy --image <region>-docker.pkg.dev/<project>/recsys/recsys-proxy:1.0 \
  --region <region> --cpu 2 --memory 4Gi --port 8080 --min-instances 1 --no-allow-unauthenticated
```

`export CLOUD_RUN_HOST=<service host without https://>`. The client gets an identity token from `gcloud auth print-identity-token`; your account needs `roles/run.invoker`. Pricing: Cloud Run bills vCPU-seconds and GiB-seconds. With `--min-instances 1` and CPU always allocated, use `per_hour` with the hourly cost of 2 vCPU and 4 GiB; for request-based billing use `per_request` and `billed_duration: rtt_ms`.

### Vertex AI online prediction (`targets/gcp-vertex.json`)

```bash
gcloud ai models upload --region <region> --display-name recsys-proxy \
  --container-image-uri <region>-docker.pkg.dev/<project>/recsys/recsys-proxy:1.0 \
  --container-ports 8080 --container-predict-route /predict --container-health-route /ping
gcloud ai endpoints create --region <region> --display-name recsys-proxy
gcloud ai endpoints deploy-model <endpoint-id> --region <region> --model <model-id> \
  --display-name recsys-proxy --machine-type n1-standard-4 --min-replica-count 1 --max-replica-count 1
```

`export GCP_PROJECT=<project> GCP_REGION=<region> VERTEX_ENDPOINT_ID=<endpoint-id>`. The target wraps sessions as `{"instances": [...]}` and reads `predictions.0.elapsed_ms`. Pricing: the hourly price of the machine type for Vertex AI prediction. Undeploy the model when you finish: an idle deployed model is still billed.

## Microsoft Azure

Push to Azure Container Registry:

```bash
az acr create --resource-group <rg> --name <acr> --sku Basic
az acr login --name <acr>
docker tag recsys-proxy:1.0 <acr>.azurecr.io/recsys-proxy:1.0
docker push <acr>.azurecr.io/recsys-proxy:1.0
```

### Azure Container Apps (`targets/azure-container-apps.json`)

```bash
az containerapp env create --name recsys-env --resource-group <rg> --location <region>
az containerapp create --name recsys-proxy --resource-group <rg> --environment recsys-env \
  --image <acr>.azurecr.io/recsys-proxy:1.0 --registry-server <acr>.azurecr.io \
  --target-port 8080 --ingress external --cpu 2 --memory 4Gi --min-replicas 1 --max-replicas 1
```

`export ACA_HOST=<app FQDN>`. Pricing: vCPU-seconds and GiB-seconds of the consumption plan, or the hourly price of the dedicated workload profile.

### Azure Machine Learning managed online endpoint (`targets/azure-ml.json`)

Create an environment from the image with an inference configuration that points to the container routes:

```yaml
# environment.yml
name: recsys-proxy
image: <acr>.azurecr.io/recsys-proxy:1.0
inference_config:
  liveness_route: {port: 8080, path: /ping}
  readiness_route: {port: 8080, path: /ping}
  scoring_route: {port: 8080, path: /score}
```

```bash
az ml environment create --file environment.yml --resource-group <rg> --workspace-name <ws>
az ml online-endpoint create --name recsys-proxy --auth-mode key --resource-group <rg> --workspace-name <ws>
az ml online-deployment create --name main --endpoint-name recsys-proxy --file deployment.yml \
  --all-traffic --resource-group <rg> --workspace-name <ws>
```

`deployment.yml` references the environment and an instance type, for example `Standard_F4s_v2` with `instance_count: 1`. Then:

```bash
export AML_ENDPOINT=recsys-proxy AZURE_REGION=<region>
export AML_KEY=$(az ml online-endpoint get-credentials --name recsys-proxy --resource-group <rg> --workspace-name <ws> --query primaryKey -o tsv)
```

Pricing: the hourly price of the instance type.

## Any other platform

The client only needs an HTTP(S) URL. Copy `targets/local.json` and set:
* `url`;
* `auth`: `none`, `header` (static header, values may use `${ENV_VAR}`), `bearer_command` (any command that prints a token), or `aws_sigv4` (`service`, `region`);
* `body_template`, if the platform wraps requests; `"$SESSIONS"` becomes `[session]` and `"$SESSION"` becomes `session`;
* `server_ms_path`: dotted path to the compute time in the response, list indices allowed (`predictions.0.elapsed_ms`). Responses wrapped as `{"body": "<json>"}` are unwrapped automatically;
* `pricing`: `{"model": "per_hour", "usd_per_hour": ...}` or `{"model": "per_request", "usd_per_request": ..., "usd_per_second": ..., "billed_duration": "server_ms" | "rtt_ms", "min_billed_ms": 1}`.
