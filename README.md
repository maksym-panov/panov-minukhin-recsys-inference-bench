# RecSys inference benchmark for cloud platforms

A cloud-agnostic benchmark for serving a session-based recommendation model. It contains:

* **a fixed workload**: 210,000 requests for a closed-loop concurrency sweep and 30,001 timed requests for an open-loop bursty run, as plain JSON;
* **one container image** (NISER-proxy model + stdlib HTTP server) that runs unchanged on VMs, container services, SageMaker, Vertex AI, Azure ML and, with a small variant, AWS Lambda;
* **a client** (`python -m bench`) that replays the workload against any HTTP(S) endpoint and supports AWS SigV4, bearer tokens and API-key headers;
* **a summary step** that computes p50/p95/p99 with bootstrap confidence intervals, throughput and cost per 1,000 requests the same way for every platform;
* **a dashboard** with charts, yearly cost analysis and a decision tree that recommends the cheapest platform.

Deployment instructions for AWS, Google Cloud and Azure are in `DEPLOY.md`.

## Requirements

* Python 3.10 or newer for the client; tested with 3.10 (Docker) and 3.13, 3.14, 3.15 (macOS);
* Docker for building the serving image (Python 3.12 and PyTorch 2.11 CPU inside the image);
* for cloud runs, the CLI and credentials of the platform, see `DEPLOY.md`.

Run all commands from the repository root.

## Quick start (local)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

docker build -f serving/Dockerfile -t recsys-proxy .
docker run -d -p 8080:8080 recsys-proxy

python -m bench check     --target targets/local.json
python -m bench run       --target targets/local.json --mode stationary --levels 1,2,4,8 --requests-per-level 2000
python -m bench run       --target targets/local.json --mode bursty --max-seconds 120
python -m bench summarize
```

## Example: AWS SageMaker

The same image as a SageMaker real-time endpoint. You need Docker, the AWS CLI with credentials, and a SageMaker execution role (`ROLE_ARN`), for example one with `AmazonSageMakerFullAccess`.

```bash
export AWS_REGION=eu-central-1
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REPO=$ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com/recsys-proxy
ROLE_ARN=arn:aws:iam::$ACCOUNT:role/<sagemaker-execution-role>

docker buildx build --platform linux/amd64 --provenance=false -f serving/Dockerfile -t $REPO:1.0 --load .
aws ecr create-repository --repository-name recsys-proxy
aws ecr get-login-password | docker login --username AWS --password-stdin ${REPO%%/*}
docker push $REPO:1.0

aws sagemaker create-model --model-name recsys-proxy \
  --primary-container Image=$REPO:1.0 --execution-role-arn $ROLE_ARN
aws sagemaker create-endpoint-config --endpoint-config-name recsys-proxy-c5xl \
  --production-variants VariantName=main,ModelName=recsys-proxy,InstanceType=ml.c5.xlarge,InitialInstanceCount=1
aws sagemaker create-endpoint --endpoint-name recsys-proxy-c5xl --endpoint-config-name recsys-proxy-c5xl
aws sagemaker wait endpoint-in-service --endpoint-name recsys-proxy-c5xl

export SAGEMAKER_ENDPOINT=recsys-proxy-c5xl
python -m bench check     --target targets/aws-sagemaker.json
python -m bench run       --target targets/aws-sagemaker.json --mode stationary --requests-per-level 2000
python -m bench run       --target targets/aws-sagemaker.json --mode bursty
python -m bench summarize

aws sagemaker delete-endpoint --endpoint-name recsys-proxy-c5xl
aws sagemaker delete-endpoint-config --endpoint-config-name recsys-proxy-c5xl
aws sagemaker delete-model --model-name recsys-proxy
aws ecr delete-repository --repository-name recsys-proxy --force
```

Requests are signed with your AWS credentials (SigV4), so they need `sagemaker:InvokeEndpoint`. The endpoint bills per hour until it is deleted.

For other platforms, deploy the image as described in `DEPLOY.md`, pick or copy a file from `targets/`, export the environment variables it references (for example `EC2_HOST`), and run the same `bench` commands.

## Layout

```
workload/stationary.json   210,000 requests, 30,000 per concurrency level 1, 2, 4, 8, 16, 32, 64
workload/bursty.json       30,001 requests with send times: 20 req/s baseline, 4x and 8x spikes, 15 min
workload/profile.json      workload parameters (levels, phases, rates, seeds)
generate_workload.py       optional: the script that created workload/; not needed to run the benchmark
bench/                     benchmark client: check, run, summarize, report
targets/                   example target files for local, AWS, Google Cloud and Azure endpoints
serving/                   HTTP server, model handler, Dockerfile, Dockerfile.lambda
model/                     model definition, deterministic export script, model.pt
DEPLOY.md                  deployment steps per platform
```

## Workload format

The workload is fixed: `workload/stationary.json` and `workload/bursty.json` are part of the repository, and `python -m bench run` sends exactly these requests in the order given in the file. Nothing is generated or shuffled at run time.

Both files are JSON arrays with one request per line. Every request carries one user session (batch size 1) in the `session` field: the ids of the items the user has just viewed, 4–24 ids from a catalogue of 10,000 items (ids 1–10,000; 0 is padding). The model returns the 20 items to recommend next.

```json
{"request_id":"s04-00017","concurrency":4,"order":17,"worker":1,"worker_seq":4,"session":[812,77,...]}
{"request_id":"b-00017","order":17,"t_send_s":0.912345,"phase":"base1","session":[...]}
```

* **Stationary.** `worker` and `worker_seq` define the stream of each of the `concurrency` closed-loop clients: each client sends its next request as soon as the previous one returns. `order = worker_seq × concurrency + worker`.
* **Bursty.** `t_send_s` is the nominal send time from the start of the run; requests are sent at those times regardless of responses (open loop). `phase` is `base1`, `spike4x`, `base2`, `spike8x` or `base3`.

The model receives `{"sessions": [session]}` and returns the top-20 items and `elapsed_ms`, the model compute time on the server.

## Model

`model/niser_proxy.py` reproduces the computational profile of NISER: item embeddings (10,001 × 128), positional embeddings, one Transformer block (4 heads, FFN 512), an L2-normalised session vector scored against the whole catalogue, top-20. That is 1,482,496 parameters with random weights (seed 0). `model/export_model.py` produces the same `model.pt` every time. The server left-pads sessions to 32 positions, so every request runs on a `1 × 32` tensor and compute cost does not depend on the session contents. The model measures serving latency and cost, not recommendation quality.

## Results

`python -m bench run` writes `results/<target name>/stationary.csv`, `bursty.csv` and `meta.json`:

| column | meaning |
|---|---|
| experiment | `stationary` or `bursty` |
| concurrency | stationary concurrency level |
| phase | bursty phase |
| request_id | id from the workload |
| t_send_s | when the request was sent, seconds from the start of the level or run |
| rtt_ms | round-trip time measured by the client |
| server_ms | model compute time reported by the server |
| status | HTTP status, 0 for connection errors |
| ok | 1 if the status is 2xx and the response contains the compute time |
| error | first 200 characters of the error, if any |

`meta.json` records the target, with secrets removed, the client environment, the SHA-256 of the workload file, the warm-up size, and the wall time of every level. The warm-up requests (`--warmup`, default 50) are sent before measurements and are not recorded.

`python -m bench summarize` writes `results/summary_stationary.csv`, `summary_bursty.csv` and `summary.md`. The metrics are:
* percentiles of `rtt_ms` over successful requests;
* the 95% confidence interval of p95 from 1,000 bootstrap resamples, seed 123;
* throughput `rps = concurrency × 1000 / mean rtt_ms`, plus `rps_measured`, the successful requests divided by the wall time;
* cost per 1,000 requests:
  * `per_hour` targets: the hourly price amortised over `rps`;
  * `per_request` targets: `usd_per_request + usd_per_second × billed duration`.

## Dashboard

```bash
pip install -r requirements-report.txt
python -m bench report
```

`python -m bench report` reads every run in `results/` and writes `results/report/dashboard.html`, a single self-contained page, together with the charts as PNG files:
* tables: performance and cost at concurrency 8 (`--ref-concurrency`), latency growth from the lowest to the highest level, p95 per phase of the bursty workload;
* charts: p50, p95 and p99 latency, throughput and cost per 1,000 requests versus concurrency; round-trip time over the bursty run;
* yearly cost: a table for 1, 2, 5 and 10 million requests per day, cost curves over daily volume, break-even volumes between always-on and per-request targets, and a Monte Carlo distribution over uncertain daily volume (`--mc-median`, `--mc-sigma`);
* a decision tree that recommends the cheapest target for a given daily volume, p95 latency budget and peak-to-mean ratio of traffic, or reports that no target meets the budget (`--budget-range`, `--volume-range`); the tree is also written as text to `decision_tree.txt`.

Cost and recommendations use only targets with a price in their target file. An always-on target needs as many instances as the peak load requires, `ceil(peak req/s ÷ max measured req/s)`, where peak req/s is the daily volume ÷ 86,400 × `--peak-factor` (default 2). Levels with less than 99% successful requests do not count. The page lists every assumption it uses.

## Comparability notes

* Run the client in the same region as the endpoint and on a machine that is not the bottleneck. `rps_measured` well below `rps` means the client or the network limits throughput.
* Report the instance type, region, date and pricing source together with results. Prices in `targets/aws-*.json` are on-demand prices for eu-central-1 as of 2026. Google Cloud and Azure targets ship with `usd_per_hour: null`; fill them in for your region.
* Managed serverless platforms have concurrency quotas; lower `--levels` if your account cannot reach 64.

## What generate_workload.py is

**You do not need it to run the benchmark.** It is the script that created the files in `workload/`, kept in the repository so that anyone can see how the workload was made and check it.

The sessions in the files are synthetic: when the files were created, the script picked the session lengths and item ids at random, and the send times of the bursty workload as a Poisson process. The random generators have fixed seeds:
* `random.Random(42 + concurrency)` for every stationary level, with one derived generator per worker;
* `random.Random(2024)` for the bursty workload.

As a result, `python generate_workload.py` writes the same files byte-for-byte, so you can check that `workload/` has not been modified.

The script also creates **other** workloads, written to a separate folder:

```bash
python generate_workload.py --out workload_small --requests-per-level 2000 --base-rps 1
```

* `--requests-per-level`: requests per stationary level instead of 30,000;
* `--base-rps`: bursty baseline rate instead of 20 req/s, for example for accounts with low serverless quotas.

A shorter run does not need a new workload. `bench run` can use the beginning of the existing files:
* `--requests-per-level N`: the first N requests of each stationary level;
* `--max-seconds S`: the first S seconds of the bursty schedule.

When you report results, state which workload and which subset you used.

## License

* Code, model definition, model weights, documentation and target files: MIT, see `LICENSE`.
* Workload data in `workload/`: CC BY 4.0, see `LICENSE-DATA`.

## Citation

Citation metadata is in `CITATION.cff` (GitHub shows it as “Cite this repository”) and `.zenodo.json`. If you use the benchmark, please cite this repository.

## Related work

* Panov M., Minukhin S. Break-even point as a criterion for choosing a deployment strategy for a recommender system in the AWS cloud environment. 7th International Scientific Conference “Development of Science in the Conditions of a New Reality: Problems and Prospects”, Poltava, 2026. P. 274–277. https://doi.org/10.62731/mcnd-18.09.2026.011 (in Ukrainian)
* Panov M., Minukhin S. Comparative analysis of deployment strategies for recommender systems in the AWS cloud environment by cost and performance criteria. International Scientific and Practical Conference “Modern Information Systems and Technologies in the Digital Society”, Kharkiv, 2026. https://repository.hneu.edu.ua/handle/123456789/39275 (in Ukrainian)
* Kersbergen B., Sprangers O., Kootte F., Guha S., de Rijke M., Schelter S. Etude – Evaluating the Inference Latency of Session-Based Recommendation Models at Scale. ICDE 2024. P. 5177–5183. https://doi.org/10.1109/ICDE60146.2024.00389
* Kersbergen B., Sprangers O., Schelter S. Serenade – Low-Latency Session-Based Recommendation in e-Commerce at Scale. SIGMOD 2022. P. 150–159. https://doi.org/10.1145/3514221.3517901
* Copik M., Kwasniewski G., Besta M., Podstawski M., Hoefler T. SeBS: A Serverless Benchmark Suite for Function-as-a-Service Computing. Middleware 2021. P. 64–78. https://doi.org/10.1145/3464298.3476133
* Wu Y., Dinh T. T. A., Hu G., Zhang M., Chee Y. M., Ooi B. C. Serverless Data Science – Are We There Yet? A Case Study of Model Serving. SIGMOD 2022. P. 1866–1875. https://doi.org/10.1145/3514221.3517905
* Ali A., Pinciroli R., Yan F., Smirni E. Optimizing inference serving on serverless platforms. Proceedings of the VLDB Endowment. 2022. Vol. 15, no. 10. P. 2071–2084. https://doi.org/10.14778/3547305.3547313
* Chahal D., Mishra M., Palepu S., Singhal R. Performance and Cost Comparison of Cloud Services for Deep Learning Workload. ICPE 2021 Companion. P. 49–55. https://doi.org/10.1145/3447545.3451184
