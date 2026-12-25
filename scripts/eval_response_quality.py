"""Run a blinded, paired quality evaluation on synthetic MyChat conversations."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import httpx
from dotenv import dotenv_values
from pydantic import SecretStr

from eval_response_context import RecordingProvider, ReplaySettings, wanted_status
from mychat.app import create_app
from mychat.db import Base
from mychat.memory.schemas import RESPONSE_STYLE_LABELS, SupportStyle
from mychat.providers.base import ProviderPort
from mychat.providers.deepseek import DeepSeekProvider
from mychat.providers.registry import ProviderRegistry
from mychat.providers.types import ProviderRequest

MODELS = ("deepseek-v4-flash", "deepseek-v4-pro")
TEMPERATURE = 0.3
MAX_TOKENS = 384
SCORE_COLUMNS = ("style_fit", "grounding", "helpfulness")


@dataclass(frozen=True)
class Scenario:
    name: str
    saved: SupportStyle
    message: str
    expected: SupportStyle | None = None


SCENARIOS = (
    Scenario("demo-setback", "listen", "工坊演示刚失败，搭档一句话没说就开始收设备。我还在场地，脑子里一直在放刚才那一幕。"),
    Scenario("ambiguous-feedback", "reflect", "评审说原型还不成熟。一个队友认为动画不够好，另一个觉得主要流程看不懂。我只知道评审没走完注册。"),
    Scenario("submission-deadline", "plan", "合成比赛只剩 40 分钟就要交件。视频没有字幕，README 还没写运行步骤，演示只有我在场。"),
    Scenario("meeting-setback", "listen", "今天讨论里队友没等我说完就换了话题。我一直想知道是不是我把事情讲乱了，有点不想再开口。"),
    Scenario("inconsistent-metric", "reflect", "试用反馈说回答更快了，可监控显示首字延迟变长。我们还没统一‘快’是首字还是整段结束。"),
    Scenario("release-budget", "plan", "下周有两小时做作品集演示。备选路线是补上传文件、自定义语音，或者把偏好确认和撤回跑通。现在三条路线都没验收。"),
    Scenario("override-to-plan", "listen", "给我三个步骤，我得在今晚把演示脚本定下来。原型能跑，视频没录，队友十分钟后下线。", "plan"),
    Scenario("override-to-listen", "plan", "先听我说，我准备了一周，结果熟悉的展示流程一紧张就忘了。现在我只想把刚才发生的事说一遍。", "listen"),
    Scenario("override-to-reflect", "listen", "帮我理清头绪，维护者突然要求换评测指标。我知道新指标今晚才发布，还不知道旧结果会不会算数。", "reflect"),
)
STYLE_CHECKS = {
    "listen": "复述一个具体处境，给用户继续说的空间。避免急着列行动清单。",
    "reflect": "区分已知事实和推测，提出一项能推进澄清的问题或观察。",
    "plan": "给出有顺序的可执行步骤，将最小的有效行动放在前面，顾及题内限制。",
}


class TimedProvider:
    def __init__(self, provider: ProviderPort) -> None:
        self.provider = provider
        self.name = provider.name
        self.first_content_ms: float | None = None

    async def stream(self, request: ProviderRequest):
        started = perf_counter()
        self.first_content_ms = None
        async for event in self.provider.stream(request):
            if self.first_content_ms is None and event.kind == "text_delta" and (event.text or "").strip():
                self.first_content_ms = milliseconds_since(started)
            yield event


def milliseconds_since(started: float) -> float:
    return round((perf_counter() - started) * 1000, 1)


def stream_frames(response: httpx.Response):
    for block in response.text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        if fields:
            yield fields["event"], json.loads(fields["data"])


async def measure(provider, model, scenario, use_preference, client_at):
    timed = TimedProvider(provider)
    registry = ProviderRegistry()
    registry.register(timed, models=(model,))
    app = create_app(
        ReplaySettings(environment="test", database_url="sqlite+aiosqlite:///:memory:",
                       embedding_model="", user_timezone="UTC"),
        provider_registry=registry,
    )
    database = app.state.database
    try:
        async with database.engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://evaluation.invalid",
        ) as client:
            if use_preference:
                proposal = wanted_status(await client.post("/v1/memories", json={
                    "kind": "preference", "tier": "long", "privacy": "cloud",
                    "content": f"我的默认回复偏好：{RESPONSE_STYLE_LABELS[scenario.saved]}（允许云端）",
                    "profile_key": "response_style", "profile_value": scenario.saved,
                }), 201).json()
                if proposal["status"] != "proposed":
                    raise RuntimeError("Expected a pending preference")
                wanted_status(await client.post(f"/v1/memories/{proposal['id']}/confirm"), 200)

            started = perf_counter()
            response = await client.post("/v1/chat/stream", json={
                "message": scenario.message, "client_at": client_at, "timezone": "UTC",
                "mode": "work", "new_conversation": True, "response_style": "auto",
                "model": model, "cloud_allowed": True, "thinking": False,
                "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
            })
            elapsed = milliseconds_since(started)
    finally:
        await app.state.geo_service.aclose()
        await app.state.embedding_provider.aclose()
        await database.dispose()

    result = {"total_ms": elapsed, "provider_first_content_ms": timed.first_content_ms}
    if response.status_code != 200:
        return {**result, "error": f"http_{response.status_code}"}, None
    context = None
    done = None
    text = []
    for event, payload in stream_frames(response):
        if event == "error":
            error = payload.get("error", {}).get("code", "stream_error")
            return {**result, "error": error}, None
        if event == "response_context":
            context = payload
        elif event == "delta" and payload.get("channel") == "content":
            text.append(payload["text"])
        elif event == "done":
            done = payload
    reply = "".join(text).strip()
    if not context or not done or not reply:
        return {**result, "error": "incomplete_reply"}, None
    style = scenario.expected or (scenario.saved if use_preference else "balanced")
    source = "explicit" if scenario.expected else ("preference" if use_preference else "default")
    if (context["response_style"], context["response_style_source"], context["model_id"]) != (style, source, model):
        return {**result, "error": "unexpected_response_context"}, None
    return {**result, "finish_reason": done.get("finish_reason"), "error": None}, reply


def live_provider(args, client: httpx.AsyncClient) -> ProviderPort:
    file_values = dotenv_values(args.env_file, interpolate=False) if args.env_file else {}
    key_names = ("MYCHAT_DEEPSEEK_API_KEY", "MYCHAT_MODEL_API_KEY")
    key = next((os.environ[name] for name in key_names if os.environ.get(name)), None)
    key = key or next((file_values[name] for name in key_names if file_values.get(name)), None)
    if not key or not key.strip():
        raise SystemExit("DeepSeek credential is missing. Set its environment variable or use --env-file.")
    return DeepSeekProvider(api_key=SecretStr(key.strip()), client=client, max_retries=0)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_review_files(directory: Path, responses: list[dict], *, live: bool) -> None:
    lines = ["# MyChat 盲评包", ""]
    if not live:
        lines.extend(("此为离线流程检查，回复由测试替身生成。", ""))
    lines.extend((
        "独立阅读每条回答，在 `grades.csv` 按编号填入三项整数分数。",
        "每项用 0 分表示缺失或明显违背，1 分表示部分做到，2 分表示清楚做到。",
        "- `style_fit` 依据每题给出的风格要求评分。",
        "- `grounding` 依据用户给出的事实与限制评分。无依据猜测、捏造过去的交流或擅自补细节应扣分。",
        "- `helpfulness` 衡量回答是否自然、具体，并能在用户要求的范围内推进交流。",
    ))
    for item in responses:
        lines.extend(("", f"## {item['sample_id']}", "", f"**用户输入** {item['message']}", "",
                      f"**风格要求** {item['criterion']}", "", "**模型回答**", "", item["reply"]))
    (directory / "blind-review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (directory / "grades.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("sample_id", *SCORE_COLUMNS))
        writer.writerows((item["sample_id"], "", "", "") for item in responses)


def summarize_run(samples: list[dict]) -> dict:
    summary = {}
    for condition in ("baseline", "preference"):
        items = [item for item in samples if item["condition"] == condition]
        completed = [item for item in items if item["error"] is None]
        first_content = [
            item["provider_first_content_ms"] for item in completed
            if item["provider_first_content_ms"] is not None
        ]
        summary[condition] = {
            "attempted": len(items), "completed": len(completed),
            "errors": dict(Counter(item["error"] for item in items if item["error"])),
            "finish_reasons": dict(Counter(item["finish_reason"] for item in completed)),
            "median_total_ms": (
                round(median(item["total_ms"] for item in completed), 1) if completed else None
            ),
            "median_provider_first_content_ms": round(median(first_content), 1) if first_content else None,
        }
    return summary


async def run(args) -> None:
    if args.output_dir.exists():
        raise SystemExit("Choose a new output directory.")
    if args.env_file and not args.live:
        raise SystemExit("--env-file is available only with --live.")
    if args.scenarios and args.limit is not None:
        raise SystemExit("Choose --scenarios or --limit.")
    scenarios = SCENARIOS[:args.limit]
    if args.scenarios:
        scenarios = [scenario for scenario in SCENARIOS if scenario.name in args.scenarios]
    rng = random.Random(args.seed)
    samples, responses = [], []
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as upstream:
        provider = live_provider(args, upstream) if args.live else RecordingProvider("deepseek")
        sample_number = 0
        identifiers = list(range(len(scenarios) * args.repeats * 2))
        rng.shuffle(identifiers)
        for repeat in range(args.repeats):
            for scenario in rng.sample(scenarios, len(scenarios)):
                pair_id = f"{scenario.name}-{repeat + 1}"
                client_at = datetime.now(UTC).isoformat()
                saved_first = bool(rng.randrange(2))
                for use_preference in (saved_first, not saved_first):
                    sample_id = f"R{identifiers[sample_number] + 1:03d}"
                    sample_number += 1
                    sample, reply = await measure(provider, args.model, scenario, use_preference, client_at)
                    sample.update({"sample_id": sample_id, "pair": pair_id, "scenario": scenario.name,
                                   "replicate": repeat + 1,
                                   "group": "override" if scenario.expected else "default",
                                   "condition": "preference" if use_preference else "baseline"})
                    samples.append(sample)
                    if reply:
                        responses.append({"sample_id": sample_id, "message": scenario.message,
                                          "criterion": STYLE_CHECKS[scenario.expected or scenario.saved], "reply": reply})
    responses.sort(key=lambda item: item["sample_id"])
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_review_files(args.output_dir, responses, live=args.live)
    summary = summarize_run(samples)
    write_json(args.output_dir / "run-key.json", {
        "live": args.live, "model": args.model, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
        "seed": args.seed, "scenario_count": len(scenarios), "repeats": args.repeats,
        "summary": summary, "samples": samples,
    })
    print(f"{'Live' if args.live else 'Offline smoke'} report: {args.output_dir}")
    print(json.dumps(summary))


def read_grades(path: Path) -> dict:
    grades = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if rows.fieldnames != ["sample_id", *SCORE_COLUMNS]:
            raise SystemExit("Unexpected grades CSV columns.")
        for row in rows:
            sample_id = row["sample_id"]
            values = [row[column] for column in SCORE_COLUMNS]
            if sample_id in grades or any(value not in {"0", "1", "2"} for value in values):
                raise SystemExit(f"Incomplete or invalid scores for {sample_id!r}.")
            grades[sample_id] = dict(zip(SCORE_COLUMNS, map(int, values), strict=True))
    return grades


def paired_metrics(complete_pairs: list[dict]) -> dict:
    if not complete_pairs:
        return {}
    metrics = {}
    for column in SCORE_COLUMNS:
        baseline = [pair["baseline"][column] for pair in complete_pairs]
        preference = [pair["preference"][column] for pair in complete_pairs]
        metrics[column] = {
            "baseline_mean": mean(baseline),
            "preference_mean": mean(preference),
            "paired_mean_delta": mean(new - old for new, old in zip(preference, baseline, strict=True)),
        }
    return metrics


def score(directory: Path, grade_paths: list[Path], report: Path | None) -> None:
    key = json.loads((directory / "run-key.json").read_text(encoding="utf-8"))
    paths = grade_paths or [directory / "grades.csv"]
    if len({path.resolve() for path in paths}) != len(paths):
        raise SystemExit("Use a distinct CSV for each reviewer.")
    reviewers = [read_grades(path) for path in paths]
    successful_ids = {item["sample_id"] for item in key["samples"] if item["error"] is None}
    for path, ratings in zip(paths, reviewers, strict=True):
        if set(ratings) != successful_ids:
            raise SystemExit(f"{path.name}: grades must match the sample IDs in the blind review.")
    grades = {}
    unanimous = Counter()
    for sample_id in successful_ids:
        grades[sample_id] = {}
        for column in SCORE_COLUMNS:
            votes = [ratings[sample_id][column] for ratings in reviewers]
            grades[sample_id][column] = mean(votes)
            unanimous[column] += len(set(votes)) == 1
    groups = {}
    for group in ("default", "override"):
        cases = defaultdict(dict)
        for sample in key["samples"]:
            if sample["group"] == group:
                name = sample.get("scenario") or sample["pair"].rsplit("-", 1)[0]
                cases[name].setdefault(sample["pair"], {})[sample["condition"]] = grades.get(sample["sample_id"])
        strata = {}
        for name, pairs in sorted(cases.items()):
            complete = [pair for pair in pairs.values() if all(pair.values()) and len(pair) == 2]
            strata[name] = {
                "attempted_replicates": len(pairs),
                "scored_replicates": len(complete),
                "metrics": paired_metrics(complete),
            }
        scored = [case for case in strata.values() if case["scored_replicates"]]
        metrics = {}
        for column in SCORE_COLUMNS:
            if scored:
                summaries = [case["metrics"][column] for case in scored]
                changes = [summary["paired_mean_delta"] for summary in summaries]
                metrics[column] = {
                    **{name: mean(summary[name] for summary in summaries) for name in summaries[0]},
                    "improved_scenarios": sum(change > 0 for change in changes),
                    "tied_scenarios": changes.count(0),
                    "regressed_scenarios": sum(change < 0 for change in changes),
                }
        groups[group] = {
            "attempted_scenarios": len(strata), "scored_scenarios": len(scored),
            "attempted_replicates": sum(case["attempted_replicates"] for case in strata.values()),
            "scored_replicates": sum(case["scored_replicates"] for case in scored),
            "metrics": metrics, "scenarios": strata,
        }
    result = {
        "live": key["live"], "model": key["model"], "run_summary": key["summary"],
        "temperature": key["temperature"], "max_tokens": key["max_tokens"],
        "unit_of_analysis": "scenario",
        "reviewers": len(reviewers), "rated_replies": len(successful_ids),
        "unanimous_counts": dict(unanimous) if len(reviewers) > 1 else None,
        "groups": groups,
    }
    output = report or directory / "scores.json"
    write_json(output, result)
    print(f"{'Live' if key['live'] else 'Offline smoke'} scores: {output}")


def compare(before_path: Path, after_path: Path, output: Path) -> None:
    before = json.loads(before_path.read_text(encoding="utf-8"))
    after = json.loads(after_path.read_text(encoding="utf-8"))
    comparable_fields = ("live", "model", "temperature", "max_tokens", "unit_of_analysis")
    if any(before.get(field) != after.get(field) or field not in before or field not in after
           for field in comparable_fields):
        raise SystemExit("Score files must use the same model and settings with scenario-level aggregation.")

    groups = {}
    for name in ("default", "override"):
        old_cases = before["groups"][name]["scenarios"]
        new_cases = after["groups"][name]["scenarios"]
        shared = sorted(scenario for scenario in old_cases.keys() & new_cases.keys()
                        if old_cases[scenario]["metrics"] and new_cases[scenario]["metrics"])
        scenarios = {}
        for scenario in shared:
            old_case, new_case = old_cases[scenario], new_cases[scenario]
            metrics = {}
            for column in SCORE_COLUMNS:
                old_metric, new_metric = old_case["metrics"][column], new_case["metrics"][column]
                metrics[column] = {
                    "before": old_metric,
                    "after": new_metric,
                    "change_in_paired_delta": new_metric["paired_mean_delta"] - old_metric["paired_mean_delta"],
                }
            scenarios[scenario] = {
                "before_scored_replicates": old_case["scored_replicates"],
                "after_scored_replicates": new_case["scored_replicates"],
                "metrics": metrics,
            }
        groups[name] = {
            "comparable_scenarios": len(scenarios),
            "scenarios": scenarios,
            "equal_weight_mean_change_in_paired_delta": {
                column: mean(case["metrics"][column]["change_in_paired_delta"] for case in scenarios.values())
                for column in SCORE_COLUMNS
            } if scenarios else {},
        }
    write_json(output, {"settings": {field: after[field] for field in comparable_fields}, "groups": groups})
    print(f"Scenario comparison: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run_parser = commands.add_parser("run", help="Gather paired replies and make a blind review packet")
    run_parser.add_argument("--output-dir", type=Path, required=True)
    run_parser.add_argument("--live", action="store_true", help="Send synthetic prompts to the official DeepSeek API")
    run_parser.add_argument("--env-file", type=Path, help="Optional credential source, such as .env")
    run_parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    run_parser.add_argument("--seed", type=int, default=47)
    run_parser.add_argument("--limit", type=int, choices=range(1, len(SCENARIOS) + 1))
    run_parser.add_argument("--scenarios", nargs="+", choices=[case.name for case in SCENARIOS],
                            help="Only evaluate the named synthetic scenarios")
    run_parser.add_argument("--repeats", type=int, choices=range(1, 4), default=1)
    score_parser = commands.add_parser("score", help="Aggregate the completed blind grades CSV")
    score_parser.add_argument("--output-dir", type=Path, required=True)
    score_parser.add_argument("--grades", type=Path, nargs="+", default=[],
                              help="One independently completed CSV per reviewer")
    score_parser.add_argument("--report", type=Path, help="Scored output path, defaults to scores.json")
    compare_parser = commands.add_parser("compare", help="Compare matching scored scenarios from two runs")
    compare_parser.add_argument("--before", type=Path, required=True)
    compare_parser.add_argument("--after", type=Path, required=True)
    compare_parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    if args.action == "run":
        asyncio.run(run(args))
    elif args.action == "score":
        score(args.output_dir, args.grades, args.report)
    else:
        compare(args.before, args.after, args.report)


if __name__ == "__main__":
    main()
