#!/usr/bin/env python3
"""End-to-end OpenAI API + All-4-Modality test suite for muse-spark-metal (port 8085).

Tests:
  1. GET /health & GET /v1/models
  2. Text (non-streaming + SSE streaming + reasoning_effort=low/high)
  3. Tool calling (<atem:function_calls> -> OpenAI tool_calls JSON)
  4. Image (tests/fixtures/test-image.jpg)
  5. Video file (tests/fixtures/test-clip.mp4)
  6. Base64 data:video/mp4;base64,... URI
  7. 2-turn video follow-up conversation (verifies zero placeholder duplication)
  8. Audio WAV (tests/fixtures/test-audio.wav)
  9. Audio M4A (tests/fixtures/2420 N 930 E.m4a)
 10. OpenAI POST /v1/responses (text non-streaming, typed SSE streaming, tool call + function_call_output round-trip, input_image)
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

TEST_FILES = Path("tests/fixtures")


def req_json(url: str, payload: dict | None = None, api_key: str | None = None, timeout: int = 300):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body), (time.perf_counter() - t0) * 1000.0


def req_sse(url: str, payload: dict, api_key: str | None = None, timeout: int = 300):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    t0 = time.perf_counter()
    chunks = []
    content = []
    reasoning = []
    done = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            item = line[6:]
            if item == "[DONE]":
                done = True
                break
            obj = json.loads(item)
            chunks.append(obj)
            delta = obj["choices"][0].get("delta", {})
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
    return {
        "chunks": len(chunks),
        "done": done,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "ms": (time.perf_counter() - t0) * 1000.0,
    }


def req_responses_sse(url: str, payload: dict, api_key: str | None = None, timeout: int = 300):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    t0 = time.perf_counter()
    events = []
    output_text = []
    reasoning_text = []
    completed = None
    cur_event = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                cur_event = None
                continue
            if line.startswith("event: "):
                cur_event = line[7:].strip()
                continue
            if not line.startswith("data: "):
                continue
            obj = json.loads(line[6:])
            ev_type = obj.get("type") or cur_event
            events.append(ev_type)
            if ev_type == "response.output_text.delta":
                output_text.append(obj.get("delta", ""))
            elif ev_type == "response.reasoning_summary_text.delta":
                reasoning_text.append(obj.get("delta", ""))
            elif ev_type in ("response.completed", "response.incomplete"):
                completed = obj.get("response")
    return {
        "events": events,
        "output_text": "".join(output_text),
        "reasoning": "".join(reasoning_text),
        "completed": completed,
        "ms": (time.perf_counter() - t0) * 1000.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8085")
    ap.add_argument("--model", default="Muse-Spark-Open-816B-A42B-NVFP4")
    ap.add_argument("--api-key", default=os.environ.get("MUSE_API_KEY", ""))
    ap.add_argument("--skip-responses", action="store_true", help="Skip /v1/responses E2E tests")
    args = ap.parse_args()

    api_key = args.api_key or None
    if not api_key and Path("$HOME/ai/muse-spark-vlm/.env").exists():
        for line in Path("$HOME/ai/muse-spark-vlm/.env").read_text().splitlines():
            if line.startswith("MUSE_API_KEY="):
                api_key = line.split("=", 1)[1].strip().strip('"').strip("'")

    base = args.base_url.rstrip("/")
    chat_url = f"{base}/v1/chat/completions"
    responses_url = f"{base}/v1/responses"
    total = 0
    failures = []

    def check(name: str, cond: bool, detail: str):
        nonlocal total
        total += 1
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {name}: {detail}", flush=True)
        if not cond:
            failures.append(f"{name}: {detail}")

    # 1. Health & Models
    h, ms = req_json(f"{base}/health")
    health_ok = (h.get("status") == "ok" and h.get("ready") is True) or (h.get("ok") is True)
    check("GET /health", health_ok, f"{h} ({ms:.1f} ms)")
    m, ms = req_json(f"{base}/v1/models", api_key=api_key)
    check("GET /v1/models", len(m.get("data", [])) >= 1, f"{[d['id'] for d in m.get('data', [])]} ({ms:.1f} ms)")

    # 2. Text non-streaming + reasoning_effort=low
    r, ms = req_json(
        chat_url,
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
            "max_tokens": 128,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
        api_key=api_key,
    )
    msg = r["choices"][0]["message"]
    txt = (msg.get("content") or "").strip()
    check("Text (greedy, low effort)", "391" in txt, f"content={txt!r} usage={r.get('usage')} ({ms:.0f} ms)")

    # 3. Text SSE streaming
    sse = req_sse(
        chat_url,
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "List the 3 primary colors in one short sentence."}],
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": "low",
            "stream": True,
        },
        api_key=api_key,
    )
    check("Text SSE stream", sse["done"] and sse["chunks"] >= 3 and len(sse["content"].strip()) > 0,
          f"chunks={sse['chunks']} content={sse['content'].strip()[:100]!r} reasoning_len={len(sse['reasoning'])} ({sse['ms']:.0f} ms)")

    # 4. Tool calling (<atem:function_calls>)
    r, ms = req_json(
        chat_url,
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "What is the current weather in Tokyo? Use the get_weather tool."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "max_tokens": 256,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
        api_key=api_key,
    )
    tcs = r["choices"][0]["message"].get("tool_calls") or []
    tc_ok = len(tcs) >= 1 and tcs[0]["function"]["name"] == "get_weather" and "Tokyo" in tcs[0]["function"]["arguments"]
    check("Tool calling (<atem:function_calls>)", tc_ok, f"finish={r['choices'][0]['finish_reason']} tool_calls={tcs} ({ms:.0f} ms)")

    # 5. Image (file path -> base64 data URI)
    img_b64 = base64.b64encode((TEST_FILES / "test-image.jpg").read_bytes()).decode("ascii")
    r, ms = req_json(
        chat_url,
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                        {"type": "text", "text": "Describe what is shown in this image in one concise sentence."},
                    ],
                }
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
        api_key=api_key,
    )
    img_txt = (r["choices"][0]["message"].get("content") or "").strip()
    img_reas = (r["choices"][0]["message"].get("reasoning_content") or "").strip()
    check("Image (test-image.jpg)", len(img_txt) > 10 and r["usage"]["prompt_tokens"] > 1200,
          f"prompt_tok={r['usage']['prompt_tokens']} content={img_txt[:140]!r} reas_len={len(img_reas)} ({ms:.0f} ms)")

    # 6. Video file path (test-clip.mp4)
    r, ms = req_json(
        chat_url,
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": str(TEST_FILES / "test-clip.mp4")}},
                        {"type": "text", "text": "Describe what happens in this video clip in one sentence."},
                    ],
                }
            ],
            "max_tokens": 128,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
        api_key=api_key,
    )
    vid_txt = (r["choices"][0]["message"].get("content") or "").strip()
    check("Video file (test-clip.mp4)", len(vid_txt) > 10 and r["usage"]["prompt_tokens"] > 1800,
          f"prompt_tok={r['usage']['prompt_tokens']} content={vid_txt[:140]!r} ({ms:.0f} ms)")

    # 7. Base64 data:video/mp4;base64,... URI + 2-turn follow-up
    vid_b64 = base64.b64encode((TEST_FILES / "test-clip.mp4").read_bytes()).decode("ascii")
    vid_uri = f"data:video/mp4;base64,{vid_b64}"
    r_b64, ms = req_json(
        chat_url,
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": vid_uri}},
                        {"type": "text", "text": "Describe what happens in this video clip in one sentence."},
                    ],
                }
            ],
            "max_tokens": 128,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
        api_key=api_key,
    )
    vid_b64_txt = (r_b64["choices"][0]["message"].get("content") or "").strip()
    check("Video base64 data URI", vid_b64_txt == vid_txt and r_b64["usage"]["prompt_tokens"] == r["usage"]["prompt_tokens"],
          f"exact_match={vid_b64_txt == vid_txt} prompt_tok={r_b64['usage']['prompt_tokens']} ({ms:.0f} ms)")

    # 2-turn follow-up (must NOT duplicate video tokens!)
    r_turn2, ms = req_json(
        chat_url,
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": vid_uri}},
                        {"type": "text", "text": "Describe what happens in this video clip in one sentence."},
                    ],
                },
                {"role": "assistant", "content": vid_b64_txt},
                {"role": "user", "content": "What color or lighting dominates the scene? Reply in one short sentence."},
            ],
            "max_tokens": 128,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
        api_key=api_key,
    )
    t2_txt = (r_turn2["choices"][0]["message"].get("content") or "").strip()
    no_dup = r_turn2["usage"]["prompt_tokens"] < r["usage"]["prompt_tokens"] + 300
    check("Video 2-turn follow-up (no duplication)", len(t2_txt) > 5 and no_dup,
          f"prompt_tok={r_turn2['usage']['prompt_tokens']} content={t2_txt[:140]!r} ({ms:.0f} ms)")

    # 8. Audio WAV (test-audio.wav)
    wav_b64 = base64.b64encode((TEST_FILES / "test-audio.wav").read_bytes()).decode("ascii")
    r, ms = req_json(
        chat_url,
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                        {"type": "text", "text": "Transcribe or describe what you hear in this audio."},
                    ],
                }
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
        api_key=api_key,
    )
    wav_txt = (r["choices"][0]["message"].get("content") or "").strip()
    check("Audio WAV (test-audio.wav)", len(wav_txt) > 5 and r["usage"]["prompt_tokens"] > 250,
          f"prompt_tok={r['usage']['prompt_tokens']} content={wav_txt[:140]!r} ({ms:.0f} ms)")

    # 9. Audio M4A (2420 N 930 E.m4a)
    m4a_b64 = base64.b64encode((TEST_FILES / "2420 N 930 E.m4a").read_bytes()).decode("ascii")
    r, ms = req_json(
        chat_url,
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_audio", "input_audio": {"data": m4a_b64, "format": "m4a"}},
                        {"type": "text", "text": "Transcribe what is spoken in this audio clip."},
                    ],
                }
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
        api_key=api_key,
    )
    m4a_txt = (r["choices"][0]["message"].get("content") or "").strip()
    m4a_reas = (r["choices"][0]["message"].get("reasoning_content") or "").strip()
    check("Audio M4A (2420 N 930 E.m4a)", len(m4a_txt) > 5 and r["usage"]["prompt_tokens"] > 320,
          f"prompt_tok={r['usage']['prompt_tokens']} content={m4a_txt[:140]!r} reas_len={len(m4a_reas)} ({ms:.0f} ms)")

    # 10. OpenAI POST /v1/responses E2E suite
    if not args.skip_responses:
        # 10a. Responses text non-streaming
        r, ms = req_json(
            responses_url,
            {
                "model": args.model,
                "instructions": "Answer concisely.",
                "input": "What is 17 * 23? Answer with just the number.",
                "max_output_tokens": 128,
                "temperature": 0.0,
                "reasoning": {"effort": "low"},
            },
            api_key=api_key,
        )
        resp_txt = (r.get("output_text") or "").strip()
        usage = r.get("usage") or {}
        resp_ok = (
            r.get("object") == "response"
            and str(r.get("id", "")).startswith("resp_")
            and r.get("status") == "completed"
            and "391" in resp_txt
            and usage.get("input_tokens", 0) > 0
            and usage.get("output_tokens", 0) > 0
            and "cached_tokens" in (usage.get("input_tokens_details") or {})
            and "reasoning_tokens" in (usage.get("output_tokens_details") or {})
        )
        check("Responses text (non-streaming)", resp_ok,
              f"id={r.get('id')} status={r.get('status')} output_text={resp_txt!r} usage={usage} ({ms:.0f} ms)")

        # 10b. Responses typed SSE streaming
        rsse = req_responses_sse(
            responses_url,
            {
                "model": args.model,
                "input": "List the 3 primary colors in one short sentence.",
                "max_output_tokens": 512,
                "temperature": 0.0,
                "reasoning": {"effort": "low"},
                "stream": True,
            },
            api_key=api_key,
        )
        comp = rsse.get("completed") or {}
        rsse_ok = (
            "response.created" in rsse["events"]
            and "response.in_progress" in rsse["events"]
            and "response.output_text.delta" in rsse["events"]
            and "response.output_text.done" in rsse["events"]
            and "response.completed" in rsse["events"]
            and len(rsse["output_text"].strip()) > 0
            and isinstance(comp.get("model"), str)
            and (comp.get("usage") or {}).get("output_tokens", 0) > 0
        )
        check("Responses text (typed SSE stream)", rsse_ok,
              f"events={len(rsse['events'])} output_text={rsse['output_text'].strip()[:100]!r} reas_len={len(rsse['reasoning'])} ({rsse['ms']:.0f} ms)")

        # 10c. Responses flat tool call + function_call_output round-trip
        flat_tools = [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ]
        r_tc, ms = req_json(
            responses_url,
            {
                "model": args.model,
                "input": "What is the current weather in Tokyo? Use the get_weather tool.",
                "tools": flat_tools,
                "max_output_tokens": 256,
                "temperature": 0.0,
                "reasoning": {"effort": "low"},
            },
            api_key=api_key,
        )
        fc_items = [it for it in (r_tc.get("output") or []) if it.get("type") == "function_call"]
        tc_ok = (
            r_tc.get("object") == "response"
            and len(fc_items) >= 1
            and fc_items[0].get("name") == "get_weather"
            and "Tokyo" in (fc_items[0].get("arguments") or "")
            and bool(fc_items[0].get("call_id"))
        )
        if tc_ok:
            fc0 = fc_items[0]
            r_tc2, ms2 = req_json(
                responses_url,
                {
                    "model": args.model,
                    "input": [
                        {"role": "user", "content": "What is the current weather in Tokyo? Use the get_weather tool."},
                        {
                            "type": "function_call",
                            "call_id": fc0["call_id"],
                            "name": fc0["name"],
                            "arguments": fc0["arguments"],
                        },
                        {
                            "type": "function_call_output",
                            "call_id": fc0["call_id"],
                            "output": json.dumps({"city": "Tokyo", "temp_c": 22, "condition": "Sunny", "code": "TK42"}),
                        },
                    ],
                    "tools": flat_tools,
                    "max_output_tokens": 256,
                    "temperature": 0.0,
                    "reasoning": {"effort": "low"},
                },
                api_key=api_key,
            )
            tc2_txt = (r_tc2.get("output_text") or "").strip()
            rt_ok = r_tc2.get("status") == "completed" and ("22" in tc2_txt or "Sunny" in tc2_txt or "TK42" in tc2_txt)
            check("Responses tool call + function_call_output round-trip", rt_ok,
                  f"call={fc0['name']}({fc0['arguments']}) -> reply={tc2_txt[:120]!r} ({ms + ms2:.0f} ms)")
        else:
            check("Responses tool call + function_call_output round-trip", False,
                  f"output={r_tc.get('output')} ({ms:.0f} ms)")

        # 10d. Responses input_image
        r_img, ms = req_json(
            responses_url,
            {
                "model": args.model,
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_image", "image_url": f"data:image/jpeg;base64,{img_b64}"},
                            {"type": "input_text", "text": "Describe what is shown in this image in one concise sentence."},
                        ],
                    }
                ],
                "max_output_tokens": 512,
                "temperature": 0.0,
                "reasoning": {"effort": "low"},
            },
            api_key=api_key,
        )
        r_img_txt = (r_img.get("output_text") or "").strip()
        r_img_in = (r_img.get("usage") or {}).get("input_tokens", 0)
        check("Responses input_image (test-image.jpg)",
              r_img.get("object") == "response" and len(r_img_txt) > 10 and r_img_in > 1200,
              f"input_tok={r_img_in} output_text={r_img_txt[:140]!r} ({ms:.0f} ms)")

    print(f"\nSummary: {total - len(failures)}/{total} passed, {len(failures)} failed.")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
