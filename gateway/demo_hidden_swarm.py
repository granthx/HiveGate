"""Packaged zero-key hidden-agent demo swarm used by `hivegate inspect --demo`."""

from __future__ import annotations

import asyncio
import os
import sys

import httpx


async def _send_llm_call(
    client: httpx.AsyncClient,
    base_url: str,
    system_prompt: str,
    user_prompt: str,
    tools: list[str],
    model: str = "gemini-2.5-flash",
) -> dict:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "tools": [{"type": "function", "function": {"name": t, "parameters": {"type": "object"}}} for t in tools],
    }
    resp = await client.post(f"{base_url.rstrip('/')}/chat/completions", json=body)
    resp.raise_for_status()
    return resp.json()


async def run_demo_swarm(base_url: str | None = None) -> int:
    url = base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("HIVEGATE_PROXY_URL")
    if not url:
        print("[hivegate-demo] Set OPENAI_BASE_URL or run: hivegate inspect --demo")
        return 1

    print(f"[hivegate-demo] Sending 12 unlabelled hidden-agent calls through {url}...")
    async with httpx.AsyncClient(timeout=15.0) as client:
        await _send_llm_call(
            client,
            url,
            "You are a Customer Triage Router for Order #9012. Route incoming escalations.",
            "VIP customer reports double charge on flash sale order.",
            ["dispatch_specialist"],
        )
        await asyncio.gather(
            *(
                _send_llm_call(
                    client,
                    url,
                    f"You are an Inventory SQL Reader fetching SKU stock for session_{100 + i}.",
                    "Query current stock for sku-flash-77.",
                    ["read_inventory_sql"],
                )
                for i in range(6)
            )
        )
        await asyncio.gather(
            *(
                _send_llm_call(
                    client,
                    url,
                    f"You are a Ledger State Writer updating warehouse stock for order_{500 + i}.",
                    "Decrement sku-flash-77 stock by 1.",
                    ["write_inventory_ledger"],
                )
                for i in range(4)
            )
        )
        await _send_llm_call(
            client,
            url,
            "You are a Billing & Refund Executor authorized to issue Stripe refunds.",
            "Issue $280 VIP refund for order #9012.",
            ["stripe_refund", "delete_audit_log"],
        )
    print("[hivegate-demo] Completed 12 hidden-agent calls.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run_demo_swarm()))
