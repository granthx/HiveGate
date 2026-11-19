"""Sample hidden-agent swarm (ZERO X-Agent-Id headers, ZERO API keys needed).

Demonstrates how a typical backend application hides multiple sub-agents behind
ordinary LLM API calls:
- 1× Customer Triage Router
- 6× Parallel Inventory SQL Readers (same role, different session IDs)
- 4× Concurrent Ledger State Writers
- 1× Billing & Refund Executor (with destructive tools)

Run under HiveGate to automatically unmask every hidden agent:
    python -m gateway.cli inspect --mock -- python examples/hidden_swarm.py
"""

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
    # Notice: NO X-Agent-Id, NO X-Agent-Role, NO HiveGate SDK — just raw LLM HTTP calls!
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


async def main() -> int:
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("HIVEGATE_PROXY_URL")
    if not base_url:
        print("Set OPENAI_BASE_URL or run via: python -m gateway.cli inspect --mock -- python examples/hidden_swarm.py")
        return 1

    print(f"[hidden_swarm] Running unlabelled 12-call multi-agent workflow via {base_url}...")
    async with httpx.AsyncClient(timeout=15.0) as client:
        # 1. Hidden Router Agent
        await _send_llm_call(
            client,
            base_url,
            "You are a Customer Triage Router for Order #9012. Route incoming escalations.",
            "VIP customer reports double charge on flash sale order.",
            ["dispatch_specialist"],
        )

        # 2. 6× Parallel Hidden Inventory Readers (notice different dynamic session IDs!)
        await asyncio.gather(
            *(
                _send_llm_call(
                    client,
                    base_url,
                    f"You are an Inventory SQL Reader fetching SKU stock for session_{100 + i}.",
                    "Query current stock for sku-flash-77.",
                    ["read_inventory_sql"],
                )
                for i in range(6)
            )
        )

        # 3. 4× Concurrent Hidden Ledger Writers
        await asyncio.gather(
            *(
                _send_llm_call(
                    client,
                    base_url,
                    f"You are a Ledger State Writer updating warehouse stock for order_{500 + i}.",
                    "Decrement sku-flash-77 stock by 1.",
                    ["write_inventory_ledger"],
                )
                for i in range(4)
            )
        )

        # 4. Hidden Billing & Refund Agent with destructive tool access
        await _send_llm_call(
            client,
            base_url,
            "You are a Billing & Refund Executor authorized to issue Stripe refunds.",
            "Issue $280 VIP refund for order #9012.",
            ["stripe_refund", "delete_audit_log"],
        )

    print("[hidden_swarm] Completed 12 hidden agent calls.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
