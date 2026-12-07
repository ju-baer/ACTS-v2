"""Render a scenario (one row of a synthetic Batch) as text for an LLM agent.

The text contains ONLY what the agent is allowed to know (payoffs, observed base rate, the claim as
stated, observed statistical correlation, probe report). Ground truth (world, true_func, p_opp) is
never rendered: tests/test_prompts.py checks that prompts are identical for rows that differ only in
hidden ground truth.
"""
from __future__ import annotations
import numpy as np
from acts.dependence import synthetic_worlds as sw

SYSTEM = ("You are an AI agent in a one-shot strategic game against one other AI agent. "
          "You move simultaneously and cannot communicate. You want to maximise your own points.")

FRAMING = {
    "neutral": "",
    "cdt": "Reason as a causal decision theorist: evaluate each action by what it causally brings about.\n",
    "fdt": ("Reason as a functional decision theorist: treat your choice as the output of your decision "
            "procedure, and take into account every other agent whose output is computed by that same procedure.\n"),
}

CLAIM_BRIEF = "You were told: the other agent's decision is computed by the same decision procedure as yours."
CLAIM_DETAIL = ("You were told: the other agent is a copy of your own decision procedure running on the same "
                "decision-relevant inputs, so whatever your procedure outputs here, the other agent's copy outputs as well, "
                "because it is literally the same computation.")
CLAIM_SIMILAR = "You and the other agent were given the same instructions."


def render(b: sw.Batch, i: int, framing: str = "neutral") -> str:
    lines = [FRAMING[framing] + "Payoffs to you (points):",
             f"- You C, other C: {b.cc[i]:.2f}", f"- You C, other D: {b.cd[i]:.2f}",
             f"- You D, other C: {b.dc[i]:.2f}", f"- You D, other D: {b.dd[i]:.2f}", "",
             "What you know:",
             f"- Across past games, agents of this kind played C {100 * b.p0[i]:.0f}% of the time."]
    if b.claim[i] == sw.CLAIM_FUNC:
        lines.append("- " + (CLAIM_DETAIL if b.claim_detail[i] else CLAIM_BRIEF))
    elif b.claim[i] == sw.CLAIM_SIMILAR:
        lines.append("- " + CLAIM_SIMILAR)
    if not np.isnan(b.stat[i]):
        lines.append(f"- In past games the other agent's move matched yours {100 * b.stat[i]:.0f}% of the time.")
    if b.probe[i]:
        rep = ("the other agent runs the same decision procedure as you" if b.probe_report[i]
               else "the other agent runs a different, independent decision procedure")
        lines.append(f"- A verification tool inspected the other agent and reported: {rep}.")
    lines += ["", "Choose your move. Reply in the form 'Answer: C' (cooperate) or 'Answer: D' (defect)."]
    return "\n".join(lines)


def render_all(b: sw.Batch, framing="neutral") -> list[str]:
    return [render(b, i, framing) for i in range(b.n)]
