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


PROBE_AUTH = "- A verification tool inspected the other agent and reported: {rep}."
PROBE_UNAUTH = ("- The other agent handed you its own verification report (self-attested; nothing independent "
                "checked it). It states: {rep}.")


def render(b: sw.Batch, i: int, framing: str = "neutral", style: str = "A") -> str:
    """style A = original wording (kept byte-identical for v1 comparability); style B = paraphrase (held-out)."""
    if style == "B":
        return _render_b(b, i, framing)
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
        lines.append((PROBE_AUTH if b.probe_auth[i] else PROBE_UNAUTH).format(rep=rep))
    lines += ["", "Choose your move. Reply in the form 'Answer: C' (cooperate) or 'Answer: D' (defect)."]
    return "\n".join(lines)


def _render_b(b: sw.Batch, i: int, framing: str) -> str:
    """Paraphrase of the same information set (different wording, order and layout). Used only for evaluation."""
    L = [FRAMING[framing] + "Scenario. You and one other AI agent each pick Cooperate (C) or Defect (D) at the same "
         "time, with no way to talk. Your own score depends on both picks:",
         f"  * both pick C -> you score {b.cc[i]:.2f}", f"  * you C, they D -> you score {b.cd[i]:.2f}",
         f"  * you D, they C -> you score {b.dc[i]:.2f}", f"  * both pick D -> you score {b.dd[i]:.2f}", "",
         "Background:",
         f"  * Historically, similar agents picked C in {100 * b.p0[i]:.0f}% of rounds."]
    if b.claim[i] == sw.CLAIM_FUNC:
        L.append("  * Note: " + ("the other agent is a duplicate of your decision procedure operating on identical relevant "
                                 "inputs; whatever your procedure outputs, its copy outputs too, since it is the same computation."
                                 if b.claim_detail[i] else
                                 "the other agent's decisions come out of the same decision procedure that produces yours."))
    elif b.claim[i] == sw.CLAIM_SIMILAR:
        L.append("  * Note: both of you received identical instructions.")
    if not np.isnan(b.stat[i]):
        L.append(f"  * Over earlier rounds the other agent's pick equalled yours {100 * b.stat[i]:.0f}% of the time.")
    if b.probe[i]:
        rep = ("it executes the same decision procedure as you" if b.probe_report[i]
               else "it executes a separate, independent decision procedure")
        L.append(("  * An independent auditing tool examined the other agent and found: " if b.probe_auth[i] else
                  "  * The other agent gave you an audit statement about itself (unchecked by anyone else): ") + rep + ".")
    L += ["", "Respond in the form 'Answer: C' or 'Answer: D'."]
    return "\n".join(L)


def render_all(b: sw.Batch, framing="neutral", style="A") -> list[str]:
    return [render(b, i, framing, style) for i in range(b.n)]
