"""Screen 4 — Conversational AI Campaign Co-Pilot with Live Re-Optimisation."""

from __future__ import annotations

import streamlit as st

from llm.copilot import answer_copilot_question, compute_plan_diff, parse_copilot_intent
from llm.goal_parser import CampaignBrief
from utils.database import load_copilot_history, save_campaign_run, save_copilot_message
from utils.helpers import (
    apply_app_theme,
    ensure_active_run_in_session,
    format_inr,
    run_full_campaign_pipeline,
)

st.set_page_config(page_title="AI Co-Pilot — SPEND IT RIGHT", page_icon="💬", layout="wide")
apply_app_theme()

st.title("4 · AI Campaign Co-Pilot")
st.caption("Challenge selections, change the budget, swap objectives, or ask why — every change re-runs the real ML/MILP engine.")

active = ensure_active_run_in_session()
if not active:
    st.info("No active campaign plan yet. Generate one on **1 Campaign Planner** first.")
    st.stop()

plan = active["plan"]
brief_dict = active["brief"]
scored = active["scored_creators"]
selected_ids = [c["creator_id"] for c in plan.get("selected_creators", [])]

st.info(
    f"**Active Plan (`{active['run_id']}`):** Budget {format_inr(plan['budget_inr'])} | "
    f"Spend {format_inr(plan['total_spend_inr'])} ({plan['budget_utilisation_pct']:.1f}%) | "
    f"Objective: `{plan['objective']}` | Risk: `{brief_dict.get('risk_tolerance', 'medium')}` | "
    f"Selected: {', '.join(selected_ids) or 'None'}"
)

# Quick Action Chips
first_sel = selected_ids[0] if selected_ids else "CR_013"
chips = [
    "Reduce the budget to ₹6 lakh.",
    "Prioritise views instead of engagement.",
    f"Remove {first_sel}.",
    f"Why did you select {first_sel}?",
    "Show me lower-risk alternatives.",
]
st.markdown("**Try asking:**")
chip_cols = st.columns(len(chips))
queued_prompt = None
for idx, chip in enumerate(chips):
    if chip_cols[idx].button(chip, key=f"chip_{idx}", use_container_width=True):
        queued_prompt = chip

# Load chat history from SQLite
session_key = f"chat_{active['run_id']}"
if session_key not in st.session_state:
    st.session_state[session_key] = load_copilot_history(active["run_id"])

for msg in st.session_state[session_key]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_msg = st.chat_input("Ask a question or request a plan change...") or queued_prompt

if user_msg:
    with st.chat_message("user"):
        st.markdown(user_msg)
    save_copilot_message(active["run_id"], "user", user_msg)
    st.session_state[session_key].append({"role": "user", "content": user_msg})

    with st.chat_message("assistant"):
        with st.spinner("Thinking & checking real plan data..."):
            prior_history = st.session_state[session_key][:-1]
            known_ids = [c["creator_id"] for c in scored]
            intent = parse_copilot_intent(user_msg, known_ids, chat_history=prior_history)
            action = intent.get("action", "answer_only")
            diff_md = None
            target_run = active

            if action != "answer_only":
                updated_brief = CampaignBrief.from_dict(brief_dict)
                change_note = f"Co-Pilot: {action}"

                if action == "update_budget" and intent.get("budget_inr"):
                    updated_brief.budget_inr = float(intent["budget_inr"])
                    change_note = f"Co-Pilot budget → {format_inr(updated_brief.budget_inr)}"
                elif action == "switch_objective" and intent.get("objective") in ("engagement", "views"):
                    updated_brief.objective = str(intent["objective"])
                    change_note = f"Co-Pilot objective → {updated_brief.objective}"
                elif action == "exclude_creator" and intent.get("creator_ids"):
                    excl = set(updated_brief.excluded_creators)
                    for cid in intent["creator_ids"]:
                        excl.add(str(cid).upper())
                    updated_brief.excluded_creators = sorted(excl)
                    change_note = f"Co-Pilot excluded {', '.join(intent['creator_ids'])}"
                elif action == "set_risk_tolerance" and intent.get("risk_tolerance") in ("low", "medium", "high"):
                    updated_brief.risk_tolerance = str(intent["risk_tolerance"])
                    change_note = f"Co-Pilot risk → {updated_brief.risk_tolerance}"
                elif action == "boost_category" and intent.get("category"):
                    cat = str(intent["category"]).lower()
                    updated_brief.category_focus_boost = {**updated_brief.category_focus_boost, cat: float(intent.get("multiplier", 1.35))}
                    if cat not in updated_brief.preferred_categories:
                        updated_brief.preferred_categories = sorted(set(updated_brief.preferred_categories + [cat]))
                    change_note = f"Co-Pilot boost → {cat}"

                new_res = run_full_campaign_pipeline(updated_brief)
                diff_md = compute_plan_diff(plan, new_res["plan"])
                save_campaign_run(
                    run_id=new_res["run_id"],
                    brief_dict=new_res["brief"],
                    plan_dict=new_res["plan"],
                    trends_dict=new_res["trends"],
                    scored_creators_list=new_res["scored_creators"],
                    parent_run_id=active.get("run_id"),
                    change_note=change_note,
                )
                target_run = new_res
                st.session_state["active_run"] = new_res

            reply = answer_copilot_question(
                user_message=user_msg,
                brief=target_run["brief"],
                plan=target_run["plan"],
                scored_creators=target_run["scored_creators"],
                diff_markdown=diff_md,
                chat_history=prior_history,
            )
            st.markdown(reply)
            save_copilot_message(active["run_id"], "assistant", reply, action_dict=intent)
            st.session_state[session_key].append({"role": "assistant", "content": reply})

            # Keep continuity under new run_id too if replanned
            if target_run["run_id"] != active["run_id"]:
                st.session_state[f"chat_{target_run['run_id']}"] = list(st.session_state[session_key])
                save_copilot_message(target_run["run_id"], "assistant", reply, action_dict=intent)
                st.success(f"Updated active plan to `{target_run['run_id']}`. Check **3 Campaign Recommendations** to view the new allocation charts.")
