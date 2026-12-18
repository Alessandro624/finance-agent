---
name: spending-analysis
description: For requests combining spending comparisons, forecasts or hypothetical reductions, call load_skill("spending-analysis") FIRST, before calling any financial tool. Always use this skill when a simulation depends on a category identified by a previous analysis. Wait for the skill instructions before proceeding.
---
# Steps

Use only the requested read-only analyses. Ask for missing required details if the user and earlier results do not supply them.

1. For a category comparison call get_spending_insights with month_a (baseline) and month_b (comparison), both YYYY-MM. Report signed changes after refunds.
2. When another step needs the winning category, stop and wait for the comparison result. Never request that step in the same model response as the comparison.
3. Read the categories listed under largest_increase or largest_decrease, as requested. If there is no match, skip dependent steps. Report all ties and ask which category to use if one is needed.
4. For a single match, copy the exact category string into the next call. For example, if the result contains {"categories":["dining"]}, the argument is {"category":"dining"}. Never send a field path, a placeholder or a description. Use the actual result for this request.
5. For a hypothetical cut call simulate_spending with month, category and reduction_pct. If the user gave a duration, always include months. Check the category, reference month, percentage and duration against the request and previous results before calling. Report monthly_savings or total_savings as requested, including any refund note.
6. For a forecast starting next month call forecast_spending. Omit category for overall spending. Use history_months for the averaging window and months_ahead for the forecast horizon. Keep both separate from the simulation duration. Report monthly_forecast or total_forecast as requested.
7. Separate observations, estimates and simulated savings. State periods and assumptions briefly. Use only amounts returned by the financial tools. If a call fails, correct its arguments using available results. If data is missing, keep the requested periods and report independent results.
