# Agent routing and costs

Use the issue assignment as a starting point. Check model availability in the
current environment and record substitutions. These are recommendations, not
automatic model switches or measured price rankings.

| Work | Suggested model | Escalation |
| --- | --- | --- |
| Coordination, implementation and routine review | GPT-6.2 Sol medium | Sol high for numerical debugging |
| Fixtures, mechanical tests, documentation | GPT-6 Luna low or medium | Sol after one unsuccessful correction |
| Methodology, architecture, material review, gates | GPT-6.3 Astra high | Owner or independent specialist for unresolved material decisions |

Prefer one worker. Use up to three agents including the coordinator for independent
work. Send a fresh reviewer the governing rules and inputs before sharing calculated
answers. Use CI for repetition. Avoid re-reviewing unchanged code.

Privately record issue, start and end times, worker and reviewer models, effort,
measured tokens or credits if available, retries, human interventions, defects,
and acceptance. Mark missing figures unknown. Compare total usage including rework
per accepted task of similar size. Revisit assignments after M0 and re-estimate
after M3. Do not increase budgets or buy services.
