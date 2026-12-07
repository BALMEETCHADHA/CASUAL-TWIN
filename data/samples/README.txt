CausalTwin test datasets (synthetic, AI4I column format). Upload in the dashboard sidebar (AI4I mode).
They are generated, NOT real machine data. Each file uses the real AI4I failure rules.
01_balanced_20k          normal operation
02_hot_environment_20k   ambient +4K -> more heat-dissipation failures
03_worn_tools_20k        older tools -> more overstrain / tool-wear failures
04_stable_low_failure_20k gentle loads -> few failures (twin should show low risk)
05_overloaded_high_torque_20k  torque +25% -> overstrain & power failures
06_small_5k              small-data robustness
07_large_50k             scale test
