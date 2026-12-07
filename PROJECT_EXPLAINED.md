# What is CausalTwin?

**One line:** most AI predicts *that* a machine will fail; CausalTwin works out *why* and tells you the smallest change that prevents it.

## The problem
Prediction models learn correlations. In a factory, a model may flag "casing temperature is high -> 82% failure risk".
But casing temperature is only a *symptom* of motor temperature; cooling the casing fixes nothing. Acting on a correlation
wastes money, and sometimes makes things worse. Operators need to know which knob actually changes the outcome.

## What it does (in plain words)
1. Reads sensor + event data from the system.
2. Learns a **cause-and-effect map** (causal graph) of the system, and updates it as the system changes (e.g. a new fault mechanism).
3. Lets you ask **"what if?"** — "what if we cut speed 7%?" — and predicts the failure risk after the change (a *digital twin*).
4. **Recommends** the cheapest change that brings risk below a target, e.g. *"raise pump speed 20%, cut torque 14%: risk 79% -> 9%"*.
5. Shows **confidence and explanation**: causal path, stability of each edge, confidence interval.

## Key terms
- *Correlation*: two things move together. *Causation / intervention*: changing one actually changes the other.
- *Causal graph*: arrows from causes to effects. *do(X)*: forcing X to a value (an intervention).
- *Counterfactual*: "what would have happened to THIS machine if we had changed X?"

## Market need
- **Cost of downtime:** unplanned downtime costs industrial manufacturers hundreds of billions per year worldwide; a single hour on a large line or data center can cost tens of thousands to millions of dollars.
- **Where it applies:** manufacturing & predictive maintenance, cloud/IT incident root-cause analysis (AIOps), energy & power grids, oil & gas, logistics/supply chain, telecom, healthcare operations, semiconductor fabs.
- **Gap in today's tools:** predictive maintenance products give alerts; root-cause analysis is still manual (engineers + experience). Regulators and plant managers also want *explainable, defensible* decisions, which pure black-box ML cannot give.
- **Who pays:** plant/reliability managers, SRE/DevOps teams, energy operators, OEMs selling "performance-as-a-service".
- **Business model:** SaaS per asset/month, integration with historians (OSIsoft PI, SCADA) / observability stacks, or an embedded module for equipment makers.
- **Why now:** abundant sensor data, mature causal-inference methods, and the industry shift from "predict" to "prescribe".
(Treat market-size figures as indicative; cite a current industry report such as those from McKinsey, Deloitte or Gartner in your slides.)

## Likely viva questions
- *Why not just feature importance?* It ranks correlations; it cannot say what happens if you change a variable.
- *How do you know the graph is right?* Bootstrap stability, drift checks, and validation against a simulator with known truth.
- *Hidden confounders?* Not handled (limitation); future work: instrumental variables / latent-variable discovery (FCI).
- *Why is the dataset not a time series?* AI4I is tabular; the plant simulator demonstrates the dynamic graph and drift.
- *What if the recommendation is wrong?* The twin gives a confidence interval; recommendations should be piloted or A/B tested (the standard way to confirm a causal claim).
