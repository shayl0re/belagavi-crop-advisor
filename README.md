
# Intelligent Crop Selection Using Multi-Agent Reinforcement Learning

An intelligent agricultural decision-support system that uses Multi-Agent Reinforcement Learning (MARL) to recommend suitable crops, simulate farmer-market interactions, estimate harvest periods, and optimize selling decisions using historical seasonal market prices.

---

## 1. Project Overview

Agricultural decisions involve several interconnected factors, including soil conditions, crop suitability, cultivation costs, market prices, weather conditions, and supply-demand variations.

Selecting the same crop as many other farmers can increase market supply and potentially reduce selling prices. Additionally, farmers must consider crop maturity, storage feasibility, post-harvest losses, and seasonal price variations when deciding when to sell their produce.

This project develops an intelligent crop advisory system for Belagavi, Karnataka, using Multi-Agent Reinforcement Learning (MARL).

Multiple simulated farmer agents interact within a shared agricultural market environment. They learn crop-selection strategies while considering individual farming outcomes, market conditions, and long-term agricultural factors.

The system also integrates:

- Multi-season crop planning.
- Crop maturity-based harvest estimation.
- Storage feasibility and post-harvest loss modelling.
- Historical seasonal market price analysis.
- Storage-aware selling-time optimization.
- Interactive visualization through Streamlit.

The objective is to provide farmers with an integrated decision-support platform covering crop selection, harvest planning, and selling decisions.

---

## Application Screenshots

### Main Dashboard
![Main Dashboard](screenshots/dashboard.jpeg)

### Crop Recommendation
![Crop Recommendation](screenshots/crop-recommendation.jpeg)

### Harvest Estimation
![Harvest Estimation](screenshots/harvest-estimation.jpeg)

### Selling-Time Optimization
![Selling-Time Optimization](screenshots/selling-optimization.jpeg)


## 2. Project Objectives

1. **Intelligent Crop Selection:** Recommend suitable crops based on location, soil characteristics, historical agricultural information, and market conditions.

2. **Multi-Agent Decision Making:** Implement MAPPO and IPPO algorithms to simulate multiple farmers making crop-selection decisions in a shared agricultural market.

3. **Profitability Optimization:** Evaluate crop choices using expected yield, cultivation costs, market prices, and simulated supply-demand interactions.

4. **Market Analysis:** Study how collective crop-selection decisions influence market supply, oversupply, price distortion, and farmer profitability.

5. **Multi-Season Crop Planning:** Consider previous crop choices, crop rotation, and soil conditions when making decisions across multiple agricultural seasons.

6. **Harvest Time Estimation:** Estimate suitable harvest windows using crop-specific maturity durations and farmer-provided sowing dates.

7. **Storage Feasibility Analysis:** Evaluate storage decisions using crop-specific storage limits, estimated losses, and storage costs.

8. **Selling-Time Optimization:** Compare immediate and future seasonal selling opportunities using historical market prices, storage expenses, and post-harvest losses.

9. **Model Performance Evaluation:** Evaluate learning behaviour and simulated market outcomes using multiple random seeds and metrics such as profit, Nash gap, oversupply, crop diversity, price distortion, and soil nitrogen.

10. **Interactive Decision Support:** Develop a Streamlit application that presents crop recommendations, economic comparisons, harvest estimates, and selling suggestions.

---

## 3. System Architecture

The project consists of five major components.

### A. Agricultural Data Processing

Processes agricultural and market datasets to construct the simulation environment.

Data includes:

- Historical crop area and production.
- Crop yield and cultivation costs.
- Historical seasonal market prices.
- Soil characteristics.
- Rainfall and weather information.
- Crop suitability.
- Crop maturity and storage parameters.

### B. Multi-Agent Reinforcement Learning

Simulates multiple farmers interacting within a shared agricultural environment.

Each agent observes its state, selects a crop-selection action, receives a reward, and updates its policy through reinforcement learning.

### C. Multi-Season Crop Planning

Extends crop selection across multiple agricultural seasons by considering previous crop choices and soil-related simulation variables.

### D. Harvest and Selling Optimization

After a crop is recommended, the system:

1. Estimates the crop's harvest window.
2. Evaluates storage feasibility.
3. Calculates expected storage losses and expenses.
4. Compares immediate and future seasonal selling opportunities.
5. Identifies the option with the highest estimated net sale value.

### E. Streamlit Application

Provides an interactive interface for entering farmer information and viewing crop recommendations, economic comparisons, harvest estimates, and selling suggestions.

---

## 4. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Reinforcement Learning | MAPPO, IPPO |
| Deep Learning | PyTorch |
| Data Processing | Pandas, NumPy |
| Data Visualization | Streamlit, Plotly |
| Data Storage | CSV, Pickle |
| Model Storage | PyTorch checkpoints |
| Development Environment | Visual Studio Code |

---

## 5. Multi-Agent Reinforcement Learning

### What is MARL?

Multi-Agent Reinforcement Learning is a machine learning approach in which multiple agents learn by interacting with a shared environment.

In this project, each agent represents a simulated farmer who makes crop-selection decisions.

The agents interact with an agricultural market simulator in which collective crop choices influence crop supply, market prices, and individual outcomes.

### Reinforcement Learning Components

| Component | Implementation in This Project |
|---|---|
| Agent | Simulated farmer |
| Environment | Agricultural and market simulation |
| State | Agricultural, soil, and market information |
| Action | Crop-selection decision |
| Reward | Feedback based on farming and market outcomes |
| Episode | A sequence of agent-environment interactions |
| Policy | Strategy used by an agent to select actions |
| Critic | Estimates the value of a state to guide policy learning |

### State Space

The state represents the information available to an agent when making a decision.

The implementation uses:

- 11 state features in single-season mode.
- 13 state features in multi-season mode.

The multi-season representation includes additional information for modelling decisions across agricultural seasons.

### Action Space

The action space represents the available crop-selection decisions.

The active agricultural dataset contains five crops:

1. Groundnut
2. Maize
3. Onion
4. Potato
5. Soybean

An action mask is used to restrict invalid crop choices.

### Reward and Penalties

The reward configuration considers farming outcomes and the interaction between individual and collective objectives.

The simulation also models factors such as:

- Crop profitability.
- Repeated crop cultivation.
- Soil nitrogen changes.
- Crop oversupply.
- Market price effects.
- Crop rotation.

The precise contribution of each factor depends on the implemented reward function.

### Policy

A policy determines the probability of selecting an action given the current state.

Mathematically:

\[
\pi(a|s)
\]

Where:

- \(s\) = Current state.
- \(a\) = Selected action.
- \(\pi(a|s)\) = Probability of selecting action \(a\) in state \(s\).

The agents learn their policies through repeated interaction with the environment.

---

## 6. Algorithms Implemented

Two Multi-Agent Reinforcement Learning algorithms are implemented.

### A. MAPPO — Multi-Agent Proximal Policy Optimization

MAPPO uses a centralized critic architecture.

The critic can evaluate joint information about the agents and their shared environment, while the agents learn their action policies.

### B. IPPO — Independent Proximal Policy Optimization

IPPO uses independent learning setups in which agents learn using their own critics and policies.

### Model Configurations

Four multi-season model configurations were trained.

| Model | Algorithm | Reward Configuration |
|---|---|---|
| MAPPO Selfish | MAPPO | Selfish |
| IPPO Selfish | IPPO | Selfish |
| MAPPO Cooperative | MAPPO | Cooperative |
| MAPPO Mixed | MAPPO | Mixed |

The reward configurations use the following cooperation parameters:

| Configuration | Cooperation Parameter |
|---|---:|
| Selfish | 0.0 |
| Cooperative | 1.0 |
| Mixed | 0.5 |

These configurations allow the comparison of individual and collective reward objectives.

---

## 7. Dataset and Agricultural Simulation

The project uses agricultural information for the Belagavi region of Karnataka.

### Dataset Coverage

| Parameter | Description |
|---|---|
| Region | Belagavi, Karnataka |
| Crops | 5 |
| Agricultural Sites | 5 |
| Historical Seasons | 14 |
| Historical Period | 2017–2023 |
| Seasons | Kharif and Rabi |

### Agricultural Sites

The simulation considers:

- Belagavi
- Athani
- Bailhongal
- Chikkodi
- Khanapur

### Agricultural Data

The simulation incorporates:

- Crop yield.
- Cultivation cost.
- Crop area and production.
- Historical crop shares.
- Seasonal market prices.
- Rainfall and weather information.
- Soil characteristics.
- Crop suitability.

### Crop Economics

The expected yield and cultivation cost are used to compare the economic characteristics of different crop choices.

Historical crop prices are represented using seasonal price information.

The price bands include:

- `p_low`
- `p_med`
- `p_high`

The historical actual-price field is represented by `p_actual`. Missing actual-price observations may be filled using the median reference price during dataset construction.

**Note:** The historical price bands are not machine-learning predictions of future prices.

---

## 8. Multi-Season Crop Planning

The project supports multi-season crop planning.

Instead of considering crop selection as an isolated decision, the system models decisions across successive agricultural seasons.

The multi-season environment considers:

- Previous crop selection.
- Crop rotation.
- Soil nitrogen changes.
- Repeated crop cultivation.
- Seasonal agricultural conditions.

This helps investigate how current crop decisions can influence future farming conditions.

The multi-season models use 13 state features, compared with 11 in the single-season representation.

---

## 9. Harvest Time Estimation

The harvest advisor estimates the expected harvest period using:

- Farmer-provided sowing date.
- Crop-specific maturity duration.
- Crop maturity ranges.

The maturity information is maintained in:

`crop_maturity_storage.csv`

For a crop with a sowing date \(D\), minimum maturity duration \(M_{\min}\), and maximum maturity duration \(M_{\max}\):

\[
D_{\text{earliest}} = D + M_{\min}
\]

\[
D_{\text{latest}} = D + M_{\max}
\]

The midpoint is:

\[
D_{\text{mid}} =
D + \frac{M_{\min}+M_{\max}}{2}
\]

The system provides an estimated harvest window rather than a guaranteed harvest date.

---

## 10. Storage Feasibility Analysis

After estimating the harvest period, the system evaluates whether the harvested crop can be stored before selling.

Storage parameters include:

- Maximum storage duration.
- Monthly storage loss rate.
- Storage cost per quintal per month.

These parameters are maintained in `crop_maturity_storage.csv`.

### Storage Cost Calculation

\[
\text{Storage Cost} =
Q \times C_s \times T
\]

Where:

- \(Q\) = Harvest quantity in quintals.
- \(C_s\) = Storage cost per quintal per month.
- \(T\) = Storage duration in months.

### Storage Loss Calculation

The remaining quantity after monthly storage losses is estimated using:

\[
Q_{\text{remaining}} =
Q(1-L)^T
\]

Where:

- \(Q\) = Initial quantity.
- \(L\) = Monthly fractional storage loss.
- \(T\) = Storage duration in months.

Storage loss rates are modelling assumptions and should not be interpreted as guaranteed real-world loss rates.

---

## 11. Historical Market Price Analysis

The market forecasting module uses historical seasonal market prices to estimate reference selling opportunities.

The system distinguishes between Kharif and Rabi market seasons.

It calculates historical price statistics, including:

- Median price.
- Mean price.
- 25th percentile.
- 75th percentile.
- Number of available observations.
- Historical reference years.

The median historical price is used as the reference price for the corresponding seasonal selling opportunity.

**Important:** The system uses historical seasonal price statistics, not a trained future market-price prediction model.

---

## 12. Selling-Time Optimization

The selling optimizer compares different selling opportunities after considering harvest timing and storage feasibility.

The available options include:

1. Selling immediately after harvest.
2. Storing the produce and selling during a future eligible market season.

### Estimated Net Sale Value

\[
\text{Net Sale Value} =
\text{Gross Revenue} - \text{Storage Cost}
\]

Where:

\[
\text{Gross Revenue} =
Q_{\text{remaining}} \times P_{\text{historical}}
\]

And:

\[
\text{Storage Cost} =
Q \times C_s \times T
\]

The optimizer compares the estimated net sale values and selects the option with the highest value.

The decision considers:

- Harvest quantity.
- Historical seasonal prices.
- Storage duration.
- Storage capacity assumptions.
- Monthly storage loss.
- Farmer-provided storage cost.

The optimizer estimates post-harvest selling value. It does not represent complete farm profit because cultivation expenses, transportation, commissions, and other possible expenses are not all deducted in this calculation.

---

## 13. Model Training

The project trains multi-season reinforcement learning models for 250 iterations per model.

Four configurations are trained:

- MAPPO Selfish
- IPPO Selfish
- MAPPO Cooperative
- MAPPO Mixed

### Training Metrics

The training process monitors:

| Metric | Purpose |
|---|---|
| Reward | Measures the learning reward received by agents |
| Entropy | Measures uncertainty in the policy's action distribution |
| Value Loss | Measures the critic's prediction error against training targets |

A reduction in entropy generally indicates that the policy becomes more selective in its action distribution.

A reduction in value loss suggests that the critic's estimates become better aligned with its training targets.

### Saved Model Checkpoints

The trained models are saved as:

```text
real_mappo_selfish_multiseason.pt
real_ippo_selfish_multiseason.pt
real_mappo_coop_multiseason.pt
real_mappo_mix_multiseason.pt
```

---

## 14. Model Evaluation

The project also conducts a multi-seed experiment using five random seeds:

```text
Seed 0
Seed 1
Seed 2
Seed 3
Seed 4
```

Each seed represents a separate randomized training and evaluation run.

The evaluation considers three market price-flexibility settings:

```text
0.3
0.5
0.8
```

### Evaluation Metrics

| Metric | Description |
|---|---|
| Simulated Profit | Average simulated farming profit |
| Nash Gap | Distance from the equilibrium benchmark used by the simulation |
| Oversupply Frequency | Frequency of oversupply events |
| Price Distortion | Deviation of simulated prices from the reference |
| Gini Coefficient | Inequality in the distribution measured by the implementation |
| Crop Diversity | Measure of crop diversity in the simulation |
| Soil Nitrogen Before | Soil nitrogen index before the evaluated transition |
| Soil Nitrogen After | Soil nitrogen index after the evaluated transition |
| Profit Standard Deviation | Variation in simulated profit across random seeds |

### Experimental Results

The following results were obtained from the five-seed evaluation.

| Price Flexibility | Mean Profit | Profit Std. Dev. | Mean Nash Gap |
|---:|---:|---:|---:|
| 0.3 | 24,777.44 | 1,485.03 | 11,292.49 |
| 0.5 | 20,882.04 | 725.95 | 9,202.18 |
| 0.8 | 17,924.25 | 278.63 | 20,255.55 |

### Key Observations

- The 0.3 flexibility setting achieved the highest average simulated profit.
- The 0.5 flexibility setting achieved the lowest average Nash gap.
- Higher flexibility was associated with greater price distortion.
- Crop diversity remained relatively similar across the three settings.
- Soil nitrogen indices decreased slightly across the evaluated transitions.
- The 0.8 setting produced the lowest profit variation across the five seeds.

These results describe the behaviour of the agricultural simulation under its modelling assumptions. They do not establish guaranteed real-world farming returns or convergence to a Nash equilibrium.

### Generated Evaluation Files

The multi-seed experiment generates:

```text
results_multiseed.csv
results_multiseed_by_seed.csv
```

The first contains aggregated results across seeds, while the second contains results broken down by individual seed.

---

## 15. Application Inputs and Outputs

### Farmer Inputs

The application supports farmer-related inputs such as:

- Location.
- Land area in acres.
- Sowing date.
- Risk preference.
- Adoption rate.
- Previous crop in multi-season mode.
- Storage cost per quintal per month.

### System Inputs

The system also uses:

- Agricultural datasets.
- Soil information.
- Crop economics.
- Historical market prices.
- Weather information.
- Crop maturity parameters.
- Storage parameters.
- Trained reinforcement learning checkpoints.

### System Outputs

The application provides:

1. Recommended crop.
2. Crop economics comparison.
3. Simulated market and farmer outcomes.
4. Estimated harvest window.
5. Storage feasibility information.
6. Estimated quantity after storage losses.
7. Immediate and future selling comparisons.
8. Recommended selling opportunity based on estimated net sale value.

---

## 16. Project Structure

The following is the intended logical organization of the main project modules. Refer to the repository for the exact files and filenames.

```text
belagavi-crop-advisor/
│
├── app.py
│
├── advisor.py
├── env.py
├── agents.py
├── run.py
├── train_real.py
│
├── world.py
├── build_world.py
│
├── harvest_advisor.py
├── market_forecaster.py
├── selling_optimizer.py
│
├── crop_maturity_storage.csv
├── real_world.pkl
│
├── real_mappo_selfish_multiseason.pt
├── real_ippo_selfish_multiseason.pt
├── real_mappo_coop_multiseason.pt
├── real_mappo_mix_multiseason.pt
│
├── results_multiseed.csv
├── results_multiseed_by_seed.csv
│
├── requirements.txt
└── README.md
```

### Important Modules

| File | Responsibility |
|---|---|
| `app.py` | Streamlit application and user interface |
| `advisor.py` | Loads trained models and generates crop recommendations |
| `env.py` | Agricultural multi-agent simulation environment |
| `agents.py` | Reinforcement learning agent and neural network implementation |
| `run.py` | Training and multi-seed evaluation workflow |
| `train_real.py` | Real agricultural model training workflow |
| `world.py` | Agricultural world representation and simulation data |
| `build_world.py` | Constructs the agricultural simulation dataset |
| `harvest_advisor.py` | Estimates crop harvest windows |
| `market_forecaster.py` | Analyses historical seasonal market prices |
| `selling_optimizer.py` | Calculates storage-aware selling opportunities |
| `crop_maturity_storage.csv` | Crop maturity and storage parameters |

---

## 17. Installation and Setup

### Prerequisites

- Python 3.12 recommended.
- Git.
- Visual Studio Code or another Python development environment.

### Step 1: Clone the Repository

```bash
git clone https://github.com/shayl0re/belagavi-crop-advisor.git
```

Navigate into the project:

```bash
cd belagavi-crop-advisor
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
python -m streamlit run app.py
```

The Streamlit application will open in your browser.

If Streamlit is not recognized in the terminal, use:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## 18. Training and Evaluation Commands

### Train and Evaluate Using Multiple Random Seeds

```bash
python run.py --iters 250
```

This runs the training/evaluation workflow for 250 iterations and reports results across five random seeds.

Generated outputs:

```text
results_multiseed.csv
results_multiseed_by_seed.csv
```

### Multi-Season Model Training

The four multi-season configurations are trained for 250 iterations each.

The saved checkpoints are:

```text
real_mappo_selfish_multiseason.pt
real_ippo_selfish_multiseason.pt
real_mappo_coop_multiseason.pt
real_mappo_mix_multiseason.pt
```

The exact training command and arguments for these four checkpoints depend on the training script used in the repository.

---

## 19. Limitations and Assumptions

The project is a simulation-based agricultural decision-support system. Its outputs depend on the quality of the available datasets and modelling assumptions.

Important limitations include:

1. Historical seasonal market prices are used as reference prices rather than trained future price forecasts.
2. Crop maturity durations are estimates and actual maturity can vary with weather, variety, and farming practices.
3. Monthly storage-loss rates are modelling assumptions and can vary under real storage conditions.
4. Storage cost does not necessarily represent every expense involved in storing and transporting agricultural produce.
5. Estimated net sale value does not include every possible farming and marketing expense.
6. Soil nitrogen is represented as a simulation index rather than a direct laboratory measurement.
7. Simulated profitability does not guarantee actual farmer profitability.
8. Model evaluation across five random seeds provides evidence of simulation consistency but does not replace independent real-world validation.
9. The Nash gap is an evaluation metric and does not by itself prove that the system has reached equilibrium.

---

## 20. Future Enhancements

Potential future improvements include:

- Integration of real-time agricultural market data.
- More advanced crop-price forecasting models.
- Weather forecasting for harvest planning.
- More detailed soil nutrient modelling.
- Crop-specific storage and quality degradation models.
- Transportation and market access cost optimization.
- Real-world field validation with agricultural data.
- Expanded crop coverage and additional districts.
- Comparison with additional MARL algorithms.
- Improved long-term sustainability objectives.

---

## 21. Expected Impact

The project aims to support more informed agricultural decisions by integrating crop selection, market simulation, harvest planning, and post-harvest selling optimization.

By modelling the interactions between multiple farmers, it investigates how individual crop choices can collectively influence agricultural markets.

The integrated system aims to help farmers make better-informed decisions about:

- What to grow.
- How crop choices affect market supply.
- When to expect harvest.
- Whether to store harvested produce.
- When to sell based on historical seasonal price patterns.

---

## 22. Conclusion

Intelligent Crop Selection Using Multi-Agent Reinforcement Learning combines reinforcement learning, agricultural data analysis, market simulation, and post-harvest decision optimization.

The system uses MAPPO and IPPO to model multiple farmers making crop-selection decisions in a shared agricultural environment. It extends these decisions across multiple seasons and integrates crop maturity estimation, storage feasibility, and historical seasonal market price analysis.

The result is an integrated agricultural decision-support platform designed to investigate profitability, market behaviour, and sustainable crop planning.

---

**Project Domain:** Artificial Intelligence | Machine Learning | Multi-Agent Reinforcement Learning | Smart Agriculture

**Primary Algorithms:** MAPPO and IPPO

**Application:** Streamlit

**Programming Language:** Python
