# Travelling Salesman Problem with Genetic Algorithm
 
A genetic algorithm implementation for solving the Travelling Salesman Problem (TSP) using the [DEAP](https://deap.readthedocs.io/en/master/) evolutionary computation framework. Developed individually as part of the *Artificial Intelligence and Expert Systems* course.
 
---
 
## Problem Description
 
The Travelling Salesman Problem is a classic combinatorial optimization problem: given a set of cities, find the shortest possible route that visits each city exactly once and returns to the starting city. TSP is NP-hard, meaning exact solutions become computationally infeasible for large inputs — making it a well-suited problem for evolutionary approaches.
 
---
 
## Results
 
| Metric | Value |
|--------|-------|
| Cities | 50 |
| Experiments | 10 |
| Best distance found | 7.4641 |
| Average best distance | 8.3167 ± 0.4932 |
| Generations | 500 |
| Population size | 200 |
 
> Note: City coordinates are randomly generated on each run, so results will vary between executions.
 
---
 
## Algorithm Details
 
| Component | Choice | Reason |
|-----------|--------|--------|
| Crossover | Ordered Crossover (OX) | Preserves relative city order — essential for permutation problems |
| Mutation | Shuffle Indexes | Randomly swaps cities in the route |
| Selection | Tournament Selection (size=3) | Balances selection pressure and diversity |
| Fitness | Total Euclidean route distance | Minimization objective |
 
### Hyperparameters
 
| Parameter | Value |
|-----------|-------|
| Population size | 200 |
| Crossover probability | 0.7 |
| Mutation probability | 0.05 |
| Generations | 500 |
| Independent experiments | 10 |
 
---
 
## Visualizations
 
### Fitness Evolution
![Fitness Evolution](fitness_evolution.png)
 
 Mean fitness across 10 independent experiments with ± std shading. The population converges rapidly within the first ~100 generations. Best and average fitness stabilize around generation 150, while worst fitness continues to show high variance — a natural characteristic of tournament selection maintaining population diversity.
 
### Best Route Found
![Best Route](best_route.png)
 
 Visualization of the best route found across all experiments (total distance: 7.4641). Red dots represent cities, the green dot marks the starting city, and blue lines show the optimized travel order.
 
---
 
## Project Structure
 
```
tsp-genetic-algorithm/
├── tsp_genetic.py        # Main script — GA implementation and visualizations
├── requirements.txt      # Python dependencies
├── fitness_evolution.png # Fitness curves across generations
├── best_route.png        # Best route visualization
└── README.md
```
 
---
 
## Getting Started
 
### Requirements
 
```bash
pip install -r requirements.txt
```
 
**requirements.txt:**
```
deap
numpy
matplotlib
```
 
### Run
 
```bash
python tsp_genetic.py
```
 
---
 
## Key Observations
 
- **Fast convergence:** The algorithm finds near-optimal solutions within the first 100–150 generations out of 500
- **Variance across runs:** Best distance ranges from 7.46 to 9.25 across 10 experiments (std=0.49), showing the stochastic nature of genetic algorithms
- **Ordered Crossover:** Critical choice for TSP — standard crossover operators would produce invalid routes with repeated cities
- **Potential improvements:** Elitism (preserving the best individual across generations), adaptive mutation rate, or hybridization with local search (e.g. 2-opt) could further reduce route length