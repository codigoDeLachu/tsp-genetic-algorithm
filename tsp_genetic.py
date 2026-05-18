import random
import numpy as np
import matplotlib.pyplot as plt
from deap import base, creator, tools, algorithms
 
# --- Hyperparameters ---
NUM_CITIES = 50
POP_SIZE = 200
CROSSOVER_PROB = 0.7
MUTATION_PROB = 0.05
GENERATIONS = 500
EXPERIMENTS = 10
 
# Generate random city coordinates
coordinates = np.random.rand(NUM_CITIES, 2)
 
 
def calculate_distance(individual):
    """
    Calculate the total route distance for a given individual.
 
    Computes the sum of Euclidean distances between consecutive cities,
    including the return trip from the last city back to the first.
 
    Args:
        individual: List of city indices representing the route order
 
    Returns:
        Tuple containing the total route distance (required by DEAP)
    """
    distance = 0.0
    for i in range(len(individual)):
        city_a = coordinates[individual[i]]
        city_b = coordinates[individual[(i + 1) % len(individual)]]
        distance += np.linalg.norm(city_a - city_b)
    return distance,
 
 
# --- DEAP setup ---
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))   # Minimization problem
creator.create("Individual", list, fitness=creator.FitnessMin)
 
toolbox = base.Toolbox()
toolbox.register("indices", random.sample, range(NUM_CITIES), NUM_CITIES)
toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.indices)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
 
toolbox.register("mate", tools.cxOrdered)                          # Ordered crossover — preserves city order
toolbox.register("mutate", tools.mutShuffleIndexes, indpb=0.2)    # Shuffle mutation
toolbox.register("select", tools.selTournament, tournsize=3)       # Tournament selection
toolbox.register("evaluate", calculate_distance)
 
 
def run_experiment():
    """
    Run a single evolutionary experiment for TSP.
 
    Evolves a population over GENERATIONS using selection, crossover,
    and mutation. Tracks fitness statistics per generation.
 
    Returns:
        logbook: DEAP Logbook with min/avg/max fitness per generation
        best_individual: The individual with the lowest total route distance
    """
    pop = toolbox.population(n=POP_SIZE)
 
    # Evaluate fitness of initial population
    fits = list(map(toolbox.evaluate, pop))
    for fit, ind in zip(fits, pop):
        ind.fitness.values = fit
 
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("min", np.min)
    stats.register("avg", np.mean)
    stats.register("max", np.max)
 
    logbook = tools.Logbook()
    logbook.header = ["gen", "min", "avg", "max"]
 
    for gen in range(GENERATIONS):
        offspring = algorithms.varAnd(pop, toolbox, CROSSOVER_PROB, MUTATION_PROB)
 
        # Evaluate fitness of offspring
        fits = list(map(toolbox.evaluate, offspring))
        for fit, ind in zip(fits, offspring):
            ind.fitness.values = fit
 
        # Select next generation
        pop = toolbox.select(offspring, k=len(pop))
        record = stats.compile(pop)
        logbook.record(gen=gen, **record)
 
    # Extract best individual from final population
    best_individual = tools.selBest(pop, k=1)[0]
 
    return logbook, best_individual
 
 
def plot_fitness_evolution(results):
    """
    Plot mean fitness curves (min, avg, max) across all experiments.
 
    Shaded areas represent ± one standard deviation across experiments.
 
    Args:
        results: List of DEAP Logbook objects from each experiment
    """
    gens = range(GENERATIONS)
    min_vals = np.zeros((EXPERIMENTS, GENERATIONS))
    avg_vals = np.zeros((EXPERIMENTS, GENERATIONS))
    max_vals = np.zeros((EXPERIMENTS, GENERATIONS))
 
    for i, logbook in enumerate(results):
        for entry in logbook:
            gen = entry["gen"]
            min_vals[i, gen] = entry["min"]
            avg_vals[i, gen] = entry["avg"]
            max_vals[i, gen] = entry["max"]
 
    min_mean, avg_mean, max_mean = np.mean(min_vals, axis=0), np.mean(avg_vals, axis=0), np.mean(max_vals, axis=0)
    min_std, avg_std, max_std = np.std(min_vals, axis=0), np.std(avg_vals, axis=0), np.std(max_vals, axis=0)
 
    plt.figure(figsize=(12, 8))
 
    plt.plot(gens, min_mean, label="Best Fitness (Mean)", color="blue")
    plt.fill_between(gens, min_mean - min_std, min_mean + min_std, color="blue", alpha=0.2)
 
    plt.plot(gens, avg_mean, label="Average Fitness (Mean)", color="green")
    plt.fill_between(gens, avg_mean - avg_std, avg_mean + avg_std, color="green", alpha=0.2)
 
    plt.plot(gens, max_mean, label="Worst Fitness (Mean)", color="red")
    plt.fill_between(gens, max_mean - max_std, max_mean + max_std, color="red", alpha=0.2)
 
    plt.title("Travelling Salesman Problem — Fitness Evolution")
    plt.xlabel("Generation")
    plt.ylabel("Fitness (Route Length)")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig("fitness_evolution.png", dpi=150)
    plt.show()
 
 
def plot_best_route(individual, coordinates, distance):
    """
    Visualize the best route found across all experiments.
 
    Plots city locations as scatter points and draws the route
    in order, including the return edge to the starting city.
 
    Args:
        individual: List of city indices in visit order
        coordinates: numpy array of shape (NUM_CITIES, 2) with city positions
        distance: Total route distance to display in the title
    """
    route = list(individual) + [individual[0]]  # Close the loop back to start
    x = [coordinates[city][0] for city in route]
    y = [coordinates[city][1] for city in route]
 
    plt.figure(figsize=(10, 8))
 
    # Draw route edges
    plt.plot(x, y, "b-", linewidth=0.8, alpha=0.7)
 
    # Draw city points
    plt.scatter(coordinates[:, 0], coordinates[:, 1], c="red", s=50, zorder=5)
 
    # Mark starting city
    start = individual[0]
    plt.scatter(coordinates[start][0], coordinates[start][1], c="green", s=100, zorder=6, label="Start city")
 
    # Annotate city numbers
    for i, (cx, cy) in enumerate(coordinates):
        plt.annotate(str(i), (cx, cy), textcoords="offset points", xytext=(5, 5), fontsize=6)
 
    plt.title(f"Best Route Found — Total Distance: {distance:.4f}")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("best_route.png", dpi=150)
    plt.show()
 
 
# --- Run experiments ---
results = []
best_individuals = []
best_results = []
 
for exp in range(EXPERIMENTS):
    print(f"Starting experiment {exp + 1}...")
    logbook, best_individual = run_experiment()
    results.append(logbook)
    best_individuals.append(best_individual)
 
    best_distance = min(entry["min"] for entry in logbook)
    best_results.append(best_distance)
    print(f"Best result in experiment {exp + 1}: {best_distance:.4f}")
 
print("\nResults summary:")
for exp, best_distance in enumerate(best_results, 1):
    print(f"  Experiment {exp}: Best route = {best_distance:.4f}")
 
print(f"\nBest overall distance: {min(best_results):.4f}")
print(f"Average best distance: {np.mean(best_results):.4f} ± {np.std(best_results):.4f}")
 
# --- Plots ---
 
# Find the best individual across all experiments
best_exp_idx = np.argmin(best_results)
best_overall_individual = best_individuals[best_exp_idx]
best_overall_distance = best_results[best_exp_idx]
 
plot_fitness_evolution(results)
plot_best_route(best_overall_individual, coordinates, best_overall_distance)
 