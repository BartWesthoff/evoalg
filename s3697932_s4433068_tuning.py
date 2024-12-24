import numpy as np
from typing import Tuple 
import ioh
from ioh import get_problem, logger, ProblemClass
from EvolutionStrategy import EvolutionStrategy
from s3697932_s4433068_GA import s3697932_s4433068_GA
import numpy as np
import random
budget = 50000
np.random.seed(42)
random.seed(42)

print(random.randint(0, 1000)) # 654
def create_problem(dimension: int, fid: int) -> Tuple[ioh.problem.PBO, ioh.logger.Analyzer]:
    problem = get_problem(fid, dimension=dimension, instance=1, problem_class=ProblemClass.PBO)
    l = logger.Analyzer(
        root="data",  
        folder_name="run",  
        algorithm_name="genetic_algorithm",  
        algorithm_info="Practical assignment of the EA course",
    )
    problem.attach_logger(l)
    return problem, l

def random_search_ga_hyperparameters(run_budget, num_runs=20, num_samples=10):
    pop_size_range = (20, 200)  
    mutation_rate_range = (0.01, 0.1)  
    crossover_rate_range = (0.4, 0.9) 
    tournament_size_range = (5, 20)
    
    best_fitness = float('inf')
    best_hyperparameters = None
    all_hyperparameters = []
    all_fitness = []
    for index in range(num_samples):
        pop_size = random.randint(pop_size_range[0], pop_size_range[1])
        mutation_rate = random.uniform(mutation_rate_range[0], mutation_rate_range[1])
        crossover_rate = random.uniform(crossover_rate_range[0], crossover_rate_range[1])
        tournament_size = random.randint(tournament_size_range[0], tournament_size_range[1])
        if (index+1) % 10 == 0:
            print(f"Sampled hyperparameters: {pop_size}, {mutation_rate}, {crossover_rate}, {tournament_size}")
        F18, _logger = create_problem(dimension=50, fid=18)
        fitness_f18 = []
        for run in range(num_runs):
            fitness = s3697932_s4433068_GA(
                problem=F18,
                pop_size=pop_size,
                mutation_rate=mutation_rate,
                crossover_rate=crossover_rate,
                tournament_size=tournament_size,
                run_budget=run_budget
            )
            fitness_f18.append(fitness)
            F18.reset() 
        _logger.close()
        
        avg_fitness_f18 = np.average(fitness_f18)
        
        F23, _logger = create_problem(dimension=49, fid=23)
        fitness_fa23 = []
        for run in range(20):
            fitness = s3697932_s4433068_GA(problem=F23, pop_size=pop_size, mutation_rate=mutation_rate, crossover_rate=crossover_rate, tournament_size=tournament_size, run_budget=budget)
            fitness_fa23.append(fitness)
            F23.reset() 
        _logger.close()
        avg_fitness_fa23 = np.average(fitness_fa23)
        mean_both = (avg_fitness_f18 + avg_fitness_fa23) / 2

        if mean_both < best_fitness:
            best_fitness = mean_both
            best_hyperparameters = (pop_size, mutation_rate, crossover_rate, tournament_size)
        all_hyperparameters.append((pop_size, mutation_rate, crossover_rate, tournament_size))
        all_fitness.append((avg_fitness_f18, avg_fitness_fa23, mean_both))
    return best_hyperparameters, best_fitness, all_hyperparameters, all_fitness

best_params, best_avg_fitness,all_hyperparameters,all_fitness = random_search_ga_hyperparameters(run_budget=5000, num_samples=5)
print(f"Best hyperparameters: {best_params}")
print(f"Best average fitness: {best_avg_fitness}")

for hyperparameters, fitness in zip(all_hyperparameters, all_fitness):
    pop_size, mutation_rate,  crossover_rate,  tournament_size = hyperparameters
    fitness_18,  fitness_23,  mean_fitness, = fitness
    mutation_rate, crossover_rate, fitness_18, fitness_f23, mean_fitness = round(mutation_rate, 5), round(crossover_rate, 5), round(fitness_18, 5), round(fitness_23, 5), round(mean_fitness, 5)
    print(f"{pop_size} & {mutation_rate} & {crossover_rate} & {tournament_size} & {fitness_18} & {fitness_23} & {mean_fitness}")

print("Done")
print("------------------")


budget = 50000
dimension = 10
def create_problem(fid: int):
    problem = get_problem(fid, dimension=dimension, instance=1, problem_class=ProblemClass.BBOB)
    l = logger.Analyzer(
        root="data",  
        folder_name="run", 
        algorithm_name="evolution strategy", 
        algorithm_info="Practical assignment part2 of the EA course",
    )
    problem.attach_logger(l)
    return problem, l

def hyperparameter_optimization_es(problem_factory, runs_per_config=5, iterations=50):
    mu_values = np.random.randint(2, 21, size=iterations)
    lambd_values = np.random.randint(3, 51, size=iterations)
    lambd_values = np.maximum(lambd_values, mu_values + 1)  # Ensure lambd > mu
    mutation_rates = np.random.uniform(0.01, 0.5, size=iterations)
    max_evals_values = np.random.randint(100, 1001, size=iterations)
    
    avg_fitnesses = np.full(iterations, np.inf)
    all_fitnesses = []
    all_params = []
    for i in range(iterations):
        mu = mu_values[i]
        lambd = lambd_values[i]
        mutation_rate = mutation_rates[i]
        max_evals = max_evals_values[i]
        if (i+1) % 10 == 0:
            print(f"Iteration {i + 1}/{iterations}: Testing mu={mu}, lambd={lambd}, mutation_rate={mutation_rate:.2f}, max_evals={max_evals}")
        fitnesses = []
        for _ in range(runs_per_config):
            problem, logger = problem_factory()
            es = EvolutionStrategy(problem=problem, mu=mu, lambd=lambd, mutation_rate=mutation_rate, max_evals=max_evals)
            _, best_fitness_run = es.run()
            fitnesses.append(best_fitness_run)
            problem.reset()
            logger.close()
        
        avg_fitness = np.mean(fitnesses)
        avg_fitnesses[i] = avg_fitness
        # print(f"Average fitness for this configuration: {avg_fitness:.4f}")
        all_params.append([mu, lambd, mutation_rate, max_evals])
        all_fitnesses.append(avg_fitness)
    
    best_idx = np.argmin(avg_fitnesses)
    best_params = {
        'mu': mu_values[best_idx],
        'lambd': lambd_values[best_idx],
        'mutation_rate': mutation_rates[best_idx],
        'max_evals': max_evals_values[best_idx]
    }
    best_fitness = avg_fitnesses[best_idx]
    print(f"Best configuration found: {best_params} with avg fitness {best_fitness:.4f}")
    return best_params, best_fitness, all_params, all_fitnesses

def problem_factory():
    return create_problem(23)

iterations = 100
best_params, best_fitness, all_params, all_fitnesses = hyperparameter_optimization_es(problem_factory, runs_per_config=20, iterations=iterations)
print(f"Best hyperparameters: {best_params}")
print(f"Best average fitness: {best_fitness:.4f}")

all_params_fitness = []
for i in range(iterations):
    all_params_fitness.append((all_params[i], all_fitnesses[i]))
all_params_fitness = sorted(all_params_fitness, key=lambda x: x[1])
all_params_fitness[:5]

for i in range(5):
    mu, lambd, mutation_rate, max_evals = all_params_fitness[i][0]
    print(f"{mu} & {lambd} & {mutation_rate:.2f} & {max_evals} & {all_params_fitness[i][1]:.4f} \\\\")