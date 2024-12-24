from typing import Tuple 
import numpy as np
import ioh
from ioh import get_problem, logger, ProblemClass
from GeneticAlgorithm import GeneticAlgorithm

def s3697932_s4433068_GA(problem: ioh.problem.PBO, pop_size, mutation_rate, crossover_rate, tournament_size, run_budget):
    ga = GeneticAlgorithm(problem=problem, run_budget=run_budget, pop_size=pop_size, mutation_rate=mutation_rate, crossover_rate=crossover_rate, tournament_size=tournament_size)
    fitness = ga.run()
    return fitness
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

if __name__ == "__main__":
    budget = 5000
    np.random.seed(42)
    pop_size = 20
    crossover_rate = 0.8
    mutation_rate = 0.025
    tournament_size = 19

    F18, _logger = create_problem(dimension=50, fid=18)
    fitness_fa18 = []
    for run in range(20):
        fitness = s3697932_s4433068_GA(problem=F18, pop_size=pop_size, mutation_rate=mutation_rate, crossover_rate=crossover_rate, tournament_size=tournament_size, run_budget=budget)
        fitness_fa18.append(fitness)
        F18.reset() 
    _logger.close() 
    print(np.average(fitness_fa18))

    F23, _logger = create_problem(dimension=49, fid=23)
    fitness_fa23 = []
    for run in range(20):
        fitness = s3697932_s4433068_GA(problem=F23, pop_size=pop_size, mutation_rate=mutation_rate, crossover_rate=crossover_rate, tournament_size=tournament_size, run_budget=budget)
        fitness_fa23.append(fitness)
        F23.reset() 
    _logger.close() 
    print(np.average(fitness_fa23))