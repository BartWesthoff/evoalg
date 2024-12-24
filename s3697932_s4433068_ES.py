
import numpy as np
from ioh import get_problem, logger, ProblemClass
from EvolutionStrategy import EvolutionStrategy

def create_problem(fid: int,dimension: int = 10):
    problem = get_problem(fid, dimension=dimension, instance=1, problem_class=ProblemClass.BBOB)
    l = logger.Analyzer(
        root="data", 
        folder_name="run", 
        algorithm_name="evolution strategy",  # name of your algorithm
        algorithm_info="Practical assignment part2 of the EA course",
    )
    problem.attach_logger(l)
    return problem, l

if __name__ == "__main__":
    budget = 50000
    dimension = 10
    F23, _logger = create_problem(fid=23, dimension=dimension)
    best_solutions = []
    best_fitnesses = []
    for run in range(20): 
        es = EvolutionStrategy(problem=F23, mu=5, lambd=10, mutation_rate=0.2, max_evals=500)
        best_solution, best_fitness = es.run()
        best_solutions.append(best_solution)
        best_fitnesses.append(best_fitness)
        F23.reset()
    _logger.close() 
    print(np.average(best_fitnesses)) # this is the average of the best fitnesses over 20 runs