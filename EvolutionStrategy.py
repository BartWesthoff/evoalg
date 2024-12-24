import numpy as np
class EvolutionStrategy:
    def __init__(self, problem, mu=5, lambd=10, mutation_rate=0.1, max_evals=1000):
        """
        Evolution Strategy for IOH PBO problems.

        Parameters:
        - problem: IOH problem instance.
        - mu: Number of parents.
        - lambd: Number of offspring.
        - mutation_rate: Probability of flipping each bit.
        - max_evals: Maximum number of fitness evaluations.
        """
        self.problem = problem
        self.mu = mu
        self.lambd = lambd
        self.mutation_rate = mutation_rate
        self.max_evals = max_evals
        self.dimension = problem.meta_data.n_variables
        self.population = np.random.randint(0, 2, size=(mu, self.dimension))
        self.fitness = np.array([self.problem(ind) for ind in self.population])
        self.num_evals = len(self.fitness)
        self.best_solution = None
        self.best_fitness = np.inf

    def mutate(self, parent):
        """
        Apply mutation by flipping bits with a given probability.
        """
        mutation_mask = np.random.rand(self.dimension) < self.mutation_rate
        return np.bitwise_xor(parent, mutation_mask.astype(int))

    def run(self):
        """
        Run the evolution strategy until the evaluation budget is exhausted.
        """
        while self.num_evals < self.max_evals:
            # Generate offspring
            offspring = np.array([
                self.mutate(self.population[np.random.randint(self.mu)])
                for _ in range(self.lambd)
            ])
            offspring_fitness = np.array([self.problem(ind) for ind in offspring])
            self.num_evals += len(offspring_fitness)

            # Combine parents and offspring
            combined_population = np.vstack((self.population, offspring))
            combined_fitness = np.hstack((self.fitness, offspring_fitness))

            # Select the individuals with the highest fitness (minimization)
            idx = np.argsort(combined_fitness)[:self.mu]
            self.population = combined_population[idx]
            self.fitness = combined_fitness[idx]
            

            # Update the best solution
            min_idx = np.argmin(self.fitness)
            if self.fitness[min_idx] < self.best_fitness:
                self.best_fitness = self.fitness[min_idx]
                self.best_solution = self.population[min_idx]
        return self.best_solution, self.best_fitness